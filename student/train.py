"""Train and evaluate the student on one set of positions, either with Allie's soft labels or on the real move only."""
from __future__ import annotations

import copy, math, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .model import make, n_params


def to_device(split, device, chunk=200_000):
    """Copy a split to the device in chunks (works for memory-mapped arrays without loading them into RAM)."""
    out = {}
    for k, v in split.items():
        if k == "gid":
            continue
        if isinstance(v, np.memmap):
            t = torch.empty(v.shape, dtype=getattr(torch, np.dtype(v.dtype).name), device=device)
            for i in range(0, len(v), chunk):
                t[i: i + chunk] = torch.from_numpy(np.array(v[i: i + chunk])).to(device)
            out[k] = t
        else:
            out[k] = torch.as_tensor(np.ascontiguousarray(v)).to(device)
    return out


def legal_logits(policy, legal):
    """Gather the policy scores of each position's legal moves: [B,256], -inf at padding."""
    valid = legal >= 0
    z = policy.float().gather(1, legal.long().clamp(min=0))
    return z.masked_fill(~valid, float("-inf")), valid


def temper(p, T):
    """Teacher probabilities at temperature T (renormalised); T=1 returns p."""
    if T == 1.0:
        return p
    q = p.clamp_min(1e-12) ** (1.0 / T) * (p > 0)
    return q / q.sum(1, keepdim=True)


def forward(model, b):
    """(policy, wdl, think-time logits or None) for a batch; v1 models take no glob_x and have no think-time head."""
    if getattr(model, "v2", False):
        gx = b["glob_x"].float() if "glob_x" in b else None
        return model(b["boards"], b["glob"].float(), gx)
    policy, wdl = model(b["boards"], b["glob"].float())
    return policy, wdl, None


def think_loss(tt_logits, target):
    """Mean cross-entropy of the think-time class over positions where it is known (target >= 0); 0 if none."""
    ok = target >= 0
    if not bool(ok.any()):
        return tt_logits.float().sum() * 0.0
    return F.cross_entropy(tt_logits.float()[ok], target[ok].long())


def loss_fn(policy, wdl, b, mode, a=0.7, T=1.0, wdl_w=0.2, tt=None, tt_w=0.2):
    """mode 'real': cross-entropy to the move played. 'soft': a * CE to Allie's probabilities (= KL up to a constant)
    + (1-a) * CE to the move played + wdl_w * CE to Allie's win/draw/loss.
    Recipe v2 adds tt_w * CE of the real think-time class (tt = think-time logits; needs b["tt"])."""
    z, valid = legal_logits(policy, b["legal"])
    logp = F.log_softmax(z / (T if mode == "soft" else 1.0), 1).masked_fill(~valid, 0.0)
    real = -logp.gather(1, b["target_pos"][:, None].long())[:, 0]
    extra = think_loss(tt, b["tt"]) * tt_w if (tt is not None and "tt" in b) else 0.0
    if mode == "real":
        return real.mean() + extra
    pt = temper(b["p"].float(), T)
    soft = -(pt * logp).sum(1)
    wl = -(b["wdl"].float() * F.log_softmax(wdl.float(), 1)).sum(1)
    return (a * T * T * soft + (1 - a) * real + wdl_w * wl).mean() + extra


@torch.no_grad()
def evaluate(model, data, bs=2048):
    """Top-1, log-loss of the move played, (if labelled) agreement with Allie and KL(Allie || student);
    for recipe v2 also the think-time top-1 and log-loss on positions with a known think time."""
    model.eval()
    stream = hasattr(data, "fetch")
    dev = next(model.parameters()).device
    if stream:
        from .bigdata import to_torch
    n = len(data) if stream else len(data["ply"])
    s = dict(top1=0.0, nll=0.0, agree=0.0, kl=0.0, tt_top1=0.0, tt_nll=0.0, tt_n=0)
    teacher = stream or "p" in data
    for i in range(0, n, bs):
        b = to_torch(data.fetch(np.arange(i, min(n, i + bs))), dev) if stream else {k: v[i: i + bs] for k, v in data.items()}
        with torch.autocast(dev.type, dtype=torch.float16, enabled=stream and dev.type == "cuda"):
            policy, _, tt = forward(model, b)
        z, valid = legal_logits(policy, b["legal"])
        logp = F.log_softmax(z, 1).masked_fill(~valid, 0.0)
        t = b["target_pos"].long()
        s["top1"] += (z.argmax(1) == t).sum().item()
        s["nll"] += -logp.gather(1, t[:, None]).sum().item()
        if teacher:
            p = b["p"].float()
            s["agree"] += (z.argmax(1) == p.argmax(1)).sum().item()
            s["kl"] += (p * (p.clamp_min(1e-9).log() - logp)).sum().item()
        if tt is not None and "tt" in b:
            ok = b["tt"] >= 0
            if bool(ok.any()):
                y, lt = b["tt"][ok].long(), F.log_softmax(tt.float()[ok], 1)
                s["tt_top1"] += (lt.argmax(1) == y).sum().item()
                s["tt_nll"] += -lt.gather(1, y[:, None]).sum().item()
                s["tt_n"] += int(ok.sum())
    out = {"top1": 100 * s["top1"] / n, "logloss": s["nll"] / n, "n": n}
    if teacher:
        out.update(agree_with_allie=100 * s["agree"] / n, kl_allie_to_student=s["kl"] / n)
    if s["tt_n"]:
        out.update(think_top1=100 * s["tt_top1"] / s["tt_n"], think_logloss=s["tt_nll"] / s["tt_n"], think_n=s["tt_n"])
    return out


# ------------------------------------------------------------------------------------------ Muon (recipe v2)
def orthogonalize(g, steps=5):
    """Approximately replace G by the nearest orthogonal matrix (U V^T of its SVD) with a quintic Newton-Schulz
    iteration. Coefficients from Keller Jordan's Muon (MIT, github.com/KellerJordan/Muon); run in fp32 (a T4 has no
    fast bf16)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.float()
    tall = x.shape[0] > x.shape[1]
    if tall:
        x = x.t()
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        A = x @ x.t()
        x = a * x + (b * A + c * A @ A) @ x
    return x.t() if tall else x


class Muon(torch.optim.Optimizer):
    """Muon for 2-D weight matrices: momentum (Nesterov), then the update is orthogonalized. Scaled by
    0.2 * sqrt(max(rows, cols)) so its size matches AdamW's and the same learning rate and weight decay apply
    (the "Muon is scalable" / Moonlight recipe, arXiv 2502.16982)."""

    def __init__(self, params, lr=1e-3, momentum=0.95, weight_decay=0.05):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(p, dtype=torch.float32)
                buf = st["buf"]
                g = p.grad.float()
                buf.mul_(group["momentum"]).add_(g)
                u = orthogonalize(g.add(buf, alpha=group["momentum"]))
                u = u * (0.2 * max(p.shape) ** 0.5)
                p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(u.to(p.dtype), alpha=-group["lr"])


def make_optimizers(model, lr, opt="adamw"):
    """opt 'adamw': one AdamW (v1 recipe). 'muon': Muon for the transformer blocks' 2-D weights, AdamW for the rest
    (embeddings, input layers, heads, norms, the board-bias network)."""
    if opt == "adamw":
        return [torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05, betas=(0.9, 0.98))]
    mu, rest = [], []
    for name, p in model.named_parameters():
        is_mat = p.ndim == 2 and name.startswith("blocks.") and name.rsplit(".", 2)[-2] in ("qkv", "proj", "up", "down")
        (mu if is_mat else rest).append(p)
    return [Muon(mu, lr=lr), torch.optim.AdamW(rest, lr=lr, weight_decay=0.05, betas=(0.9, 0.98))]


def lr_lambda(schedule, total, warm):
    """'cos10': warmup then cosine to 10% of peak (v1). 'linear': warmup then a straight line down to 0.1% of peak
    (Allie 2.x's schedule as run: its decay starts right after warmup)."""
    if schedule == "cos10":
        return lambda s: (s + 1) / warm if s < warm else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))
    return lambda s: (s + 1) / warm if s < warm else max(0.001, 1 - 0.999 * (s - warm) / max(1, total - warm))


def teacher_scores(data):
    """Allie's own top-1 / log-loss on the same positions (the bar the student is chasing)."""
    p = data["p"].float()
    t = data["target_pos"].long()
    pt = p.gather(1, t[:, None])[:, 0].clamp_min(1e-9)
    return {"top1": 100 * (p.argmax(1) == t).float().mean().item(), "logloss": -pt.log().mean().item(), "n": len(t)}


def train(splits, mode, preset="s6", epochs=8, bs=512, lr=1e-3, a=0.7, T=1.0, device="cuda", seed=0, log=print,
          ckpt=None, save_model=None, log_every=2000, store=None, ckpt_minutes=20.0, ckpt_steps=None, guard=None,
          crash_at_step=None, step_log=None, opt="adamw", schedule="cos10", ema=False, ema_every=16, ema_start=0.8,
          **kw):
    """Train with save-and-resume. Progress is saved every `ckpt_minutes` (and every `ckpt_steps` steps, if given) and
    at every epoch end, to `store` (a checkpoint.Store: local folder + private Hugging Face repo). A new run with the
    same store resumes at the exact step: same shuffle order (seeded per epoch), same random state, same optimizer.
    guard: checkpoint.TimeGuard; when it fires the run saves, uploads and returns {"stopped": True, ...}.
    crash_at_step: test only, the process dies (os._exit) right after that step, like a killed Kaggle session.
    Recipe v2 switches: opt "muon", schedule "linear", ema=True (an average of the weights over the last 20% of
    steps; at the end the 50/50 blend of final and average weights is kept if it beats the best epoch on validation).
    ckpt (old argument): a path; checkpoints then go to a local folder next to it."""
    import os
    from .checkpoint import Store, rng_state, set_rng_state
    torch.manual_seed(seed)
    dev = torch.device(device)
    if store is None and ckpt:
        store = Store(Path(str(ckpt) + "_dir"), log=log)
    stream = hasattr(splits["train"], "fetch")          # big run: compact data read from disk in batches
    prep = lambda x: x if (x is None or hasattr(x, "fetch")) else to_device(x, dev)
    size = lambda x: 0 if x is None else (len(x) if hasattr(x, "fetch") else len(x["ply"]))
    tr, va, te = (prep(splits.get(k)) for k in ("train", "val", "test"))
    model = make(preset, **kw).to(dev)
    log(f"[{mode}] {preset}: {n_params(model) / 1e6:.1f}M parameters, {size(tr)} train / {size(va)} val / {size(te)} test positions")
    opts = make_optimizers(model, lr, opt)
    n = size(tr)
    steps_per = max(1, n // bs)
    total, warm = epochs * steps_per, max(1, min(300, epochs * steps_per // 10))
    scheds = [torch.optim.lr_scheduler.LambdaLR(o, lr_lambda(schedule, total, warm)) for o in opts]
    ema_from = int(ema_start * total)
    ema_decay = 1 - ema_every / max(ema_every, 0.1 * total)      # horizon ~10% of the run
    avg = None                                                   # the weight average (dict of fp32 tensors)
    amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=amp)
    best, best_state, t0 = None, None, time.time()
    ep0, i0, tot0 = 0, 0, 0.0
    last = store.latest() if store else None
    if last is not None:                       # resume a stopped run (Kaggle session ended, quota ran out, crash)
        c = torch.load(last, map_location=dev, weights_only=False)
        model.load_state_dict(c["model"])
        for o, so in zip(opts, c["opts"] if "opts" in c else [c["opt"]]):
            o.load_state_dict(so)
        for sc, ss in zip(scheds, c["scheds"] if "scheds" in c else [c["sched"]]):
            sc.load_state_dict(ss)
        avg = c.get("avg")
        scaler.load_state_dict(c["scaler"]); best, best_state = c["best"], c["best_state"]
        ep0, i0, tot0 = c["epoch"], c["step_in_epoch"], c["loss_sum"]
        set_rng_state(c["rng"])
        log(f"[{mode}] resumed from {last.name}: epoch {ep0 + 1}, step {i0}/{steps_per} (global step {c['global_step']})")

    def state(ep, i, tot):
        return {"model": model.state_dict(), "opts": [o.state_dict() for o in opts],
                "scheds": [sc.state_dict() for sc in scheds], "avg": avg, "opt_kind": opt, "schedule": schedule,
                "scaler": scaler.state_dict(), "best": best, "best_state": best_state, "epoch": ep,
                "step_in_epoch": i, "loss_sum": tot, "global_step": ep * steps_per + i, "rng": rng_state(),
                "preset": preset, "kw": kw, "mode": mode}

    def save(ep, i, tot, wait=False):
        store.save(state(ep, i, tot), ep * steps_per + i, wait=wait)

    last_save = time.time()
    for ep in range(ep0, epochs):
        model.train()
        g = torch.Generator().manual_seed(seed * 100_003 + ep)       # shuffle order depends only on (seed, epoch)
        perm = torch.randperm(n, generator=g)
        start, tot = (i0, tot0) if ep == ep0 else (0, 0.0)
        if stream:
            from .bigdata import batches
            it = batches(tr, perm.numpy(), bs, dev, start)
        else:
            perm = perm.to(dev)
            it = ((i, {k: v[perm[i * bs: (i + 1) * bs]] for k, v in tr.items()}) for i in range(start, steps_per))
        t_ep, n_ep = time.time(), 0
        for i, b in it:
            n_ep += 1
            if n_ep == 200:                      # speed and time-to-finish, once per epoch (runs are long)
                rate = 200 * bs / (time.time() - t_ep)
                left = ((steps_per - i) + (epochs - ep - 1) * steps_per) * bs / rate / 3600
                log(f"[{mode}] speed {rate:,.0f} positions/s; this run needs about {left:.1f} more hours")
            with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
                policy, wdl, tt = forward(model, b)
            loss = loss_fn(policy, wdl, b, mode, a, T, tt=tt)
            for o in opts:
                o.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            for o in opts:
                scaler.unscale_(o)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for o in opts:
                scaler.step(o)
            scaler.update()
            for sc in scheds:
                sc.step()
            li = loss.item()
            tot += li
            gs = ep * steps_per + i + 1
            if ema and gs >= ema_from and gs % ema_every == 0:
                with torch.no_grad():
                    if avg is None:
                        avg = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
                    else:
                        for k, v in model.state_dict().items():
                            avg[k].mul_(ema_decay).add_(v.detach().float(), alpha=1 - ema_decay)
            if step_log is not None:
                step_log.append((gs, li))
            if log_every and (i + 1) % log_every == 0:
                log(f"[{mode}]   epoch {ep + 1} step {i + 1}/{steps_per}  loss {tot / (i + 1):.3f}  ({time.time() - t0:.0f}s)")
            due = (ckpt_steps and gs % ckpt_steps == 0) or (time.time() - last_save >= 60 * ckpt_minutes)
            if store and due and i + 1 < steps_per:
                save(ep, i + 1, tot)
                last_save = time.time()
            if crash_at_step is not None and gs == crash_at_step:
                if store:
                    store.wait()
                os._exit(17)                    # simulate a killed session: no clean-up, no final save
            if guard is not None and guard.stop() and i + 1 < steps_per:
                save(ep, i + 1, tot, wait=True)
                log(f"[{mode}] time guard: stopped at epoch {ep + 1} step {i + 1} after {guard.elapsed_h():.2f} h; "
                    "progress saved, run the notebook again to continue")
                return {"mode": mode, "preset": preset, "stopped": True, "global_step": gs, "best_val": best}, model
        v = evaluate(model, va)
        log(f"[{mode}] epoch {ep + 1}/{epochs}  train loss {tot / steps_per:.3f}  val top-1 {v['top1']:.2f}%  val log-loss {v['logloss']:.4f}  ({time.time() - t0:.0f}s)")
        if best is None or v["logloss"] < best["logloss"]:
            best, best_state = dict(v, epoch=ep + 1), copy.deepcopy(model.state_dict())
        if store:
            save(ep + 1, 0, 0.0, wait=True)
            last_save = time.time()
        if guard is not None and guard.stop() and ep + 1 < epochs:
            log(f"[{mode}] time guard: stopped after epoch {ep + 1} ({guard.elapsed_h():.2f} h); progress saved")
            return {"mode": mode, "preset": preset, "stopped": True, "global_step": (ep + 1) * steps_per, "best_val": best}, model
    if ema and avg is not None:                  # candidate: half final weights, half the weight average
        final = model.state_dict()
        blend = {k: (0.5 * final[k].float() + 0.5 * avg[k]).to(final[k].dtype) for k in final}
        model.load_state_dict(blend)
        v = evaluate(model, va)
        log(f"[{mode}] final/average blend: val top-1 {v['top1']:.2f}%  val log-loss {v['logloss']:.4f}"
            f"  (best epoch {best['epoch']}: {best['logloss']:.4f})")
        if v["logloss"] < best["logloss"]:
            best, best_state = dict(v, epoch="blend"), copy.deepcopy(blend)
    model.load_state_dict(best_state)
    if save_model:
        torch.save({"model": best_state, "preset": preset, "kw": kw}, save_model)
        log(f"saved best model to {save_model}")
        if store:
            store.put_file(save_model, wait=True)
    if store:
        store.wait()
    return {"mode": mode, "preset": preset, "best_val": best, "test": evaluate(model, te) if te is not None else None, "seconds": round(time.time() - t0),
            "params_m": round(n_params(model) / 1e6, 2), "stopped": False}, model
