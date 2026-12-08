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


def loss_fn(policy, wdl, b, mode, a=0.7, T=1.0, wdl_w=0.2):
    """mode 'real': cross-entropy to the move played. 'soft': a * CE to Allie's probabilities (= KL up to a constant)
    + (1-a) * CE to the move played + wdl_w * CE to Allie's win/draw/loss."""
    z, valid = legal_logits(policy, b["legal"])
    logp = F.log_softmax(z / (T if mode == "soft" else 1.0), 1).masked_fill(~valid, 0.0)
    real = -logp.gather(1, b["target_pos"][:, None].long())[:, 0]
    if mode == "real":
        return real.mean()
    pt = temper(b["p"].float(), T)
    soft = -(pt * logp).sum(1)
    wl = -(b["wdl"].float() * F.log_softmax(wdl.float(), 1)).sum(1)
    return (a * T * T * soft + (1 - a) * real + wdl_w * wl).mean()


@torch.no_grad()
def evaluate(model, data, bs=2048):
    """Top-1, log-loss of the move played, (if labelled) agreement with Allie and KL(Allie || student)."""
    model.eval()
    n = len(data["ply"])
    s = dict(top1=0.0, nll=0.0, agree=0.0, kl=0.0)
    teacher = "p" in data
    for i in range(0, n, bs):
        b = {k: v[i: i + bs] for k, v in data.items()}
        policy, _ = model(b["boards"], b["glob"].float())
        z, valid = legal_logits(policy, b["legal"])
        logp = F.log_softmax(z, 1).masked_fill(~valid, 0.0)
        t = b["target_pos"].long()
        s["top1"] += (z.argmax(1) == t).sum().item()
        s["nll"] += -logp.gather(1, t[:, None]).sum().item()
        if teacher:
            p = b["p"].float()
            s["agree"] += (z.argmax(1) == p.argmax(1)).sum().item()
            s["kl"] += (p * (p.clamp_min(1e-9).log() - logp)).sum().item()
    out = {"top1": 100 * s["top1"] / n, "logloss": s["nll"] / n, "n": n}
    if teacher:
        out.update(agree_with_allie=100 * s["agree"] / n, kl_allie_to_student=s["kl"] / n)
    return out


def teacher_scores(data):
    """Allie's own top-1 / log-loss on the same positions (the bar the student is chasing)."""
    p = data["p"].float()
    t = data["target_pos"].long()
    pt = p.gather(1, t[:, None])[:, 0].clamp_min(1e-9)
    return {"top1": 100 * (p.argmax(1) == t).float().mean().item(), "logloss": -pt.log().mean().item(), "n": len(t)}


def train(splits, mode, preset="s6", epochs=8, bs=512, lr=1e-3, a=0.7, T=1.0, device="cuda", seed=0, log=print,
          ckpt=None, save_model=None, log_every=2000, store=None, ckpt_minutes=20.0, ckpt_steps=None, guard=None,
          crash_at_step=None, step_log=None, **kw):
    """Train with save-and-resume. Progress is saved every `ckpt_minutes` (and every `ckpt_steps` steps, if given) and
    at every epoch end, to `store` (a checkpoint.Store: local folder + private Hugging Face repo). A new run with the
    same store resumes at the exact step: same shuffle order (seeded per epoch), same random state, same optimizer.
    guard: checkpoint.TimeGuard; when it fires the run saves, uploads and returns {"stopped": True, ...}.
    crash_at_step: test only, the process dies (os._exit) right after that step, like a killed Kaggle session.
    ckpt (old argument): a path; checkpoints then go to a local folder next to it."""
    import os
    from .checkpoint import Store, rng_state, set_rng_state
    torch.manual_seed(seed)
    dev = torch.device(device)
    if store is None and ckpt:
        store = Store(Path(str(ckpt) + "_dir"), log=log)
    tr, va, te = (to_device(splits[k], dev) for k in ("train", "val", "test"))
    model = make(preset, **kw).to(dev)
    log(f"[{mode}] {preset}: {n_params(model) / 1e6:.1f}M parameters, {len(tr['ply'])} train / {len(va['ply'])} val / {len(te['ply'])} test positions")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05, betas=(0.9, 0.98))
    n = len(tr["ply"])
    steps_per = max(1, n // bs)
    total, warm = epochs * steps_per, min(300, epochs * steps_per // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=amp)
    best, best_state, t0 = None, None, time.time()
    ep0, i0, tot0 = 0, 0, 0.0
    last = store.latest() if store else None
    if last is not None:                       # resume a stopped run (Kaggle session ended, quota ran out, crash)
        c = torch.load(last, map_location=dev, weights_only=False)
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"])
        scaler.load_state_dict(c["scaler"]); best, best_state = c["best"], c["best_state"]
        ep0, i0, tot0 = c["epoch"], c["step_in_epoch"], c["loss_sum"]
        set_rng_state(c["rng"])
        log(f"[{mode}] resumed from {last.name}: epoch {ep0 + 1}, step {i0}/{steps_per} (global step {c['global_step']})")

    def state(ep, i, tot):
        return {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                "scaler": scaler.state_dict(), "best": best, "best_state": best_state, "epoch": ep,
                "step_in_epoch": i, "loss_sum": tot, "global_step": ep * steps_per + i, "rng": rng_state(),
                "preset": preset, "kw": kw, "mode": mode}

    def save(ep, i, tot, wait=False):
        store.save(state(ep, i, tot), ep * steps_per + i, wait=wait)

    last_save = time.time()
    for ep in range(ep0, epochs):
        model.train()
        g = torch.Generator().manual_seed(seed * 100_003 + ep)       # shuffle order depends only on (seed, epoch)
        perm = torch.randperm(n, generator=g).to(dev)
        start, tot = (i0, tot0) if ep == ep0 else (0, 0.0)
        for i in range(start, steps_per):
            b = {k: v[perm[i * bs: (i + 1) * bs]] for k, v in tr.items()}
            with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
                policy, wdl = model(b["boards"], b["glob"].float())
            loss = loss_fn(policy, wdl, b, mode, a, T)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            li = loss.item()
            tot += li
            gs = ep * steps_per + i + 1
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
    model.load_state_dict(best_state)
    if save_model:
        torch.save({"model": best_state, "preset": preset, "kw": kw}, save_model)
        log(f"saved best model to {save_model}")
        if store:
            store.put_file(save_model, wait=True)
    if store:
        store.wait()
    return {"mode": mode, "preset": preset, "best_val": best, "test": evaluate(model, te), "seconds": round(time.time() - t0),
            "params_m": round(n_params(model) / 1e6, 2), "stopped": False}, model
