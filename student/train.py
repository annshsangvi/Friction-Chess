"""Train and evaluate the student on one set of positions, either with Allie's soft labels or on the real move only."""
from __future__ import annotations

import copy, math, time

import numpy as np
import torch
import torch.nn.functional as F

from .model import make, n_params


def to_device(split, device):
    d = {k: torch.as_tensor(v) for k, v in split.items() if k != "gid"}
    return {k: v.to(device) for k, v in d.items()}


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


def train(splits, mode, preset="s6", epochs=8, bs=512, lr=1e-3, a=0.7, T=1.0, device="cuda", seed=0, log=print, **kw):
    torch.manual_seed(seed)
    dev = torch.device(device)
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
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=dev)
        tot = 0.0
        for i in range(steps_per):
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
            tot += loss.item()
        v = evaluate(model, va)
        log(f"[{mode}] epoch {ep + 1}/{epochs}  train loss {tot / steps_per:.3f}  val top-1 {v['top1']:.2f}%  val log-loss {v['logloss']:.4f}  ({time.time() - t0:.0f}s)")
        if best is None or v["logloss"] < best["logloss"]:
            best, best_state = dict(v, epoch=ep + 1), copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return {"mode": mode, "preset": preset, "best_val": best, "test": evaluate(model, te), "seconds": round(time.time() - t0),
            "params_m": round(n_params(model) / 1e6, 2)}, model
