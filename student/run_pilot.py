"""Pilot: does training on Allie's soft labels beat training on the real moves of the SAME positions?

  python -m student.run_pilot --data pilot_data.npz --out pilot_result.json

Trains two identical students (same positions, seed, schedule): 'real' (move played only) and 'soft' (Allie's
probabilities + win/draw/loss + move played), on the Lichess games held out in time order, and compares them on the
test games, next to Allie's own score on the same positions.
Go rule (agreed in the plan): soft beats real by >= 1.0 pp top-1 OR >= 0.03 log-loss.
"""
from __future__ import annotations

import argparse, json
from pathlib import Path

from . import dataset
from .train import teacher_scores, to_device, train


def verdict(real, soft):
    d_top1 = soft["test"]["top1"] - real["test"]["top1"]
    d_ll = real["test"]["logloss"] - soft["test"]["logloss"]          # positive = soft is better
    go = d_top1 >= 1.0 or d_ll >= 0.03
    return {"top1_gain_pp": round(d_top1, 2), "logloss_gain": round(d_ll, 4), "go": go,
            "text": ("GO: soft labels from Allie are worth the big labelling run" if go else
                     "NO-GO (or marginal): soft labels did not clearly beat real moves; skip the big labelling run for now")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("pilot_result.json"))
    ap.add_argument("--preset", default="s6")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--a", type=float, default=0.7, help="weight of the soft-label term")
    ap.add_argument("--T", type=float, default=1.0, help="distillation temperature")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    splits = dataset.load(a.data)
    out = {"args": {k: str(v) for k, v in vars(a).items()}}
    out["allie_on_test"] = teacher_scores(to_device(splits["test"], "cpu"))
    print("Allie on the same test positions:", out["allie_on_test"])
    kw = dict(preset=a.preset, epochs=a.epochs, bs=a.bs, lr=a.lr, a=a.a, T=a.T, device=a.device)
    out["real"], _ = train(splits, "real", **kw)
    out["soft"], _ = train(splits, "soft", **kw)
    out["verdict"] = verdict(out["real"], out["soft"])
    print(json.dumps(out, indent=1))
    a.out.write_text(json.dumps(out, indent=1))
    print("\n" + out["verdict"]["text"])


if __name__ == "__main__":
    main()
