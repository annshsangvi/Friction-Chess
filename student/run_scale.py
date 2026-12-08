"""Scale test: train ONE student (Allie soft labels) on the big labelled set and compare with the 436k-position pilot.

  python -m student.run_scale --data /kaggle/working/scale_data --out scale_result.json --epochs 6

Same recipe as the pilot (6.6M model, batch 512, lr 1e-3, 0.7 soft + 0.3 real + 0.2 WDL), more data; same validation and
test games as the pilot. Resumes from --ckpt if the session was stopped.
"""
from __future__ import annotations

import argparse, json
from pathlib import Path

from . import dataset
from .train import teacher_scores, to_device, train

PILOT = {"train_positions": 435812, "soft_top1": 44.378, "soft_logloss": 1.7931, "real_top1": 38.056, "real_logloss": 2.0688,
         "allie_top1": 60.902, "allie_logloss": 1.1409}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("scale_result.json"))
    ap.add_argument("--preset", default="s6")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ckpt", type=Path, default=Path("/kaggle/working/scale_ckpt.pt"))
    ap.add_argument("--save-model", type=Path, default=Path("/kaggle/working/student_scale.pt"))
    ap.add_argument("--hf-repo", help="private Hugging Face repo for checkpoints (needs HF_TOKEN); resumes from it")
    ap.add_argument("--max-hours", type=float, default=7.0, help="save and stop cleanly after this long; rerun to continue")
    ap.add_argument("--ckpt-minutes", type=float, default=20.0)
    a = ap.parse_args(argv)
    from .checkpoint import Store, TimeGuard
    store = Store(Path(str(a.ckpt) + "_dir"), repo=a.hf_repo, prefix=f"train_{a.preset}")
    guard = TimeGuard(a.max_hours)
    splits = dataset.load(a.data)
    out = {"args": {k: str(v) for k, v in vars(a).items()}, "pilot": PILOT}
    out["allie_on_test"] = teacher_scores(to_device(splits["test"], "cpu"))
    print("Allie on the test positions:", out["allie_on_test"], "(pilot test: top-1 60.90, log-loss 1.141)")
    res, _ = train(splits, "soft", preset=a.preset, epochs=a.epochs, bs=a.bs, lr=a.lr, device=a.device,
                   store=store, guard=guard, ckpt_minutes=a.ckpt_minutes, save_model=str(a.save_model))
    out["scale"] = res
    if res.get("stopped"):
        msg = f"STOPPED by the time guard at step {res['global_step']}; progress is saved. Run the notebook again to continue."
        print(msg)
        a.out.write_text(json.dumps({**out, "status": msg}, indent=1))
        return
    n = len(splits["train"]["ply"])
    t = res["test"]
    out["summary"] = {
        "train_positions": n, "data_factor_vs_pilot": round(n / PILOT["train_positions"], 1),
        "top1": round(t["top1"], 2), "logloss": round(t["logloss"], 4),
        "gain_vs_pilot_top1_pp": round(t["top1"] - PILOT["soft_top1"], 2),
        "gain_vs_pilot_logloss": round(PILOT["soft_logloss"] - t["logloss"], 4),
        "gap_to_allie_top1_pp": round(out["allie_on_test"]["top1"] - t["top1"], 2),
        "agree_with_allie": round(t.get("agree_with_allie", 0), 2)}
    print(json.dumps(out["summary"], indent=1))
    a.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
