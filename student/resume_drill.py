"""Resume drill: prove that a killed run loses nothing before trusting a long Kaggle run to save-and-resume.

  python -m student.resume_drill                                   # local only (CPU or GPU), ~1-3 minutes
  python -m student.resume_drill --hf-repo <you>/friction-ckpt     # also through Hugging Face (needs HF_TOKEN)

Three runs of the same small training job (300 steps, 2 epochs, checkpoint every 40 steps):
  A  runs straight through.
  B  is killed at step 170, like a Kaggle session that died (the process exits with no clean-up).
  C  starts fresh (with --hf-repo, the local folder is deleted first, so C must download from Hugging Face) and resumes.
PASS when C picked up from the last checkpoint (step 160, mid-epoch) and its losses for every step after that match A's.

The labelling part does the same for shards: a run stops after 3 shards, the next run must skip those and do the rest.
Prints RESUME DRILL: PASS or FAIL; exit code 0 only on PASS.
"""
from __future__ import annotations

import argparse, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path

import numpy as np

STEPS_PER_EPOCH, EPOCHS, BS, CKPT_EVERY, CRASH_AT = 150, 2, 64, 40, 170


def fake_splits(seed=0):
    """Random but fixed positions in the training format (the drill tests saving, not learning)."""
    from .encode import GLOB, GLOBX, HIST, MAXL, N_MOVES, TT_BINS
    rng = np.random.default_rng(seed)

    def split(n):
        legal = np.full((n, MAXL), -1, dtype=np.int16)
        nl = rng.integers(5, 40, n)
        p = np.zeros((n, MAXL), dtype=np.float16)
        for i in range(n):
            legal[i, : nl[i]] = np.sort(rng.choice(N_MOVES, nl[i], replace=False))
            q = rng.random(nl[i]); p[i, : nl[i]] = q / q.sum()
        w = rng.random((n, 3)); w /= w.sum(1, keepdims=True)
        return {"boards": rng.integers(0, 13, (n, HIST, 64), dtype=np.uint8),
                "glob": rng.standard_normal((n, GLOB)).astype(np.float32), "legal": legal,
                "glob_x": rng.random((n, GLOBX)).astype(np.float32),
                "tt": rng.integers(-1, TT_BINS, n).astype(np.int16),
                "target_pos": (rng.integers(0, 1 << 30, n) % nl).astype(np.int16), "ply": np.arange(n, dtype=np.int16),
                "p": p, "wdl": w.astype(np.float16)}
    return {"train": split(STEPS_PER_EPOCH * BS), "val": split(256), "test": split(256)}


def run_job(store_dir, out_json, hf_repo, preset, device, crash):
    """One training run (used as a subprocess): writes its per-step losses to out_json."""
    import torch
    from .checkpoint import Store
    from .train import train
    torch.use_deterministic_algorithms(True, warn_only=True)
    store = Store(store_dir, repo=hf_repo, prefix="resume_drill")
    log = []
    msgs = []
    from .model import PRESETS_V2
    v2 = dict(opt="muon", schedule="linear", ema=True, ema_start=0.3) if preset in PRESETS_V2 else {}
    res, _ = train(fake_splits(), "soft", preset=preset, epochs=EPOCHS, bs=BS, lr=1e-3, device=device, store=store,
                   ckpt_steps=CKPT_EVERY, ckpt_minutes=1e9, crash_at_step=CRASH_AT if crash else None, step_log=log,
                   log=msgs.append, log_every=0, **v2)
    Path(out_json).write_text(json.dumps({"losses": log, "messages": msgs, "stopped": res.get("stopped", False)}))


def labelling_drill(tmp, hf_repo):
    """Shard-level resume: the same skip logic the labeller uses."""
    from .checkpoint import Store
    d = Path(tmp) / "labels"
    st = Store(d, repo=hf_repo, prefix="resume_drill_labels")
    names = [f"shard_{i:05d}.npz" for i in range(6)]
    done_first = []
    for nm in names[:3]:                                           # first session: 3 shards, then "dies"
        np.savez(d / nm, x=np.arange(3)); st.put_file(d / nm); done_first.append(nm)
    st.wait()
    if hf_repo:
        shutil.rmtree(d)                                           # fresh session: local files gone
        d.mkdir()
    st2 = Store(d, repo=hf_repo, prefix="resume_drill_labels")
    remote = set(st2.remote_names())
    todo = [nm for nm in names if not st2.has(nm, remote)]
    return todo == names[3:], todo


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf-repo", help="private repo for the drill, e.g. yourname/friction-ckpt (needs HF_TOKEN)")
    ap.add_argument("--preset", default="toy")
    ap.add_argument("--device", default=None)
    ap.add_argument("--_job", nargs=4, metavar=("STORE", "OUT", "CRASH", "REPO"), help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    import torch
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if a._job:
        st, out, crash, repo = a._job
        run_job(st, out, None if repo == "-" else repo, a.preset, dev, crash == "1")
        return
    if a.hf_repo and not os.environ.get("HF_TOKEN"):
        sys.exit("--hf-repo needs HF_TOKEN set (Kaggle: Add-ons > Secrets)")
    tmp = Path(tempfile.mkdtemp(prefix="drill_"))
    if a.hf_repo:                       # start the drill folder in the repo clean
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(a.hf_repo, private=True, exist_ok=True)
        old = [f for f in api.list_repo_files(a.hf_repo) if f.startswith("resume_drill")]
        for f in old:
            api.delete_file(f, a.hf_repo, commit_message="clean drill")
    repo = a.hf_repo or "-"

    def job(name, crash, store):
        cmd = [sys.executable, "-m", "student.resume_drill", "--preset", a.preset, "--device", dev,
               "--_job", str(store), str(tmp / f"{name}.json"), "1" if crash else "0", repo if name != "A" else "-"]
        r = subprocess.run(cmd, cwd=Path(__file__).resolve().parent.parent)
        return r.returncode

    print(f"drill on {dev}, preset {a.preset}, {EPOCHS * STEPS_PER_EPOCH} steps, kill at {CRASH_AT}, "
          f"checkpoint every {CKPT_EVERY}" + (f", via Hugging Face {a.hf_repo}" if a.hf_repo else ", local only"), flush=True)
    rc_a = job("A", False, tmp / "storeA")
    rc_b = job("B", True, tmp / "storeB")
    if a.hf_repo:
        shutil.rmtree(tmp / "storeB")   # fresh session: nothing local, C must download
    rc_c = job("C", False, tmp / "storeB")
    A = json.loads((tmp / "A.json").read_text())
    C = json.loads((tmp / "C.json").read_text()) if (tmp / "C.json").exists() else {"losses": [], "messages": []}
    la = dict((s, l) for s, l in A["losses"])
    lc = dict((s, l) for s, l in C["losses"])
    first_c = min(lc) if lc else None
    diffs = [abs(la[s] - lc[s]) for s in lc]
    resumed_msg = [m for m in C["messages"] if "resumed" in m]
    lab_ok, lab_todo = labelling_drill(tmp, a.hf_repo)
    checks = {
        "uninterrupted run finished": rc_a == 0,
        "killed run died at step 170 (exit 17)": rc_b == 17,
        "resumed run finished": rc_c == 0,
        "resumed from the step-160 checkpoint": first_c == 161 and bool(resumed_msg),
        "every later step's loss matches (max diff < 0.001)": bool(diffs) and max(diffs) < 1e-3 and max(lc) == max(la),
        "labelling skips the 3 saved shards and does the other 3": lab_ok,
    }
    for k, v in checks.items():
        print(f"  [{'ok' if v else 'FAIL'}] {k}")
    if resumed_msg:
        print("  " + resumed_msg[0])
    if diffs:
        print(f"  steps compared: {len(diffs)}, max loss difference {max(diffs):.2e}")
    ok = all(checks.values())
    print("RESUME DRILL: " + ("PASS" if ok else "FAIL"), flush=True)
    shutil.rmtree(tmp, ignore_errors=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
