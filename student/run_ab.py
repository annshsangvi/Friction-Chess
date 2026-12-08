"""Recipe v2 test: Run A (all recipe v2 changes) and Run B (v2 without the board attention bias), on exactly the data
of the scale test, compared with the scale test's result (53.31% top-1).

  python -m student.run_ab --work /kaggle/working --hf-repo <you>/friction-ckpt

Every stage is skipped when its result already exists (locally, in an attached Kaggle input, or in the private
Hugging Face repo), so running the same command again after a stop continues where it left off:
  1 games    the same 43,000 Lichess 2026-10 games (2000+) as the scale test     HF: ab/games.jsonl
  2 labels   Allie 2.0 soft labels, one shard per 250 games                      HF: labels_scale43k/shard_*.npz
  3 build    memory-mapped training arrays (pilot8k split: same val/test games) rebuilt each session (~15 min)
  4 run A    s6v2: board attention bias, Fourier clock + previous think time, ratings on every square,
             RMSNorm/QK-norm/SwiGLU, think-time head, Muon, linear decay, weight-average blend   HF: ab/result_A.json
  5 run B    s6v2_nogab: the same without the board attention bias                              HF: ab/result_B.json
  6 summary  RESULTS_AB.txt: A vs the scale test, B vs A, speed, and what to adopt
Training saves every 20 minutes to HF (train_abA_s6v2/, train_abB_s6v2_nogab/) and resumes mid-epoch. The whole job stops
itself cleanly after --max-hours (default 7) and says "run again to continue".
"""
from __future__ import annotations

import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path

BASELINE = {"name": "scale test (v1 recipe, s6, same data)", "top1": 53.31, "allie_top1": 60.90, "allie_logloss": 1.141}
VARIANTS = {"A": dict(preset="s6v2", opt="muon", schedule="linear", ema=True),
            "B": dict(preset="s6v2_nogab", opt="muon", schedule="linear", ema=True)}
LABEL_PREFIX = "labels_scale43k"


def log(*a):
    print(*a, flush=True)


class Job:
    def __init__(self, a):
        from .checkpoint import Store, TimeGuard
        self.a = a
        self.work = Path(a.work)
        self.work.mkdir(parents=True, exist_ok=True)
        # One deadline for the whole notebook: a retry after a crash continues the same 7 hours, it does not get new ones.
        start = (a.deadline - a.max_hours * 3600) if a.deadline else None
        self.guard = TimeGuard(a.max_hours, start=start)
        self.meta = Store(self.work / "ab_meta", repo=a.hf_repo, prefix="ab", log=log)
        self.games = self.work / "games.jsonl"
        self.labels = self.work / "labels"
        self.data = self.work / "ab_data"

    def remaining(self):
        return max(0.05, self.a.max_hours - self.guard.elapsed_h())

    def inputs(self, pattern):
        """Files matching pattern under /kaggle/input (an attached earlier notebook output), or under --inputs."""
        roots = [Path(p) for p in (self.a.inputs or [])] + [Path("/kaggle/input")]
        return [f for r in roots if r.exists() for f in sorted(r.rglob(pattern))]

    # ------------------------------------------------------------------ stage 1
    def stage_games(self):
        if self.games.exists() and self.games.stat().st_size > 0:
            return log("games: already here")
        if self.meta.has("games.jsonl"):
            shutil.copy(self.meta.fetch("games.jsonl"), self.games)
            return log("games: downloaded from the Hugging Face repo")
        found = [f for f in self.inputs("games.jsonl")]
        if found:
            shutil.copy(found[0], self.games)
            log(f"games: copied from {found[0]}")
        else:
            log("games: reading the Lichess 2026-10 dump (same filter and order as the scale test)")
            subprocess.run([sys.executable, "-m", "student.lichess_games", "--month", "2026-10", "--n", "43000",
                            "--min-elo", "2000", "--out", str(self.games)], check=True)
        shutil.copy(self.games, self.meta.dir / "games.jsonl")
        self.meta.put_file(self.meta.dir / "games.jsonl", wait=True)

    # ------------------------------------------------------------------ stage 2
    def n_shards(self):
        n = sum(1 for l in open(self.games) if l.strip())
        return (n + 249) // 250

    def stage_labels(self):
        self.labels.mkdir(parents=True, exist_ok=True)
        for f in self.inputs("shard_*.npz"):           # shards from the scale test's saved output, if attached
            dst = self.labels / f.name
            if not dst.exists():
                shutil.copy(f, dst)
        need = self.n_shards()
        have = len(list(self.labels.glob("shard_*.npz")))
        if have < need:
            log(f"labels: {have}/{need} shards here; labelling the rest with Allie 2.0 (uploads each shard)")
            cmd = [sys.executable, "-m", "student.allie_label", "--games", str(self.games), "--out", str(self.labels),
                   "--max-hours", f"{self.remaining():.2f}"]
            if self.a.hf_repo:
                cmd += ["--hf-repo", self.a.hf_repo, "--hf-prefix", LABEL_PREFIX]
            subprocess.run(cmd, check=True)
        if self.a.hf_repo:                               # bring every shard local (some may exist only in the repo)
            from .checkpoint import Store
            st = Store(self.labels, repo=self.a.hf_repo, prefix=LABEL_PREFIX, log=log)
            for n in st.remote_names():
                if n.startswith("shard_") and n.endswith(".npz"):
                    st.fetch(n)
        have = len(list(self.labels.glob("shard_*.npz")))
        log(f"labels: {have}/{need} shards")
        if have >= need:                                  # the shards must belong to these games
            import numpy as np
            ids = {json.loads(l)["id"] for l in open(self.games) if l.strip()}
            gids = set()
            for f in self.labels.glob("shard_*.npz"):
                gids |= {str(g) for g in np.load(f)["gid"]}
            stray, covered = len(gids - ids), len(gids & ids) / max(1, len(ids))
            log(f"labels: {len(gids)} labelled games, {covered:.1%} of the games, {stray} from other games")
            if stray or covered < 0.95:
                sys.exit("label shards do not match games.jsonl (wrong attached input?): remove the input and rerun")
        return have >= need

    # ------------------------------------------------------------------ stage 3
    def stage_build(self):
        from . import dataset
        if (self.data / "counts.json").exists() and (self.data / "train" / "tt.npy").exists():
            return log("data: already built")
        games = [json.loads(l) for l in open(self.games) if l.strip()]
        log(f"data: building from {len(games)} games")
        dataset.build_to_dir(games, dataset.load_labels(self.labels), self.data, mode=self.a.split,
                             workers=self.a.workers, log=log)

    # ------------------------------------------------------------------ stages 4, 5
    def stage_train(self, name):
        from . import dataset
        from .checkpoint import Store, TimeGuard
        from .train import teacher_scores, to_device, train
        out_name = f"result_{name}.json"
        if self.meta.has(out_name):
            log(f"run {name}: finished earlier")
            return json.loads(self.meta.fetch(out_name).read_text())
        v = VARIANTS[name]
        splits = dataset.load(self.data)
        tag = f"ab{name}_{v['preset']}"                  # own checkpoint folder per run, never shared
        store = Store(self.work / f"ckpt_{tag}", repo=self.a.hf_repo, prefix=f"train_{tag}", log=log)
        guard = TimeGuard(self.remaining())
        log(f"run {name}: {v}")
        res, model = train(splits, "soft", epochs=self.a.epochs, bs=self.a.bs, lr=self.a.lr, device=self.a.device,
                           store=store, guard=guard, ckpt_minutes=self.a.ckpt_minutes,
                           save_model=str(self.work / f"student_{tag}.pt"), log=log, **v)
        if res.get("stopped"):
            return None
        res["variant"] = v
        res["allie_on_test"] = teacher_scores(to_device(splits["test"], "cpu"))
        res["speed_ms_per_position_batch512"] = speed(model, self.a.device)
        p = self.meta.dir / out_name
        p.write_text(json.dumps(res, indent=1, default=str))
        self.meta.put_file(p, wait=True)
        return res

    # ------------------------------------------------------------------ baseline (optional, no GPU time)
    def baseline(self):
        """Evaluate the scale test's own model on the same test positions, if its file is available (attached
        input, --inputs, or ab/student_scale.pt in the repo). Otherwise only its recorded top-1 is used."""
        out = dict(BASELINE)
        cands = self.inputs("student_scale.pt")
        if not cands and self.meta.has("student_scale.pt"):
            cands = [self.meta.fetch("student_scale.pt")]
        if not cands:
            res = self.inputs("scale_result.json")
            if res:
                summ = json.loads(res[0].read_text()).get("summary", {})
                if "logloss" in summ:
                    out.update(top1=summ["top1"], logloss=summ["logloss"], note=f"read from {res[0]}")
                    return out
            out["note"] = "student_scale.pt not found: comparing on its recorded top-1 only"
            return out
        import torch
        from . import dataset
        from .model import make
        from .train import evaluate, to_device
        c = torch.load(cands[0], map_location="cpu", weights_only=False)
        m = make(c.get("preset", "s6"), **c.get("kw", {}))
        m.load_state_dict(c["model"])
        dev = torch.device(self.a.device)
        r = evaluate(m.to(dev), to_device(dataset.load(self.data)["test"], dev))
        out.update(top1=round(r["top1"], 2), logloss=round(r["logloss"], 4), note=f"re-scored from {cands[0]}")
        out["speed_ms_per_position_batch512"] = speed(m, self.a.device)
        return out


def speed(model, device, batch=512, reps=20):
    import torch
    from .encode import GLOB, GLOBX
    dev = torch.device(device)
    m = model.to(dev).eval()
    b = torch.randint(0, 13, (batch, 8, 64), dtype=torch.uint8, device=dev)
    g = torch.zeros(batch, GLOB, device=dev)
    args = (b, g, torch.zeros(batch, GLOBX, device=dev)) if getattr(m, "v2", False) else (b, g)
    sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
        for _ in range(3):
            m(*args)
        sync()
        t = time.perf_counter()
        for _ in range(reps):
            m(*args)
        sync()
    return round(1000 * (time.perf_counter() - t) / reps / batch, 4)


def verdict(base, A, B):
    """Plain-language decision from the agreed rules."""
    lines = []
    ta = A["test"]
    d1 = ta["top1"] - base["top1"]
    dl = (base["logloss"] - ta["logloss"]) if "logloss" in base else None
    adopt = d1 >= 1.0 or (dl is not None and dl >= 0.03)
    lines.append(f"Run A vs scale test: top-1 {ta['top1']:.2f}% vs {base['top1']:.2f}% ({d1:+.2f} points)"
                 + (f", log-loss {ta['logloss']:.4f} vs {base['logloss']:.4f} ({-dl:+.4f})" if dl is not None else
                    f", log-loss {ta['logloss']:.4f} (scale test log-loss not available)"))
    lines.append("  -> ADOPT recipe v2 for the big run" if adopt else
                 "  -> KEEP the v1 recipe: v2 did not clear +1 point top-1 or -0.03 log-loss; spend the hours on data")
    if B is not None:
        tb = B["test"]
        g = ta["top1"] - tb["top1"]
        gl = tb["logloss"] - ta["logloss"]
        lines.append(f"Run B (no attention bias) vs A: top-1 {tb['top1']:.2f}% vs {ta['top1']:.2f}% (bias worth {g:+.2f} "
                     f"points, {gl:+.4f} log-loss); speed {B.get('speed_ms_per_position_batch512')} vs "
                     f"{A.get('speed_ms_per_position_batch512')} ms/position")
        if g >= 0.5:
            lines.append("  -> KEEP the attention bias")
        elif g <= 0.3 and gl < 0.01:
            lines.append("  -> DROP the attention bias (too little gain for its cost)")
        else:
            lines.append("  -> UNCLEAR: small gain; keep it only if the speed cost is acceptable")
    if "think_top1" in ta:
        lines.append(f"Think-time head (new engine signal): top-1 class {ta['think_top1']:.1f}%, log-loss "
                     f"{ta['think_logloss']:.3f} on {ta['think_n']} test positions")
    sanity = A.get("allie_on_test", {}).get("top1")
    if sanity is not None and abs(sanity - base["allie_top1"]) > 0.3:
        lines.append(f"WARNING: Allie scores {sanity:.2f}% on this test set but {base['allie_top1']}% on the scale "
                     "test's: the test positions differ, so the comparison with 53.31% is not like for like")
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default="/kaggle/working")
    ap.add_argument("--hf-repo", help="private Hugging Face repo (needs HF_TOKEN); everything resumes from it")
    ap.add_argument("--inputs", nargs="*", help="extra folders to search for games.jsonl, shard_*.npz, student_scale.pt")
    ap.add_argument("--runs", default="AB", help="which runs, in order (A, B or AB)")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-hours", type=float, default=7.0)
    ap.add_argument("--deadline", type=float, help="unix time when the whole job must stop (set once by the notebook)")
    ap.add_argument("--ckpt-minutes", type=float, default=20.0)
    ap.add_argument("--split", default="pilot8k", help="pilot8k = the scale test's validation and test games (keep it)")
    a = ap.parse_args(argv)
    if a.hf_repo and not os.environ.get("HF_TOKEN"):
        sys.exit("HF_TOKEN is not set: add it in Kaggle (Add-ons > Secrets) and attach it to this notebook")
    job = Job(a)
    job.stage_games()
    def stopped(msg):
        log("STOPPED: " + msg)
        (Path(a.work) / "RESULTS_AB.txt").write_text("STOPPED (not finished, nothing lost): " + msg + "\n")
        return 0
    if not job.stage_labels():
        return stopped("labelling is not finished (time limit). Progress is saved: run the notebook again to continue.")
    job.stage_build()
    res = {}
    for name in a.runs:
        r = job.stage_train(name)
        if r is None:
            return stopped(f"run {name} hit the time limit. Progress is saved: run the notebook again to continue.")
        res[name] = r
    base = job.baseline()
    lines = [f"Recipe v2 test, {time.strftime('%Y-%m-%d %H:%M')} UTC", f"Baseline: {base}"]
    for n, r in res.items():
        t = r["test"]
        lines.append(f"Run {n} ({r['variant']['preset']}, {r['params_m']}M params, {r['seconds'] / 3600:.2f} h, best "
                     f"{r['best_val'].get('epoch')}): test top-1 {t['top1']:.2f}%, log-loss {t['logloss']:.4f}, "
                     f"agrees with Allie {t.get('agree_with_allie', 0):.2f}%")
    if "A" in res:
        lines += verdict(base, res["A"], res.get("B"))
    text = "\n".join(lines)
    print("\n" + text)
    (Path(a.work) / "RESULTS_AB.txt").write_text(text + "\n")
    p = job.meta.dir / "RESULTS_AB.txt"
    p.write_text(text + "\n")
    job.meta.put_file(p, wait=True)
    return 0


if __name__ == "__main__":
    code = main()
    # Exit hard: the work is done and every upload has been waited for, but a library thread (Hugging Face upload
    # workers) can keep the interpreter alive after main() returns. A Kaggle commit then shows "Running" and burns GPU
    # quota with nothing happening. os._exit ends the process now, whatever threads remain.
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(code or 0)
