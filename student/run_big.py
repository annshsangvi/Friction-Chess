"""The big run: ~15M new positions, recipe v2, both Kaggle T4s busy at once, everything resumable.

  python -m student.run_big --hf-repo <you>/friction-ckpt --deadline <unix time>      (the notebook does this)

One command per session; rerun it until RESULTS_BIG.txt says FINISHED. Each stage skips what is already done
(locally or in the private Hugging Face repo):
  1 select + label   a CPU process picks the games (select_games.py) while one Allie 2.0 labeller per GPU labels the
                     chunks as they appear (GPU 0 takes even chunks, GPU 1 odd ones); each file is uploaded when done
  2 build            compact training files on local disk (bigdata.py), rebuilt each session from the repo's files
  3 train            one model per GPU at the same time: s6v2 (7.3M) on GPU 0, m23v2 (26M) on GPU 1, both with the
                     source flag; checkpoints every 20 minutes to the repo, resumed mid-epoch
  4 results          RESULTS_BIG.txt: test scores, the agreed gates, and how busy each GPU was
A GPU monitor runs nvidia-smi every minute (gpu_log.csv) and reports any GPU that sat under 50% busy for 10+ minutes
while it had work. Every process stops itself at the deadline, saved; nothing else needs to be done.
"""
from __future__ import annotations

import argparse, json, os, shutil, subprocess, sys, threading, time
from pathlib import Path

PRESETS = {"s6v2": dict(epochs=3), "m23v2": dict(epochs=2)}   # GPU 0, GPU 1
RECIPE = dict(opt="muon", schedule="linear", ema=True, src=True)
TOPK = 32
PILOT = {"name": "recipe v2 Run A (2.8M positions)", "top1": 57.49, "logloss": 1.2644}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def hours_left(deadline):
    return max(0.02, (deadline - time.time()) / 3600) if deadline else 7.0


def gpu_count():
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30).stdout
        return sum(1 for l in out.splitlines() if l.startswith("GPU "))
    except Exception:
        return 0


# ------------------------------------------------------------------ GPU monitor
class GpuMonitor(threading.Thread):
    """nvidia-smi every `every` s -> gpu_log.csv; a summary line every 5 min; warnings for idle GPUs during work."""

    def __init__(self, path, every=60):
        super().__init__(daemon=True)
        self.path, self.every, self.stage, self.busy_gpus = Path(path), every, "start", set()
        self.low_since, self.warnings, self.samples, self.stop_flag = {}, [], {}, False

    def read(self):
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout
        rows = []
        for line in out.strip().splitlines():
            i, u, m, t = [x.strip() for x in line.split(",")]
            rows.append((int(i), int(u), int(m), int(t)))
        return rows

    def run(self):
        last_print = 0
        with open(self.path, "a") as f:
            while not self.stop_flag:
                try:
                    rows = self.read()
                except Exception:
                    time.sleep(self.every)
                    continue
                now = time.time()
                for i, u, m, t in rows:
                    f.write(f"{int(now)},{self.stage},{i},{u},{m},{t}\n")
                    self.samples.setdefault((self.stage, i), []).append(u)
                    if i in self.busy_gpus and u < 50:
                        self.low_since.setdefault(i, now)
                        if now - self.low_since[i] >= 600:
                            w = f"GPU {i} under 50% busy for 10+ minutes during '{self.stage}'"
                            if w not in self.warnings:
                                self.warnings.append(w)
                                log("WARNING:", w)
                    else:
                        self.low_since.pop(i, None)
                f.flush()
                if now - last_print >= 300:
                    last_print = now
                    log("GPU use: " + " | ".join(f"GPU {i}: {u}% busy, {m / 1024:.1f}/{t / 1024:.0f} GB" for i, u, m, t in rows))
                time.sleep(self.every)

    def set_stage(self, stage, busy):
        self.stage, self.busy_gpus = stage, set(busy)
        self.low_since = {}

    def summary(self):
        out = []
        for (stage, i), us in sorted(self.samples.items()):
            if stage == "start":
                continue
            out.append(f"  {stage}: GPU {i} average {sum(us) / len(us):.0f}% busy over {len(us)} samples")
        return out


# ------------------------------------------------------------------ label worker (one per GPU)
def label_worker(a):
    from .checkpoint import Store, TimeGuard
    from .allie_label import label_all, load_allie, ops_from_allie
    import numpy as np
    games = Store(Path(a.scratch) / "games", repo=a.hf_repo, prefix="big/games", log=log)
    labels = Store(Path(a.scratch) / "labels", repo=a.hf_repo, prefix="big/labels", log=log)
    guard = TimeGuard(hours_left(a.deadline))
    ready = Path(a.scratch) / f"allie_ready_{a.gpu}"
    if a.gpu > 0:                         # load Allie one GPU at a time: two at once can run out of CPU RAM
        prev = Path(a.scratch) / f"allie_ready_{a.gpu - 1}"
        t0 = time.time()
        while not prev.exists() and time.time() - t0 < 900:
            time.sleep(5)
    if a.fake_labels:
        ops = None
    else:
        m = load_allie(a.allie_repo)
        ops = ops_from_allie(m)
    ready.touch()
    log(f"labeller GPU {a.gpu}: ready")
    ended = Path(a.scratch) / "selection_ended"

    def mine(name):
        if name.startswith("test_"):
            return (name == "test_sep.jsonl") == (a.gpu == 0) if a.of > 1 else True
        num = int(name.split("_")[1].split(".")[0])
        return num % a.of == a.gpu

    done_n = 0
    while True:
        if guard.stop():
            log(f"labeller GPU {a.gpu}: deadline reached after {done_n} files; the rest continues next session")
            break
        names = {f.name for f in games.dir.iterdir()} | set(games.remote_names())
        have = {f.name for f in labels.dir.iterdir()} | set(labels.remote_names())
        todo = sorted(n for n in names if n.endswith(".jsonl") and (n.startswith(("lc_", "otb_", "test_")))
                      and mine(n) and n.replace(".jsonl", ".npz") not in have)
        todo.sort(key=lambda n: (not n.startswith("test_"), n))       # test sets first
        if not todo:
            finished = ended.exists() or (games.has("lichess_done.json") and (a.skip_otb or games.has("otb_done.json")))
            if finished:
                break
            time.sleep(20)
            continue
        name = todo[0]
        gs = [json.loads(l) for l in open(games.fetch(name)) if l.strip()]
        t0 = time.time()
        if a.fake_labels:
            got = fake_label_rows(gs)
        else:
            got = {i: r for i, *r in ((x[0], x[1], x[2], x[3]) for x in label_all(gs, ops, topk=TOPK, log=lambda *_: None))}
        keep = [i for i in range(len(gs)) if i in got]
        out = labels.dir / name.replace(".jsonl", ".npz")
        tmp = labels.dir / ("tmp_" + out.name)
        np.savez(tmp, gid=np.array([gs[i]["id"] for i in keep]), count=np.array([len(got[i][0]) for i in keep]),
                 top_idx=np.concatenate([got[i][0] for i in keep]) if keep else np.zeros((0, TOPK), np.int16),
                 top_p=np.concatenate([got[i][1] for i in keep]) if keep else np.zeros((0, TOPK), np.float16),
                 wdl=np.concatenate([got[i][2] for i in keep]) if keep else np.zeros((0, 3), np.float16))
        os.replace(tmp, out)
        labels.put_file(out)
        done_n += 1
        n_pos = sum(len(got[i][0]) for i in keep)
        log(f"labeller GPU {a.gpu}: {name} {len(keep)} games, {n_pos:,} positions, "
            f"{1000 * (time.time() - t0) / max(n_pos, 1):.2f} ms/position")
    labels.wait()
    if labels.upload_errors:
        sys.exit(f"{labels.upload_errors} label uploads failed")


def fake_label_rows(gs):
    """CPU tests: a made-up teacher (most of the mass on the real move)."""
    import numpy as np
    from .encode import game_arrays
    from .bigdata import topk_from_legal
    out = {}
    for i, g in enumerate(gs):
        a = game_arrays(g)
        if a is None:
            continue
        p = (a["legal"] >= 0) * 0.1
        p[np.arange(len(p)), a["target_pos"]] = 3.0
        p = p / p.sum(1, keepdims=True)
        idx, pr = topk_from_legal(p, a["legal"], TOPK)
        out[i] = (idx, pr, np.tile(np.array([0.4, 0.3, 0.3], dtype=np.float16), (len(p), 1)))
    return out


# ------------------------------------------------------------------ train worker (one per GPU)
def train_worker(a):
    import torch
    from .bigdata import BigData, teacher_scores
    from .checkpoint import Store, TimeGuard
    from .train import evaluate, train
    d = Path(a.data)
    tests = {k: BigData(d / k) for k in ("test_sep", "test_pilot", "test_otb") if (d / k / "meta.json").exists()
             and json.loads((d / k / "meta.json").read_text())["positions"] > 0}
    splits = {"train": BigData(d / "train"), "val": BigData(d / "val"), "test": tests.get("test_sep")}
    tag = f"big_{a.preset}"
    store = Store(Path(a.scratch) / f"ckpt_{tag}", repo=a.hf_repo, prefix=f"train_{tag}", log=log)
    meta = Store(Path(a.scratch) / "meta", repo=a.hf_repo, prefix="big", log=log)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    res, model = train(splits, "soft", preset=a.preset, epochs=a.epochs, bs=a.bs, lr=a.lr, device=dev, store=store,
                       guard=TimeGuard(hours_left(a.deadline)), ckpt_minutes=a.ckpt_minutes, log=log,
                       save_model=str(Path(a.scratch) / f"student_{tag}.pt"), log_every=a.log_every, **RECIPE)
    if res.get("stopped"):
        log(f"{a.preset}: stopped at the deadline, saved; continues next session")
        sys.exit(3)
    res["tests"] = {}
    for k, t in tests.items():
        res["tests"][k] = {"student": evaluate(model, t), "allie": teacher_scores(t)}
    from .run_ab import speed
    res["speed_ms_per_position_batch512"] = speed(model, dev)
    p = meta.dir / f"result_{a.preset}.json"
    p.write_text(json.dumps(res, indent=1, default=str))
    meta.put_file(p, wait=True)
    log(f"{a.preset}: finished; " + ", ".join(f"{k} top-1 {v['student']['top1']:.2f}%" for k, v in res["tests"].items()))


# ------------------------------------------------------------------ orchestrator
class Run:
    def __init__(self, a):
        from .checkpoint import Store
        self.a = a
        self.work, self.scratch = Path(a.work), Path(a.scratch)
        self.work.mkdir(parents=True, exist_ok=True)
        self.scratch.mkdir(parents=True, exist_ok=True)
        self.meta = Store(self.scratch / "meta", repo=a.hf_repo, prefix="big", log=log)
        self.games = Store(self.scratch / "games", repo=a.hf_repo, prefix="big/games", log=log)
        self.labels = Store(self.scratch / "labels", repo=a.hf_repo, prefix="big/labels", log=log)
        self.ngpu = a.gpus if a.gpus is not None else gpu_count()
        self.mon = GpuMonitor(self.work / "gpu_log.csv") if self.ngpu else None
        self.lines = []

    def py(self, *args, gpu=None, logname=None):
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        out = open(self.work / logname, "a") if logname else None
        return subprocess.Popen([sys.executable, "-m", *args], env=env, stdout=out, stderr=subprocess.STDOUT,
                                cwd=Path(__file__).resolve().parent.parent)

    def common(self):
        c = ["--scratch", str(self.scratch), "--deadline", str(self.a.deadline or time.time() + 7 * 3600)]
        return c + (["--hf-repo", self.a.hf_repo] if self.a.hf_repo else [])

    def stage_label(self):
        names = {f.name for f in self.games.dir.iterdir()} | set(self.games.remote_names())
        selected = "lichess_done.json" in names and ("otb_done.json" in names or self.a.skip_otb)
        if not selected and not (self.a.lichess_file or self.a.select_here):
            # Never let GPUs wait on the download again: selection runs in its own CPU-only notebook.
            log("games are not selected yet: run student/kaggle_big_select.ipynb (CPU only) first; stopping now")
            self.lines.append("NOT STARTED: games are not selected yet. Run kaggle_big_select.ipynb (CPU only, no GPU "
                              "hours) until it prints SELECTION FINISHED, then run this notebook again.")
            return False
        if "lichess_done.json" in names and ("otb_done.json" in names or self.a.skip_otb):
            have = {f.name for f in self.labels.dir.iterdir()} | set(self.labels.remote_names())
            todo = [n for n in names if n.endswith(".jsonl") and n.replace(".jsonl", ".npz") not in have]
            if not todo:
                return log("select + label: already done") or True
        (self.scratch / "selection_ended").unlink(missing_ok=True)
        for f in self.scratch.glob("allie_ready_*"):
            f.unlink()
        sel = ["student.select_games", "--dir", str(self.games.dir), "--month", self.a.month,
               "--train-positions", str(self.a.train_positions), "--otb-games", str(self.a.otb_games)]
        sel += (["--hf-repo", self.a.hf_repo] if self.a.hf_repo else []) + (["--skip-otb"] if self.a.skip_otb else [])
        if self.a.lichess_file:
            sel += ["--lichess-file", self.a.lichess_file]
        if self.a.chunk:
            sel += ["--chunk", str(self.a.chunk)]
        log("select + label: game selection on the CPU, one Allie labeller per GPU")
        ps = self.py(*sel, logname="select.log")
        n = max(1, self.ngpu)
        extra = (["--fake-labels"] if self.a.fake_labels else []) + (["--skip-otb"] if self.a.skip_otb else [])
        workers = [self.py("student.run_big", "label-worker", "--gpu", str(i), "--of", str(n), *self.common(), *extra,
                           gpu=i if self.ngpu else None, logname=f"label_gpu{i}.log") for i in range(n)]
        if self.mon:
            self.mon.set_stage("labelling", range(self.ngpu))
        rc_sel = ps.wait()
        (self.scratch / "selection_ended").touch()
        log(f"game selection ended (exit {rc_sel}); see select.log")
        rcs = [w.wait() for w in workers]
        log(f"labellers ended (exit codes {rcs})")
        if rc_sel != 0:
            self.lines.append("Game selection failed: see select.log (it resumes next session)")
            return False
        names = {f.name for f in self.games.dir.iterdir()} | set(self.games.remote_names())
        have = {f.name for f in self.labels.dir.iterdir()} | set(self.labels.remote_names())
        todo = [n for n in names if n.endswith(".jsonl") and n.replace(".jsonl", ".npz") not in have]
        if todo:
            self.lines.append(f"STOPPED during labelling: {len(todo)} files left; run again to continue")
            return False
        return True

    def stage_build(self):
        from . import bigdata
        data = self.scratch / "data"
        if (data / "train" / "meta.json").exists():
            return log("build: already built this session")
        for st in (self.games, self.labels):                 # bring every file local
            for n in st.remote_names():
                st.fetch(n)
        pairs = lambda pre: [(self.games.dir / n, self.labels.dir / n.replace(".jsonl", ".npz"))
                             for n in sorted(f.name for f in self.games.dir.glob(f"{pre}_*.jsonl"))]
        log(f"build: {len(pairs('lc'))} Lichess + {len(pairs('otb'))} over-the-board chunks -> {data}")
        bigdata.build(pairs("lc") + pairs("otb"), {"train": data / "train", "val": data / "val"},
                      workers=self.a.workers, log=log)
        for t in ("test_sep", "test_otb"):
            gf = self.games.dir / f"{t}.jsonl"
            if gf.exists() and gf.stat().st_size:
                bigdata.build([(gf, self.labels.dir / f"{t}.npz")], {"train": data / t}, workers=1, val=False, log=log)
        self.pilot_test(data / "test_pilot")

    def pilot_test(self, out):
        """The recipe v2 test set (Oct 2026, 2000+, games 6800-8000 of the A/B run), for the like-for-like gate."""
        from . import bigdata, dataset
        from .checkpoint import Store
        from .encode import game_arrays
        import numpy as np
        try:
            ab = Store(self.scratch / "ab", repo=self.a.hf_repo, prefix="ab", log=log)
            lab = Store(self.scratch / "ab_labels", repo=self.a.hf_repo, prefix="labels_scale43k", log=log)
            if not ab.has("games.jsonl"):
                return log("pilot test: ab/games.jsonl not in the repo, skipped")
            games = [json.loads(l) for l in open(ab.fetch("games.jsonl")) if l.strip()][6800:8000]
            for s in range(27, 32):
                n = f"shard_{s:05d}.npz"
                if lab.has(n):
                    lab.fetch(n)
            full = dataset.load_labels(lab.dir)
            games = [g for g in games if g["id"] in full]
            tmp = self.scratch / "pilot_tmp"
            tmp.mkdir(exist_ok=True)
            idxs, ps, ws = [], [], []
            for g in games:
                p, w = full[g["id"]]
                i, pr = bigdata.topk_from_legal(p, game_arrays(g)["legal"], TOPK)
                idxs.append(i); ps.append(pr); ws.append(w)
            (tmp / "g.jsonl").write_text("".join(json.dumps(g) + "\n" for g in games))
            np.savez(tmp / "l.npz", gid=np.array([g["id"] for g in games]), count=np.array([len(i) for i in idxs]),
                     top_idx=np.concatenate(idxs), top_p=np.concatenate(ps), wdl=np.concatenate(ws))
            bigdata.build([(tmp / "g.jsonl", tmp / "l.npz")], {"train": out}, workers=1, val=False, log=log)
        except Exception as e:
            log(f"pilot test skipped ({type(e).__name__}: {e})")

    def stage_train(self):
        names = list(PRESETS)
        if self.a.presets:
            names = self.a.presets.split(",")
        todo = [p for p in names if not self.meta.has(f"result_{p}.json")]
        if not todo:
            return log("train: all models finished earlier") or True
        data = self.scratch / "data"
        args = lambda p, g: ["student.run_big", "train-worker", "--preset", p, "--data", str(data),
                             "--epochs", str(self.a.epochs or PRESETS.get(p, {}).get("epochs", 3)),
                             "--bs", str(self.a.bs), "--lr", str(self.a.lr), "--log-every", str(self.a.log_every),
                             *self.common()]
        if self.ngpu >= 2:
            log(f"train: {', '.join(todo)} side by side, one per GPU")
            if self.mon:
                self.mon.set_stage("training", range(min(len(todo), self.ngpu)))
            ps = [self.py(*args(p, i), gpu=i, logname=f"train_{p}.log") for i, p in enumerate(todo[: self.ngpu])]
            rcs = [p.wait() for p in ps]
        else:
            log(f"train: only {self.ngpu} GPU visible: {', '.join(todo)} one after another")
            if self.mon:
                self.mon.set_stage("training", range(self.ngpu))
            rcs = []
            for p in todo:
                rcs.append(self.py(*args(p, 0), gpu=0 if self.ngpu else None, logname=f"train_{p}.log").wait())
                if rcs[-1] != 0:
                    break
        log(f"train: exit codes {rcs} (3 = stopped at the deadline, saved)")
        return all(self.meta.has(f"result_{p}.json") for p in names)

    def results(self, finished):
        import json as _j
        L = [f"Big run, {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}"] + self.lines
        R = {}
        for p in (self.a.presets.split(",") if self.a.presets else PRESETS):
            if self.meta.has(f"result_{p}.json"):
                R[p] = _j.loads(self.meta.fetch(f"result_{p}.json").read_text())
        for p, r in R.items():
            L.append(f"{p} ({r.get('params_m')}M params, best {r['best_val'].get('epoch')}, "
                     f"{r.get('speed_ms_per_position_batch512')} ms/position):")
            for k, v in r.get("tests", {}).items():
                s, al = v["student"], v["allie"]
                L.append(f"  {k}: top-1 {s['top1']:.2f}% (Allie {al['top1']:.2f}%), log-loss {s['logloss']:.4f} "
                         f"(Allie {al['logloss']:.4f}), agrees with Allie {s.get('agree_with_allie', 0):.1f}%, n={s['n']}")
        s6 = R.get("s6v2", {}).get("tests", {}).get("test_pilot", {}).get("student")
        m23 = R.get("m23v2", {}).get("tests", {}).get("test_pilot", {}).get("student")
        if s6:
            d = s6["top1"] - PILOT["top1"]
            L.append(f"Gate (data): s6v2 on the recipe v2 test {s6['top1']:.2f}% vs {PILOT['top1']}% ({d:+.2f} points) -> "
                     + ("the new data helped (>= +1 point)" if d >= 1 else "less than +1 point: more data alone is not enough"))
        if s6 and m23:
            d = m23["top1"] - s6["top1"]
            L.append(f"Gate (size): m23v2 {m23['top1']:.2f}% vs s6v2 {s6['top1']:.2f}% ({d:+.2f}) -> "
                     + ("KEEP the 26M model" if d >= 2 else "keep s6v2 (26M not worth 2.5x slower on the Mac)"))
        if self.mon:
            L += ["GPU use:"] + self.mon.summary() + [f"WARNING: {w}" for w in self.mon.warnings]
        L.append("FINISHED: all models trained" if finished else "STOPPED: progress is saved; run the notebook again to continue")
        text = "\n".join(L) + "\n"
        (self.work / "RESULTS_BIG.txt").write_text(text)
        (self.meta.dir / "RESULTS_BIG.txt").write_text(text)
        self.meta.put_file(self.meta.dir / "RESULTS_BIG.txt", wait=True)
        print(text, flush=True)

    def go(self):
        free = shutil.disk_usage(self.scratch).free / 1e9
        log(f"scratch {self.scratch}: {free:.0f} GB free" + ("  WARNING: under 25 GB, the build may not fit" if free < 25 else ""))
        if self.mon:
            self.mon.start()
            log(f"{self.ngpu} GPU(s) visible")
        finished = False
        try:
            if self.stage_label() and hours_left(self.a.deadline) > 0.5:
                if self.mon:
                    self.mon.set_stage("build", [])
                self.stage_build()
                if hours_left(self.a.deadline) > 0.3:
                    finished = self.stage_train()
        finally:
            if self.mon:
                self.mon.stop_flag = True
            self.results(finished)
        return finished


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", default="all", choices=["all", "label-worker", "train-worker"])
    ap.add_argument("--hf-repo")
    ap.add_argument("--work", default="/kaggle/working")
    ap.add_argument("--scratch", default="/tmp/big", help="big local files (not saved by Kaggle)")
    ap.add_argument("--deadline", type=float, help="unix time when everything must have stopped")
    ap.add_argument("--gpus", type=int, help="override the number of GPUs found by nvidia-smi")
    ap.add_argument("--month", default="2026-09")
    ap.add_argument("--train-positions", type=float, default=12e6)
    ap.add_argument("--otb-games", type=int, default=42000)
    ap.add_argument("--skip-otb", action="store_true")
    ap.add_argument("--lichess-file", help="tests: a local PGN instead of the Lichess download (selects here)")
    ap.add_argument("--select-here", action="store_true",
                    help="select games inside this run instead of requiring kaggle_big_select.ipynb first")
    ap.add_argument("--chunk", type=int, help="games per chunk file (default 2000)")
    ap.add_argument("--presets", help="comma list (default s6v2,m23v2)")
    ap.add_argument("--epochs", type=int, help="override the per-model default (s6v2 3, m23v2 2)")
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--ckpt-minutes", type=float, default=20.0)
    ap.add_argument("--log-every", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--fake-labels", action="store_true", help="CPU tests: no Allie")
    ap.add_argument("--allie-repo", default="yimingzhang/allie-2.0")
    # worker arguments
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--preset")
    ap.add_argument("--data")
    a = ap.parse_args(argv)
    if a.cmd == "label-worker":
        label_worker(a)
    elif a.cmd == "train-worker":
        train_worker(a)
    else:
        ok = Run(a).go()
        sys.exit(0 if ok else 3)


if __name__ == "__main__":
    main()
