"""Score human-move predictors on the elite test set. One model per run (so memory is measured per
model); resumable: re-run the same command and finished games are skipped.

  python run_benchmark.py --model maia2 --testset bench_data/testset.jsonl
  python run_benchmark.py --model elite --elite-checkpoint ~/friction_elite/model/elite_base.pt
  python run_benchmark.py --model maia3-79m
  python run_benchmark.py --model allie-2.1 --max-games 500

Writes bench_results/<model>.jsonl (one row per scored position) and bench_results/<model>.meta.json
(device, time per position, peak memory). Then run report.py.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common      # noqa: E402
import predictors  # noqa: E402


def add_model_args(p):
    p.add_argument("--device", default="auto", help="auto|cpu|cuda|mps (Allie never uses mps)")
    p.add_argument("--maia-type", default="rapid", choices=["rapid", "blitz"])
    p.add_argument("--maia-dir", default="./maia2_models")
    p.add_argument("--elite-checkpoint")
    p.add_argument("--allie-no-clock", action="store_true", help="hide PGN clocks from Allie")
    p.add_argument("--allie-bf16", action="store_true", help="BF16 weights on CPU (default int8)")
    p.add_argument("--allie-threads", type=int)


def score_rows(game, plies, dists, facts):
    rows = []
    for ply, d in zip(plies, dists):
        f = facts[ply]
        p = d.get(f["move"], 0.0)
        best = max(d, key=d.get)
        rank = 1 + sum(1 for v in d.values() if v > p)
        ent = -sum(v * math.log(v) for v in d.values() if v > 0)
        rows.append({"id": game["id"], "ply": ply, "move": f["move"], "p": p, "top1": best == f["move"],
                     "rank": rank, "pred": best, "p_pred": d[best], "entropy": round(ent, 4)})
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=predictors.MODELS)
    p.add_argument("--name", help="results name (default: the model name, plus -noclock for Allie)")
    p.add_argument("--testset", type=Path, default=Path("bench_data/testset.jsonl"))
    p.add_argument("--out-dir", type=Path, default=Path("bench_results"))
    p.add_argument("--max-games", type=int)
    p.add_argument("--min-ply", type=int, default=10)
    p.add_argument("--per-game", type=int, default=20, help="positions per game (0 = all)")
    p.add_argument("--seed", type=int, default=0)
    add_model_args(p)
    a = p.parse_args(argv)
    name = a.name or a.model + ("-noclock" if a.allie_no_clock and a.model.startswith("allie") else "")

    games = common.load_testset(a.testset, a.max_games)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    out = a.out_dir / f"{name}.jsonl"
    done = {r["id"] for r in common.read_jsonl(out)}
    todo = [g for g in games if g["id"] not in done]
    print(f"{name}: {len(games)} games, {len(done)} already scored, {len(todo)} to go")

    t0 = time.perf_counter()
    model = predictors.make(a.model, a)
    load_s = time.perf_counter() - t0
    dev = getattr(model, "device", "?")
    print(f"loaded in {load_s:.0f}s on {dev}")

    meta_path = a.out_dir / f"{name}.meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"positions": 0, "seconds": 0.0}
    n_pos, secs = 0, 0.0
    with open(out, "a") as f:
        for i, g in enumerate(todo, 1):
            plies = common.chosen_plies(g, a.min_ply, a.per_game, a.seed)
            if not plies:
                continue
            facts = common.position_facts(g, plies)
            dists, dt = predictors.timed(lambda: model.game_dists(g, plies), dev)
            n_pos += len(plies); secs += dt
            for r in score_rows(g, plies, dists, facts):
                f.write(json.dumps(r) + "\n")
            f.flush()
            if i % 25 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} games, {1000 * secs / max(n_pos, 1):.1f} ms/position", flush=True)

    meta.update({"model": a.model, "name": name, "device": str(dev), "platform": platform.platform(),
                 "machine": platform.machine(), "load_seconds": round(load_s, 1),
                 "positions": meta["positions"] + n_pos, "seconds": round(meta["seconds"] + secs, 2),
                 "per_game": a.per_game, "min_ply": a.min_ply, "testset": str(a.testset),
                 **predictors.peak_memory_mb(str(dev))})
    meta["ms_per_position_in_game"] = round(1000 * meta["seconds"] / max(meta["positions"], 1), 2)
    meta_path.write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
