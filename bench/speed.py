"""Speed and memory of one model, the way the friction engine uses it.

  python speed.py --model maia2            (run once per model; each run is a fresh process)

Three measurements on --n positions from the test set (after ply 10):
  next_move   one position at a time, each the next move of the same game (Allie's best case:
              it reuses its cache, so this costs one new token).
  siblings    one position at a time, every legal reply from a position, like a search tree
              expanding a node. Allie cannot reuse much here.
  batch       all siblings of a node in one call (Maia models batch them; Allie does them in turn).
Prints median and 90th-percentile ms per position, and peak memory. Appends to bench_results/speed.jsonl.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import chess

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common      # noqa: E402
import predictors  # noqa: E402
from run_benchmark import add_model_args  # noqa: E402


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=predictors.MODELS)
    p.add_argument("--testset", type=Path, default=Path("bench_data/testset.jsonl"))
    p.add_argument("--n", type=int, default=40, help="positions (nodes) per measurement")
    p.add_argument("--out", type=Path, default=Path("bench_results/speed.jsonl"))
    add_model_args(p)
    a = p.parse_args(argv)
    t0 = time.perf_counter()
    m = predictors.make(a.model, a)
    load = time.perf_counter() - t0
    dev = str(getattr(m, "device", "cpu"))
    games = common.load_testset(a.testset)

    nodes = []
    for g in games:
        b = chess.Board()
        for ply, u in enumerate(g["m"].split()):
            if ply >= 10 and ply % 7 == 3:
                me, opp = (g["w"], g["b"]) if b.turn == chess.WHITE else (g["b"], g["w"])
                nodes.append((b.copy(), me, opp))
            b.push_uci(u)
        if len(nodes) >= a.n:
            break
    nodes = nodes[: a.n]

    # warm-up (first MPS/CUDA calls compile kernels)
    m.boards_dists(nodes[:2])

    # next_move: walk one game position by position
    g = games[0]
    plies = list(range(10, min(10 + a.n, len(g["m"].split()))))
    nm = []
    for ply in plies:
        _, dt = predictors.timed(lambda: m.game_dists(g, [ply]), dev); nm.append(1000 * dt)

    sib, bat = [], []
    for b, me, opp in nodes[: max(4, a.n // 8)]:
        kids = []
        for mv in list(b.legal_moves):
            c = b.copy(); c.push(mv)
            if any(c.legal_moves):
                kids.append((c, opp, me))
        for k in kids:
            _, dt = predictors.timed(lambda: m.boards_dists([k]), dev); sib.append(1000 * dt)
        _, dt = predictors.timed(lambda: m.boards_dists(kids), dev); bat.append(1000 * dt / max(len(kids), 1))

    res = {"model": a.model, "device": dev, "load_s": round(load, 1),
           "next_move_ms": {"median": round(statistics.median(nm), 2), "p90": round(pct(nm, .9), 2)},
           "siblings_ms": {"median": round(statistics.median(sib), 2), "p90": round(pct(sib, .9), 2)},
           "batched_ms_per_pos": round(statistics.median(bat), 2),
           **predictors.peak_memory_mb(dev)}
    print(json.dumps(res, indent=1))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
