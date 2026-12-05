"""Does the v3 difficulty score predict a player's REAL per-move win% losses?

Reuses weakness_report's per-move losses (training games, cached Stockfish evals), then scores the
position the player faced before each move with difficulty.py's structural score (narrow, sharp,
only-move streak; the Maia error-odds half is left out because it needs the model). Reports
Pearson and Spearman correlation with the real loss, average real loss per difficulty quartile,
and a plain verdict. Cached evals from weakness_report are reused; only the difficulty multipv
searches are new (also cached, so reruns are fast and resumable).

  caffeinate -i python validate_difficulty.py --pgn ../AV959_combined.pgn --player AV959 \\
      --threads 6 --engine /opt/homebrew/bin/stockfish

Writes results/<player>_difficulty_check.json. No player data is stored in the repo.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import chess

import _v2path  # noqa: F401


def pearson(x, y):
    n = len(x)
    if n < 3:
        return 0.0
    mx, my = sum(x) / n, sum(y) / n
    sxx = sum((a - mx) ** 2 for a in x); syy = sum((b - my) ** 2 for b in y)
    if sxx == 0 or syy == 0:
        return 0.0
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / math.sqrt(sxx * syy)


def _ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v); i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(x, y):
    return pearson(_ranks(x), _ranks(y))


def quartiles(scores, losses):
    """Average real loss (win%) in each difficulty quartile, easiest first (ties broken by order)."""
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    n, out = len(order), []
    for q in range(4):
        idx = order[q * n // 4:(q + 1) * n // 4]
        ls = [losses[i] for i in idx]
        out.append({"quartile": q + 1, "n": len(ls),
                    "avg_difficulty": round(sum(scores[i] for i in idx) / max(1, len(idx)), 3),
                    "avg_loss_pct": round(100 * sum(ls) / max(1, len(ls)), 2)})
    return out


def verdict(sp: float, q: list[dict], n: int) -> str:
    lo, hi = q[0]["avg_loss_pct"], q[3]["avg_loss_pct"]
    if n < 100:
        return f"INCONCLUSIVE: only {n} moves; rerun with more games."
    ratio = hi / lo if lo > 0 else float("inf")
    if sp >= 0.10 and ratio >= 1.5 and hi > lo:
        return f"KEEP the heuristic: hardest quartile loses {ratio:.1f}x the easiest (Spearman {sp:.2f})."
    if sp < 0.05 or hi <= lo:
        return f"DROP the heuristic: it does not predict real losses (Spearman {sp:.2f}, hardest {hi}% vs easiest {lo}%)."
    return f"WEAK: some signal (Spearman {sp:.2f}, hardest {hi}% vs easiest {lo}%). Keep at a small weight or drop; not worth tuning."


def build_check(scores, losses):
    sp, pe = spearman(scores, losses), pearson(scores, losses)
    q = quartiles(scores, losses)
    return {"moves": len(scores), "pearson": round(pe, 3), "spearman": round(sp, 3),
            "quartiles": q, "verdict": verdict(sp, q, len(scores))}


def main():
    from difficulty import DifficultyConfig, position_difficulty
    from eval_cache import CachedEvaluator, add_cache_args, cache_dir_from_args
    from pgn_data import load_player_games
    from weakness_report import analyse_games
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--player", required=True)
    ap.add_argument("--pgn", required=True)
    ap.add_argument("--engine")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--hash", type=int, default=256)
    ap.add_argument("--depth", type=int, default=12, help="use the same depth as weakness_report to reuse its cache")
    ap.add_argument("--max-games", type=int, default=200)
    ap.add_argument("--max-plies", type=int, default=80)
    ap.add_argument("--max-eval", type=int, default=500)
    ap.add_argument("--max-moves", type=int, default=600, help="score at most this many moves (seeded sample)")
    ap.add_argument("--time-budget", type=float, default=45.0, help="minutes; 0 = no limit")
    ap.add_argument("--test-fraction", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out-dir", default="results")
    add_cache_args(ap)
    a = ap.parse_args()
    train = load_player_games(a.pgn, a.player).split(a.test_fraction)[0]
    idx = list(range(len(train.games)))
    if len(idx) > a.max_games:
        idx = sorted(random.Random(a.seed).sample(idx, a.max_games))
    games, colors = [train.games[i] for i in idx], [train.colors[i] for i in idx]
    deadline = time.time() + 60 * a.time_budget if a.time_budget else None
    with CachedEvaluator(a.engine, a.threads, a.hash, cache_dir_from_args(a)) as ev:
        rows, done = analyse_games(ev, games, colors, a.depth, a.max_plies, a.max_eval, deadline)
        if len(rows) > a.max_moves:
            rows = random.Random(a.seed).sample(rows, a.max_moves)
        print(f"{len(rows)} moves from {done} games; scoring difficulty ...")
        scores, kept = [], []
        for i, r in enumerate(rows):
            if deadline and time.time() > deadline:
                print("  time budget reached; rerun to continue"); break
            scores.append(position_difficulty(ev, chess.Board(r["fen"]), 0.0, DifficultyConfig(), a.depth).structural)
            kept.append(r["loss"])
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(rows)}")
    res = build_check(scores, kept)
    print(f"\nDifficulty check for {a.player}: {res['moves']} moves")
    print(f"  Pearson {res['pearson']}  Spearman {res['spearman']}")
    for q in res["quartiles"]:
        print(f"  quartile {q['quartile']} (n={q['n']}, difficulty {q['avg_difficulty']}): average real loss {q['avg_loss_pct']} win%/move")
    print("\n" + res["verdict"])
    out = Path(a.out_dir); out.mkdir(exist_ok=True)
    (out / f"{a.player}_difficulty_check.json").write_text(json.dumps({"player": a.player, **res}, indent=1))


if __name__ == "__main__":
    main()
