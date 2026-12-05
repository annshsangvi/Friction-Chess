"""Faster soundness benchmark (v3). Same question as v2/benchmark_v2.py soundness:
how much does the engine's chosen move lose against a much deeper Stockfish?

Speed-ups over v2:
  * the deep check searches for Stockfish's best move first; if the engine's move IS
    that move, loss is 0 and the second deep search is skipped (exact, not an estimate)
  * every deep search has a time limit (--check-secs); searches that stop before
    --check-depth are counted as `shallow_checks` so you can see how much to trust it
  * smaller defaults: n=40, check depth 22, 25 s cap per search
  * --trust-root (optional, off): if the engine's move is also the best move of its OWN
    root search, skip both deep checks (loss recorded as 0). Much faster, slightly optimistic.

Example:
  python benchmark_v3.py --pgn ../AV959_combined.pgn --player AV959 --threads 6 --device mps
(calibration mode is unchanged: use v2/benchmark_v2.py calibration)
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import chess
import chess.engine

import _v2path  # noqa: F401
from friction_v2 import add_common_args
from friction_v3 import FrictionEngineV3, add_v3_args, build_opponent_v3, v3_settings
from difficulty import DifficultyConfig
from pgn_data import load_player_games
from sf_eval import win_prob
from eval_cache import CachedEvaluator, add_cache_args, cache_dir_from_args


CheckEvaluator = CachedEvaluator   # cached, time-limited deep checks (see eval_cache.py)


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else float("nan")


MATE_THRESHOLD = 9_000   # |cp| at or above this is a mate score (MATE_CP - plies)


def summarise_losses(rows):
    """Win-% loss is the headline (bounded, so a missed mate in a won position counts ~0).
    Centipawn stats use only positions where neither side's score is a mate score;
    mate positions are counted separately."""
    def is_mate(cp):
        return abs(cp) >= MATE_THRESHOLD
    W = [r["loss_wp"] for r in rows]
    plain = [r for r in rows if not is_mate(r["best_cp"]) and not is_mate(r["chosen_cp"])]
    L = [r["loss_cp"] for r in plain]
    mate_rows = [r for r in rows if is_mate(r["best_cp"]) or is_mate(r["chosen_cp"])]
    return {
        "avg_loss_win_pct": round(100 * statistics.mean(W), 2),
        "median_loss_win_pct": round(100 * statistics.median(W), 2),
        "p95_loss_win_pct": round(100 * pct(W, 0.95), 2),
        "worst_loss_win_pct": round(100 * max(W), 2),
        "share_loss_over_3_win_pct": round(sum(w > 0.03 for w in W) / len(W), 3),
        "share_loss_over_10_win_pct": round(sum(w > 0.10 for w in W) / len(W), 3),
        "non_mate_positions": len(plain),
        "avg_loss_cp_non_mate": round(statistics.mean(L), 1) if L else None,
        "median_loss_cp_non_mate": statistics.median(L) if L else None,
        "p95_loss_cp_non_mate": pct(L, 0.95) if L else None,
        "worst_loss_cp_non_mate": max(L) if L else None,
        "share_loss_over_50cp_non_mate": round(sum(l > 50 for l in L) / len(L), 3) if L else None,
        "mate_positions": len(mate_rows),
        "mate_kept": sum(is_mate(r["best_cp"]) and r["best_cp"] > 0 and r["chosen_cp"] >= MATE_THRESHOLD for r in mate_rows),
        "mate_missed_still_winning": sum(r["best_cp"] >= MATE_THRESHOLD and not is_mate(r["chosen_cp"]) and r["chosen_cp"] > 0 for r in mate_rows),
        "mate_missed_not_winning": sum(r["best_cp"] >= MATE_THRESHOLD and r["chosen_cp"] <= 0 for r in mate_rows),
        "walked_into_mate": sum(r["chosen_cp"] <= -MATE_THRESHOLD and r["best_cp"] > -MATE_THRESHOLD for r in mate_rows),
        "already_getting_mated": sum(r["best_cp"] <= -MATE_THRESHOLD for r in mate_rows),
    }


def deep_check(ev, board, chosen: chess.Move, depth: int, secs: float) -> dict:
    """Loss of `chosen` against the deep best, in cp and win prob (side to move's POV)."""
    best_move, best_cp, d1 = ev.deep_best(board, depth, secs)
    if best_move == chosen:
        return {"loss_cp": 0, "loss_wp": 0.0, "deviates": False, "second_search": False,
                "best_cp": best_cp, "chosen_cp": best_cp,
                "sf_best_deep": board.san(best_move), "shallow": d1 < depth}
    after = board.copy(); after.push(chosen)
    v, d2 = ev.deep_value(after, depth, secs)
    chosen_cp = -v
    return {"loss_cp": max(0, best_cp - chosen_cp), "best_cp": best_cp, "chosen_cp": chosen_cp,
            "loss_wp": max(0.0, win_prob(best_cp) - win_prob(chosen_cp)),
            "deviates": True, "second_search": True,
            "sf_best_deep": board.san(best_move), "shallow": min(d1, d2) < depth}


def is_hopeless(best_cp: int, skip_below_cp: int) -> bool:
    """Engine's side is already lost (forced mate against, or eval <= -skip_below_cp)."""
    return best_cp <= -abs(skip_below_cp) or best_cp <= -MATE_THRESHOLD


def run_positions(positions, choose, check, n, skip_below_cp, progress=True):
    """Walk positions in order; skip hopeless ones; stop at n useful. Returns (rows, skipped)."""
    rows, skipped, t0 = [], 0, time.time()
    for p in positions:
        if len(rows) >= n:
            break
        board = chess.Board(p.fen)
        d = choose(board)
        if is_hopeless(max(c.cp for c in d.candidates), skip_below_cp):
            skipped += 1
            continue
        chosen_c = next(c for c in d.candidates if c.uci == d.move.uci())
        dd, extra = getattr(d, "difficulty", None) or {}, {}
        if chosen_c.uci in dd and d.candidates[0].uci in dd:
            extra = {"diff_chosen": dd[chosen_c.uci]["combined"], "diff_sf_move": dd[d.candidates[0].uci]["combined"]}
        rows.append({"fen": p.fen, "chosen": d.san, **check(board, d), **extra,
                     "gain_chosen": chosen_c.gain, "gain_sf_move": d.candidates[0].gain,
                     "blunder_chosen": chosen_c.blunder_prob, "blunder_sf_move": d.candidates[0].blunder_prob,
                     "seconds": d.seconds})
        i = len(rows)
        if progress and (i % 5 == 0 or i == n):
            el = time.time() - t0
            print(f"  {i}/{n} (skipped {skipped})  avg loss "
                  f"{100 * statistics.mean(r['loss_wp'] for r in rows):.2f} win%  "
                  f"elapsed {el/60:.1f} min, ~{el/i*(n-i)/60:.1f} min left", flush=True)
    return rows, skipped


def soundness(args, ev, opp):
    import random
    test = load_player_games(args.pgn, args.player).split(args.test_fraction)[1]
    pos = [p for p in test.positions(args.min_ply, args.max_ply) if not p.mover_is_player]
    random.Random(args.seed).shuffle(pos)
    s = v3_settings(args)
    eng = FrictionEngineV3(ev, opp, s, difficulty=DifficultyConfig() if s.difficulty_weight > 0 else None)

    def check(board, d):
        if args.trust_root and d.move.uci() == d.candidates[0].uci:
            return {"loss_cp": 0, "loss_wp": 0.0, "deviates": False, "second_search": False,
                    "best_cp": d.candidates[0].cp, "chosen_cp": d.candidates[0].cp,
                    "sf_best_deep": d.best_san, "shallow": False, "trusted": True}
        return deep_check(ev, board, d.move, args.check_depth, args.check_secs)

    rows, skipped = run_positions(pos, eng.choose, check, args.n, args.skip_below_cp)
    print(f"skipped {skipped} already-lost positions (best eval <= -{args.skip_below_cp}cp or mated); "
          f"{len(rows)} kept", flush=True)
    if len(rows) < args.n:
        print(f"  warning: only {len(rows)} useful positions available (wanted {args.n})")
    summary = {
        "positions": len(rows),
        "skipped_already_lost": skipped,
        **summarise_losses(rows),
        "deviates_from_sf_best": round(sum(r["deviates"] for r in rows) / len(rows), 3),
        "second_searches_skipped": sum(not r["second_search"] for r in rows),
        "shallow_checks": sum(bool(r["shallow"]) for r in rows),
        "avg_predicted_gain_pct_chosen": round(100 * statistics.mean(r["gain_chosen"] for r in rows), 2),
        "avg_predicted_gain_pct_sf_move": round(100 * statistics.mean(r["gain_sf_move"] for r in rows), 2),
        "avg_blunder_prob_chosen": round(statistics.mean(r["blunder_chosen"] for r in rows), 3),
        "avg_blunder_prob_sf_move": round(statistics.mean(r["blunder_sf_move"] for r in rows), 3),
        "avg_seconds_per_move": round(statistics.mean(r["seconds"] for r in rows), 2),
    }
    return summary, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", type=int, default=40)
    ap.add_argument("--check-depth", type=int, default=22)
    ap.add_argument("--check-secs", type=float, default=25.0, help="time cap per deep search")
    ap.add_argument("--skip-below-cp", type=int, default=600,
                    help="skip positions where the engine's side is already at or below -this (or mated)")
    ap.add_argument("--trust-root", action="store_true")
    ap.add_argument("--min-ply", type=int, default=10)
    ap.add_argument("--max-ply", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out-dir", default="results")
    add_common_args(ap)
    add_v3_args(ap)
    add_cache_args(ap)
    args = ap.parse_args()
    t0 = time.time()
    with CheckEvaluator(args.engine, args.threads, args.hash, cache_dir_from_args(args)) as ev:
        summary, rows = soundness(args, ev, build_opponent_v3(args, ev))
        print("  " + ev._stats())
    summary["wall_minutes"] = round((time.time() - t0) / 60, 1)
    summary["config"] = {k: v for k, v in vars(args).items() if k != "engine"}
    out = Path(args.out_dir); out.mkdir(exist_ok=True)
    f = out / f"{args.player}_soundness_v3_{time.strftime('%Y%m%d-%H%M%S')}.json"
    f.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    print(json.dumps(summary, indent=2)); print(f"saved {f}")


if __name__ == "__main__":
    main()
