"""Fair benchmark for Friction Chess v2.

Two questions, both on the opponent's held-out (most recent) games:

1. soundness  - Is the engine's move still good?
   Sample positions where the opponent's OPPONENT is to move (i.e. where you
   would be choosing a move against them). Run the engine at its normal
   settings, then re-check with a much deeper Stockfish search:
   avg / median / p95 / worst loss in cp and win-prob, how often it deviates
   from Stockfish's best, and the friction gain it bought.

2. calibration - Does the opponent model know where THIS player goes wrong?
   Sample positions where the opponent is to move. Compare the model's
   predicted expected loss with the loss the player actually incurred, and
   report top-1 accuracy / log-loss of their real move.

Example:
  python benchmark_v2.py soundness --pgn ../AV959_combined.pgn --player AV959 -n 200
  python benchmark_v2.py calibration --pgn ../AV959_combined.pgn --player AV959 -n 300
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from pathlib import Path

import chess

from friction_v2 import FrictionEngine, add_common_args, build_opponent, settings_from_args
from pgn_data import load_player_games
from sf_eval import Evaluator, win_prob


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


def sample(positions, n, seed):
    random.Random(seed).shuffle(positions)
    return positions[:n]


def soundness(args, ev, opp):
    test = load_player_games(args.pgn, args.player).split(args.test_fraction)[1]
    pos = [p for p in test.positions(args.min_ply, args.max_ply) if not p.mover_is_player]
    pos = sample(pos, args.n, args.seed)
    eng = FrictionEngine(ev, opp, settings_from_args(args))
    rows = []
    for i, p in enumerate(pos, 1):
        board = chess.Board(p.fen)
        d = eng.choose(board)
        deep = ev.analyse(board, 1, args.check_depth)[0]
        after = board.copy(); after.push(d.move)
        chosen_cp = -ev.value(after, args.check_depth)
        best_c = d.candidates[0]
        chosen_c = next(c for c in d.candidates if c.uci == d.move.uci())
        rows.append({
            "fen": p.fen, "chosen": d.san, "sf_best_deep": board.san(deep.move),
            "best_cp": deep.cp, "chosen_cp": chosen_cp,
            "loss_cp": max(0, deep.cp - chosen_cp),
            "loss_wp": max(0.0, win_prob(deep.cp) - win_prob(chosen_cp)),
            "deviates": d.move != deep.move,
            "gain_chosen": chosen_c.gain, "gain_sf_move": best_c.gain,
            "blunder_chosen": chosen_c.blunder_prob, "blunder_sf_move": best_c.blunder_prob,
            "seconds": d.seconds})
        if i % 10 == 0 or i == len(pos):
            print(f"  {i}/{len(pos)}  avg loss {100 * statistics.mean(r['loss_wp'] for r in rows):.2f} win%")
    summary = {
        "positions": len(rows),
        **summarise_losses(rows),
        "deviates_from_sf_best": round(sum(r["deviates"] for r in rows) / len(rows), 3),
        "avg_predicted_gain_pct_chosen": round(100 * statistics.mean(r["gain_chosen"] for r in rows), 2),
        "avg_predicted_gain_pct_sf_move": round(100 * statistics.mean(r["gain_sf_move"] for r in rows), 2),
        "avg_blunder_prob_chosen": round(statistics.mean(r["blunder_chosen"] for r in rows), 3),
        "avg_blunder_prob_sf_move": round(statistics.mean(r["blunder_sf_move"] for r in rows), 3),
        "avg_seconds_per_move": round(statistics.mean(r["seconds"] for r in rows), 2),
        "max_seconds_per_move": round(max(r["seconds"] for r in rows), 2),
    }
    return summary, rows


def calibration(args, ev, opp):
    test = load_player_games(args.pgn, args.player).split(args.test_fraction)[1]
    pos = [p for p in test.positions(args.min_ply, args.max_ply) if p.mover_is_player]
    pos = sample(pos, args.n, args.seed)
    depth = args.reply_depth
    rows = []
    for i, p in enumerate(pos, 1):
        board = chess.Board(p.fen)
        dist = opp.predict(board)
        best_wp = win_prob(ev.value(board, depth))            # player's POV
        def loss_of(m):
            b = board.copy(); b.push(m)
            return max(0.0, best_wp - win_prob(-ev.value(b, depth)))
        actual = chess.Move.from_uci(p.move)
        top = sorted(dist.items(), key=lambda kv: kv[1], reverse=True)
        mass, predicted = 0.0, 0.0
        for m, pr in top[:args.max_replies]:
            predicted += pr * loss_of(m); mass += pr
            if mass >= args.reply_mass:
                break
        predicted = predicted / mass if mass > 0 else 0.0   # renormalise over examined replies
        rows.append({"predicted_loss": predicted, "actual_loss": loss_of(actual),
                     "p_actual": dist.get(actual, 0.0), "top1": bool(top) and top[0][0] == actual})
        if i % 25 == 0 or i == len(pos):
            print(f"  {i}/{len(pos)}")
    P = [r["predicted_loss"] for r in rows]; A = [r["actual_loss"] for r in rows]
    corr = statistics.correlation(P, A) if len(rows) > 2 and statistics.pstdev(P) > 0 else float("nan")
    # Bucket by predicted loss to check the model ranks danger correctly.
    buckets = []
    order = sorted(range(len(rows)), key=lambda i: P[i])
    for q in range(4):
        idx = order[q * len(order) // 4:(q + 1) * len(order) // 4]
        if idx:
            buckets.append({"quartile": q + 1,
                            "mean_predicted_wp_pct": round(100 * statistics.mean(P[i] for i in idx), 2),
                            "mean_actual_wp_pct": round(100 * statistics.mean(A[i] for i in idx), 2),
                            "actual_blunder_rate": round(sum(A[i] >= args.blunder_wp for i in idx) / len(idx), 3)})
    summary = {
        "positions": len(rows),
        "top1_accuracy": round(sum(r["top1"] for r in rows) / len(rows), 3),
        "log_loss": round(statistics.mean(-math.log(max(r["p_actual"], 1e-6)) for r in rows), 3),
        "mean_predicted_loss_wp_pct": round(100 * statistics.mean(P), 2),
        "mean_actual_loss_wp_pct": round(100 * statistics.mean(A), 2),
        "corr_predicted_vs_actual": round(corr, 3),
        "by_predicted_quartile": buckets,
    }
    return summary, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["soundness", "calibration"])
    ap.add_argument("-n", type=int, default=200)
    ap.add_argument("--check-depth", type=int, default=24, help="deep re-check depth (soundness)")
    ap.add_argument("--min-ply", type=int, default=10)
    ap.add_argument("--max-ply", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out-dir", default="results")
    add_common_args(ap)
    args = ap.parse_args()
    t0 = time.time()
    with Evaluator(args.engine, args.threads, args.hash) as ev:
        opp = build_opponent(args, ev)
        summary, rows = (soundness if args.mode == "soundness" else calibration)(args, ev, opp)
    summary["wall_seconds"] = round(time.time() - t0, 1)
    summary["config"] = {k: v for k, v in vars(args).items() if k not in ("engine",)}
    out = Path(args.out_dir); out.mkdir(exist_ok=True)
    tag = f"{args.player}_{args.mode}_{args.model}{'_ft' if args.checkpoint else ''}_{time.strftime('%Y%m%d-%H%M%S')}"
    (out / f"{tag}.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    print(json.dumps(summary, indent=2))
    print(f"saved {out / (tag + '.json')}")


if __name__ == "__main__":
    main()
