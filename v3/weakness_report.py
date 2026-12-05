"""Where does this player lose the most win%? (Friction Chess v3, piece 4)

Walks the player's TRAINING-split games move by move, evaluates each position with Stockfish
(single search at --depth, through the v3 eval cache) and measures, for every move the player
made, the win% they gave up:   loss = wp(eval before) - wp(eval after, from their side).
Position evals come from one search per position, so loss is an ESTIMATE (noisy at low depth);
positions already decided (|eval| > --max-eval cp) are ignored because nothing is at stake.

Groups (by total win% lost, not just average, so frequent leaks rank above rare ones):
  opening / line (first 12 moves, by the game's Opening/ECO header), colour, game phase,
  material state, queens on/off, tactical vs quiet, evaluation state, and time left (needs
  %clk comments; chess.com games have them).

Bounded time: samples at most --max-games games (seeded, so reruns pick the same ones), at most
--max-plies plies per game, and stops cleanly after --time-budget minutes. RESUMABLE: every eval is
cached on disk, so rerunning the same command skips finished work and continues.

  caffeinate -i python weakness_report.py --pgn ../AV959_combined.pgn --player AV959 --threads 6 \\
      --engine /opt/homebrew/bin/stockfish

Writes results/<player>_weakness.json and prints a text summary. The clock calibration inside the
JSON feeds clock.py / friction_v3.py --opp-clock.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import chess

import _v2path  # noqa: F401
from sf_eval import win_prob
from clock import ERR_WP, bucket, calibrate, has_clocks, ply_clocks

PIECE_VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
MISTAKE_WP = 0.10


def non_pawn_material(board: chess.Board) -> int:
    return sum(PIECE_VALUE[p.piece_type] for p in board.piece_map().values() if p.piece_type in PIECE_VALUE and p.piece_type != chess.PAWN)


def classify(board: chess.Board, color: chess.Color, cp: int, ply: int) -> dict:
    """Tags for the position BEFORE the player's move (`color` is to move)."""
    npm = non_pawn_material(board)
    phase = "opening" if ply < 20 else "endgame" if npm <= 16 else "middlegame"
    mine = sum(PIECE_VALUE[p.piece_type] for p in board.piece_map().values() if p.piece_type in PIECE_VALUE and p.color == color)
    theirs = sum(PIECE_VALUE[p.piece_type] for p in board.piece_map().values() if p.piece_type in PIECE_VALUE and p.color != color)
    diff = mine - theirs
    material = "ahead (+2 or more)" if diff >= 2 else "behind (-2 or less)" if diff <= -2 else "level material"
    queens = "queens on" if board.queens else "queens off"
    forcing = sum(1 for m in board.legal_moves if board.is_capture(m) or board.gives_check(m))
    tactical = "tactical (4+ captures/checks)" if forcing >= 4 else "quiet"
    evalstate = "winning (>= +150cp)" if cp >= 150 else "worse (<= -150cp)" if cp <= -150 else "roughly equal"
    return {"phase": phase, "material": material, "queens": queens, "tactics": tactical, "eval_state": evalstate}


def opening_family(game) -> str:
    name = game.headers.get("Opening") or game.headers.get("ECO") or "unknown"
    return name.split(":")[0].strip() or "unknown"


def analyse_games(ev, games, colors, depth: int, max_plies: int, max_eval: int, deadline: float | None, log=print):
    """Returns (rows, games_done). One row per analysed player move."""
    rows, done = [], 0
    for gi, (g, color) in enumerate(zip(games, colors)):
        if deadline and time.time() > deadline:
            log(f"  time budget reached after {done}/{len(games)} games")
            break
        moves = list(g.mainline_moves())[:max_plies]
        boards = [g.board()]
        for m in moves:
            b = boards[-1].copy(); b.push(m); boards.append(b)
        values = [ev.value(b, depth) for b in boards]          # side-to-move POV, cached on disk
        clocks = ply_clocks(g)
        fam = opening_family(g)
        for ply, m in enumerate(moves):
            if boards[ply].turn != color:
                continue
            before = values[ply]
            if abs(before) > max_eval:
                continue
            after = -values[ply + 1]
            loss = max(0.0, win_prob(before) - win_prob(after))
            tags = classify(boards[ply], color, before, ply)
            rows.append({"game": gi, "ply": ply, "san": boards[ply].san(m), "loss": loss,
                         "opening": fam, "colour": "White" if color == chess.WHITE else "Black",
                         "bucket": bucket(clocks[ply] if ply < len(clocks) else None),
                         "in_opening": ply < 24, "fen": boards[ply].fen(), **tags})
        done += 1
        if done % 10 == 0:
            log(f"  {done}/{len(games)} games analysed, {len(rows)} moves")
    return rows, done


def group(rows, key, min_n: int, rows_filter=None) -> list[dict]:
    buckets = defaultdict(list)
    for r in rows:
        if rows_filter and not rows_filter(r):
            continue
        k = key(r)
        if k is not None:
            buckets[k].append(r["loss"])
    out = []
    for k, ls in buckets.items():
        if len(ls) < min_n:
            continue
        out.append({"group": k, "moves": len(ls), "avg_loss_pct": round(100 * sum(ls) / len(ls), 2),
                    "total_loss_pct": round(100 * sum(ls), 1),
                    "error_rate": round(sum(l >= ERR_WP for l in ls) / len(ls), 3),
                    "mistake_rate": round(sum(l >= MISTAKE_WP for l in ls) / len(ls), 3)})
    return sorted(out, key=lambda g: g["total_loss_pct"], reverse=True)


def build_report(rows: list[dict], min_n: int = 8, games_done: int = 0, games_total: int = 0) -> dict:
    n = len(rows)
    overall = {"moves": n, "avg_loss_pct": round(100 * sum(r["loss"] for r in rows) / n, 2) if n else None,
               "error_rate": round(sum(r["loss"] >= ERR_WP for r in rows) / n, 3) if n else None,
               "mistake_rate": round(sum(r["loss"] >= MISTAKE_WP for r in rows) / n, 3) if n else None,
               "games_analysed": games_done, "games_in_sample": games_total}
    sections = {
        "opening line (first 12 moves)": group(rows, lambda r: f"{r['colour']}: {r['opening']}", min_n, lambda r: r["in_opening"]),
        "game phase": group(rows, lambda r: r["phase"], min_n),
        "colour": group(rows, lambda r: r["colour"], min_n),
        "material": group(rows, lambda r: r["material"], min_n),
        "queens": group(rows, lambda r: r["queens"], min_n),
        "tactical vs quiet": group(rows, lambda r: r["tactics"], min_n),
        "evaluation state": group(rows, lambda r: r["eval_state"], min_n),
        "time left": group(rows, lambda r: r["bucket"], min_n),
    }
    worst = sorted(rows, key=lambda r: r["loss"], reverse=True)[:10]
    return {"overall": overall, "sections": sections,
            "clock_calibration": calibrate(rows),
            "worst_moves": [{"game": r["game"], "ply": r["ply"], "san": r["san"], "loss_pct": round(100 * r["loss"], 1),
                             "opening": r["opening"], "phase": r["phase"]} for r in worst]}


def format_report(player: str, rep: dict, top: int = 5) -> str:
    o = rep["overall"]
    L = [f"Weakness report for {player}  (model-estimated from single Stockfish evals, training games only)",
         f"{o['moves']} moves in {o['games_analysed']} games (sampled from {o['games_in_sample']}); "
         f"average loss {o['avg_loss_pct']} win%/move, error rate (>= {int(100*ERR_WP)}% lost) {100*(o['error_rate'] or 0):.1f}%, "
         f"mistake rate (>= {int(100*MISTAKE_WP)}%) {100*(o['mistake_rate'] or 0):.1f}%", ""]
    for title, rows in rep["sections"].items():
        if not rows:
            L.append(f"{title}: not enough data" + (" (no %clk comments in these games)" if title == "time left" else ""))
            L.append(""); continue
        L.append(f"{title}  (ranked by total win% lost)")
        L.append(f"  {'group':<44}{'moves':>6}{'avg loss':>9}{'total':>8}{'errors':>8}{'mistakes':>9}")
        for g in rows[:top]:
            L.append(f"  {g['group'][:43]:<44}{g['moves']:>6}{g['avg_loss_pct']:>8.2f}%{g['total_loss_pct']:>7.0f}%"
                     f"{100*g['error_rate']:>7.1f}%{100*g['mistake_rate']:>8.1f}%")
        L.append("")
    cal = rep["clock_calibration"]
    if cal["moves_with_clock"]:
        L.append(f"Clock calibration ({cal['moves_with_clock']}/{cal['moves_total']} moves have clocks; overall error rate "
                 f"{100*cal['overall_error_rate']:.1f}%):")
        for b, v in cal["buckets"].items():
            if v["n"]:
                L.append(f"  time left {b:<7} n={v['n']:<5} error rate {100*v['error_rate']:.1f}%  multiplier {v['multiplier']}"
                         + ("" if v["reliable"] else "  (too few moves: multiplier left at 1.0)"))
    else:
        L.append("Clock calibration: no %clk comments in the analysed games.")
    L.append("")
    L.append("Worst single moves: " + "; ".join(f"g{w['game']} ply {w['ply']} {w['san']} (-{w['loss_pct']}%)" for w in rep["worst_moves"][:5]))
    return "\n".join(L)


def main():
    from eval_cache import CachedEvaluator, add_cache_args, cache_dir_from_args
    from pgn_data import load_player_games
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--player", required=True)
    ap.add_argument("--pgn", required=True)
    ap.add_argument("--engine")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--hash", type=int, default=256)
    ap.add_argument("--depth", type=int, default=12)
    ap.add_argument("--max-games", type=int, default=200)
    ap.add_argument("--max-plies", type=int, default=80)
    ap.add_argument("--max-eval", type=int, default=500, help="ignore positions already decided beyond this many cp")
    ap.add_argument("--time-budget", type=float, default=45.0, help="minutes; 0 = no limit")
    ap.add_argument("--min-group", type=int, default=8)
    ap.add_argument("--test-fraction", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out-dir", default="results")
    add_cache_args(ap)
    args = ap.parse_args()
    train = load_player_games(args.pgn, args.player).split(args.test_fraction)[0]
    idx = list(range(len(train.games)))
    if len(idx) > args.max_games:
        idx = sorted(random.Random(args.seed).sample(idx, args.max_games))
    games, colors = [train.games[i] for i in idx], [train.colors[i] for i in idx]
    print(f"{len(train.games)} training games; analysing {len(games)} (depth {args.depth}); "
          f"{sum(has_clocks(g) for g in games)} have clocks")
    deadline = time.time() + 60 * args.time_budget if args.time_budget else None
    with CachedEvaluator(args.engine, args.threads, args.hash, cache_dir_from_args(args)) as ev:
        rows, done = analyse_games(ev, games, colors, args.depth, args.max_plies, args.max_eval, deadline)
        print("  " + ev._stats())
    rep = build_report(rows, args.min_group, done, len(games))
    print("\n" + format_report(args.player, rep))
    out = Path(args.out_dir); out.mkdir(exist_ok=True)
    f = out / f"{args.player}_weakness.json"
    f.write_text(json.dumps({"player": args.player, "depth": args.depth, **rep}, indent=1))
    print(f"\nsaved {f}" + ("" if done == len(games) else "  (partial: rerun the same command to continue)"))


if __name__ == "__main__":
    main()
