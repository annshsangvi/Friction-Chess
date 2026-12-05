"""Friction setting sweep (v3): evaluate the engine at several settings on ONE fixed set of positions.

Settings: friction weight x plies (x optional safety cap). Stockfish work is shared through the
eval cache (eval_cache.py), so only the first setting pays for the deep checks; the rest mostly
cost Maia + a few new reply searches. Each finished setting is saved to a results file, so an
interrupted run (Mac slept, Ctrl-C) continues where it stopped when you re-run the same command.

HONEST LABELS: "gain" is MODEL-PREDICTED (how much win% the Maia opponent model expects the
opponent to give away). It is not measured against real opponent behaviour. Loss columns ARE
measured (deep Stockfish re-check of the move played).

Start long runs with:  caffeinate -i python sweep_v3.py ...
Quick first pass:
  caffeinate -i python sweep_v3.py --quick --pgn ../AV959_combined.pgn --player AV959 \\
      --checkpoint ../v2/AV959_maia2_head.pt --device mps --threads 6 --engine /opt/homebrew/bin/stockfish
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import replace
from pathlib import Path

import chess

import _v2path  # noqa: F401
from benchmark_v3 import deep_check, run_positions, summarise_losses
from friction_v2 import Settings, add_common_args
from friction_v3 import FrictionEngineV3, V3Settings, add_v3_args, build_opponent_v3, v3_settings
from difficulty import DifficultyConfig

HEADER = ("NOTE: 'gain' = win% the opponent MODEL predicts they give away (model-predicted, not measured\n"
          "against real opponent behaviour). 'loss' = win% our move gives up vs deep Stockfish (measured).")


def cap_wp_for(cap_cp: int) -> float:
    """Win-prob cap that goes with a cp cap, same ratio as the default 50cp / 3%."""
    return round(cap_cp * 0.03 / 50, 4)


def build_grid(weights, plies, caps, multipvs=None, base: Settings | None = None,
               difficulty_weights=None) -> list[tuple[str, Settings]]:
    base = base or V3Settings()
    out = []
    for mv in (multipvs or [base.root_multipv]):
        for cap in caps:
            for p in plies:
                for w in weights:
                    for dw in (difficulty_weights or [0.0]):
                        label = f"w={w:g} p={p} cap={cap} mv={mv}" + (f" dw={dw:g}" if dw else "")
                        out.append((label, replace(base, friction_weight=float(w), plies=int(p), root_multipv=int(mv),
                                                   cap_cp=int(cap), cap_wp=cap_wp_for(int(cap)),
                                                   difficulty_weight=float(dw))))
    return out


def summarise_setting(rows, skipped=0) -> dict:
    m = statistics.mean
    s = summarise_losses(rows)
    diff = {}
    if all("diff_chosen" in r for r in rows):
        diff = {"diff_chosen": round(100 * m(r["diff_chosen"] for r in rows), 1),
                "diff_sf": round(100 * m(r["diff_sf_move"] for r in rows), 1),
                "diff_edge": round(100 * m(r["diff_chosen"] - r["diff_sf_move"] for r in rows), 1)}
    return {
        **diff, "positions": len(rows), "skipped_already_lost": skipped,
        "avg_loss": s["avg_loss_win_pct"], "worst_loss": s["worst_loss_win_pct"],
        "share_over_3": s["share_loss_over_3_win_pct"],
        "deviates": round(sum(r["deviates"] for r in rows) / len(rows), 3),
        "gain_chosen": round(100 * m(r["gain_chosen"] for r in rows), 2),
        "gain_sf": round(100 * m(r["gain_sf_move"] for r in rows), 2),
        "edge": round(100 * m(r["gain_chosen"] - r["gain_sf_move"] for r in rows), 2),
        "blunder_chosen": round(100 * m(r["blunder_chosen"] for r in rows), 1),
        "blunder_sf": round(100 * m(r["blunder_sf_move"] for r in rows), 1),
        "secs_per_move": round(m(r["seconds"] for r in rows), 2),
        "shallow_checks": sum(bool(r["shallow"]) for r in rows),
    }


def recommend(results: dict[str, dict], settings: dict[str, Settings]) -> str | None:
    """Largest EDGE (predicted gain of our move minus predicted gain of Stockfish's move, same
    positions) among settings whose worst loss stays under their own cap."""
    ok = [k for k, r in results.items() if r["worst_loss"] <= 100 * settings[k].cap_wp]
    if not ok:
        return None
    return max(ok, key=lambda k: (results[k]["edge"], -results[k]["avg_loss"]))


def format_table(results: dict[str, dict], settings: dict[str, Settings]) -> str:
    cols = (f"{'setting':<30}{'avg loss':>9}{'worst':>7}{'>3%':>6}{'deviate':>8}"
            f"{'gain ch':>8}{'gain SF':>8}{'edge':>6}{'blund ch':>9}{'blund SF':>9}{'s/move':>8}{'min':>6}")
    show_diff = any("diff_edge" in r for r in results.values())
    if show_diff:
        cols += f"{'diff ch':>8}{'diff SF':>8}{'d.edge':>7}"
    lines = [HEADER, "(loss/gain/blunder in win%; '>3%' = share of moves losing over 3 win%; edge = gain ch - gain SF)",
             "(s/move and min depend on cache warmth: rows run after others reuse their Stockfish work, so they look cheap.",
             " Only the first row of each new multipv is a cold-cost figure.)", "", cols, "-" * len(cols)]
    for k, r in results.items():
        lines.append(f"{k:<30}{r['avg_loss']:>9.2f}{r['worst_loss']:>7.2f}{100*r['share_over_3']:>5.0f}%"
                     f"{100*r['deviates']:>7.0f}%{r['gain_chosen']:>8.2f}{r['gain_sf']:>8.2f}{r['edge']:>6.2f}"
                     f"{r['blunder_chosen']:>8.1f}%{r['blunder_sf']:>8.1f}%{r['secs_per_move']:>8.1f}{r.get('minutes', 0):>6.1f}"
                     + (f"{r.get('diff_chosen', float('nan')):>8.1f}{r.get('diff_sf', float('nan')):>8.1f}{r.get('diff_edge', float('nan')):>7.1f}" if show_diff else ""))
    best = recommend(results, settings)
    if show_diff:
        lines.append("(diff = difficulty of the opponent's position after our move, 0-100, see difficulty.py; "
                     "d.edge = chosen minus Stockfish's move. Heuristic score, not a measured quantity.)")
    lines.append("")
    lines.append(f"Recommended: {best}  (largest predicted edge over Stockfish's move with worst loss within its cap)" if best
                 else "Recommended: none (no setting kept its worst loss within the cap)")
    return "\n".join(lines)


def load_state(path: Path, signature: dict) -> dict:
    if path.is_file():
        data = json.loads(path.read_text())
        if data.get("signature") == signature:
            return data
        print(f"  {path.name} was made with different options; starting a fresh results file")
    return {"signature": signature, "done": {}}


def save_state(path: Path, state: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1))
    tmp.replace(path)


def select_positions(positions, analyse, root_depth, root_multipv, n, skip_below_cp):
    """Pick the position set ONCE (first n shuffled positions that are not already lost, judged by
    one reference root search) so every setting is scored on exactly the same positions."""
    from benchmark_v3 import is_hopeless
    out = []
    for p in positions:
        if len(out) >= n:
            break
        lines = analyse(chess.Board(p.fen), root_multipv, root_depth)
        if lines and not is_hopeless(max(l.cp for l in lines), skip_below_cp):
            out.append(p)
    return out


def sweep(grid, positions, make_engine, check, n, skip_below_cp, state, state_path, log=print):
    """Run every setting not yet in state['done']; save after each. Returns state."""
    for label, s in grid:
        if label in state["done"]:
            log(f"[{label}] already done, skipping"); continue
        log(f"[{label}] running...")
        t0 = time.time()
        eng = make_engine(s)
        rows, skipped = run_positions(positions, eng.choose, check, n, 10**9, progress=False)
        state["done"][label] = {"summary": summarise_setting(rows, skipped), "rows": rows,
                                "settings": vars(s), "minutes": round((time.time() - t0) / 60, 1)}
        state["done"][label]["summary"]["minutes"] = state["done"][label]["minutes"]
        save_state(state_path, state)
        log(f"[{label}] done in {state['done'][label]['minutes']} min")
    return state


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="~20 positions, weights 0/1/2, plies 1, cap 50")
    ap.add_argument("-n", type=int, default=None, help="positions (default 40, quick 20)")
    ap.add_argument("--weights", default=None, help="comma list (default 0,0.5,1,2,4; quick 0,1,2)")
    ap.add_argument("--plies-list", default=None,
                    help="comma list (default 1,2; quick 1)")
    ap.add_argument("--multipv", default=None, help="comma list of root candidate counts, e.g. 8,12 (default: --root-multipv)")
    ap.add_argument("--difficulty-weights", default=None,
                    help="comma list of difficulty score weights to sweep, e.g. 0,0.02,0.05 (default 0). Also reports difficulty")
    ap.add_argument("--with-difficulty", action="store_true",
                    help="measure and report difficulty (chosen vs Stockfish move) even at weight 0; costs extra Stockfish calls")
    ap.add_argument("--caps", default=None, help="comma list of cp caps, e.g. 30,50,80 (default 50; 30 with --elite)")
    ap.add_argument("--check-depth", type=int, default=22)
    ap.add_argument("--check-secs", type=float, default=25.0)
    ap.add_argument("--skip-below-cp", type=int, default=600)
    ap.add_argument("--min-ply", type=int, default=10)
    ap.add_argument("--max-ply", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--fresh", action="store_true", help="ignore a saved results file")
    from eval_cache import CachedEvaluator, add_cache_args, cache_dir_from_args
    add_common_args(ap)
    add_v3_args(ap)
    add_cache_args(ap)
    args = ap.parse_args()
    n = args.n or (20 if args.quick else 40)
    weights = [float(x) for x in (args.weights or ("0,1,2" if args.quick else "0,0.5,1,2,4")).split(",")]
    plies = [int(x) for x in (args.plies_list or ("1" if args.quick else "1,2")).split(",")]
    caps = [int(x) for x in (args.caps or ("30" if args.elite else "50")).split(",")]
    multipvs = [int(x) for x in args.multipv.split(",")] if args.multipv else None
    dws = [float(x) for x in args.difficulty_weights.split(",")] if args.difficulty_weights else None
    with_diff = args.with_difficulty or bool(dws and any(dws))
    grid = build_grid(weights, plies, caps, multipvs, v3_settings(args), dws)
    settings = dict(grid)

    from pgn_data import load_player_games
    import random
    test = load_player_games(args.pgn, args.player).split(args.test_fraction)[1]
    pos = [p for p in test.positions(args.min_ply, args.max_ply) if not p.mover_is_player]
    random.Random(args.seed).shuffle(pos)

    out = Path(args.out_dir); out.mkdir(exist_ok=True)
    path = out / f"{args.player}_sweep_v3.json"
    sig = {"n": n, "seed": args.seed, "check_depth": args.check_depth, "skip_below_cp": args.skip_below_cp,
           "min_ply": args.min_ply, "max_ply": args.max_ply, "fixed_set": 2, "model": args.model,
           "checkpoint": args.checkpoint, "maia_type": args.maia_type, "book_k": args.book_k,
           "root_depth": args.root_depth, "reply_depth": args.reply_depth}
    # new options only enter the resume key when used, so older results files stay valid
    sig.update({k: v for k, v in {"with_difficulty": with_diff, "elite": args.elite, "elite_plies": args.elite_plies,
                                  "opp_clock": args.opp_clock, "elite_base": args.elite_base}.items() if v})
    state = {"signature": sig, "done": {}} if args.fresh else load_state(path, sig)

    print(HEADER); print(f"{len(grid)} settings x {n} positions. Results file: {path} (re-run the same command to resume)")
    with CachedEvaluator(args.engine, args.threads, args.hash, cache_dir_from_args(args)) as ev:
        opp = build_opponent_v3(args, ev)
        check = lambda board, d: deep_check(ev, board, d.move, args.check_depth, args.check_secs)
        ref = grid[0][1]
        pos = select_positions(pos, ev.analyse, ref.root_depth, ref.root_multipv, n, args.skip_below_cp)
        print(f"fixed set of {len(pos)} positions (same for every setting)")
        sweep(grid, pos, lambda s: FrictionEngineV3(ev, opp, s, difficulty=DifficultyConfig() if with_diff else None), check, n, args.skip_below_cp, state, path)
        print("  " + ev._stats())
    results = {k: state["done"][k]["summary"] for k, _ in grid if k in state["done"]}
    print("\n" + format_table(results, settings))


if __name__ == "__main__":
    main()
