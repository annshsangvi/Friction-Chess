"""How long does the app's "Find friction move" take on this computer, before and after the speed-ups?

Walks through a few of the player's games the way the app does (you step to the next position where it is your
move and ask for the friction move) and times three set-ups on the same positions:

  old        the app as it was: Normal search (depth 18), 4 Stockfish threads, 256 MB hash, nothing in advance
  new-cold   the new default search (--depth, Quick = depth 14) and settings, still nothing in advance: worst case
  new-ahead  the new app: the next position is analysed in the background while you "think" for --think seconds

It prints the wait per click and whether the friction move is the same as in the old set-up. Stockfish with more
than one thread is not exactly repeatable, so a few different picks between set-ups are normal: the --repeat
option runs the old set-up twice to show how often it disagrees with ITSELF.

    python v2/speed_check.py --pgn AV959_combined.pgn --player AV959
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "v2")]

import v2_web  # noqa: E402


def positions(an, pgn, player, games, per_game, start_ply):
    gl = an.game_list(pgn, player)
    out = []
    for g in [g for g in gl["games"] if g["plies"] > start_ply + 2 * per_game + 4][:games]:
        got = []
        for ply in range(start_ply, g["plies"]):
            pos = an.position(pgn, player, g["idx"], ply)
            if pos.board.turn != pos.player_color:
                got.append(pos)
            if len(got) >= per_game:
                break
        out.append(got)
    return out


def kwargs(pos, pgn, player, depth):
    return dict(pgn=pgn, player=player, opp_elo=pos.opp_elo, my_elo=pos.my_elo, tc=pos.tc, depth=depth,
                opp_clock=pos.opp_clock, my_clock=pos.my_clock)


def run(name, folder, games, a, threads, hash_mb, think):
    an = v2_web.V2Analyzer(folder, stockfish=a.engine, threads=threads, hash_mb=hash_mb, background=think > 0)
    picks, waits = [], []
    print(f"\n== {name}: {an.threads} threads, {an.hash_mb} MB hash, "
          + (f"background on, {think:.0f}s thinking per move" if think > 0 else "nothing in advance"), flush=True)
    try:
        for game in games:
            for i, pos in enumerate(game):
                kw = kwargs(pos, a.pgn, a.player, a.depth)
                if think > 0:
                    items = [(pos.board, kw, 0)]
                    if i + 1 < len(game):
                        items.append((game[i + 1].board, kwargs(game[i + 1], a.pgn, a.player, a.depth), 0))
                    an.prefetch(items)
                    time.sleep(think)
                t = time.time()
                r = an.analyse(pos.board, **kw)
                waits.append(time.time() - t)
                picks.append(r["move"])
                print(f"  ply {len(pos.board.move_stack):>3}  {r['san']:<7} wait {waits[-1]:5.1f}s"
                      + ("  (ready in advance)" if r.get("from_cache") else ""), flush=True)
    finally:
        an.close()
    print(f"  {name}: mean wait {statistics.mean(waits):.1f}s, median {statistics.median(waits):.1f}s, "
          f"worst {max(waits):.1f}s", flush=True)
    return picks, waits


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pgn", required=True, help="the player's PGN, in the app folder")
    ap.add_argument("--player", required=True)
    ap.add_argument("--games", type=int, default=2)
    ap.add_argument("--per-game", type=int, default=4, help="positions per game (your moves in a row)")
    ap.add_argument("--start-ply", type=int, default=16)
    ap.add_argument("--depth", default=v2_web.DEFAULT_DEPTH, choices=sorted(v2_web.DEPTHS))
    ap.add_argument("--think", type=float, default=15.0, help="seconds you 'think' per move in the new-ahead run")
    ap.add_argument("--threads", type=int, help="new set-up's Stockfish threads (default: the app's default)")
    ap.add_argument("--engine", help="Stockfish path")
    ap.add_argument("--repeat", action="store_true", help="run the old set-up twice (how repeatable it is)")
    ap.add_argument("--skip-old", action="store_true")
    a = ap.parse_args(argv)

    folder = (ROOT / a.pgn).parent if not Path(a.pgn).is_absolute() else Path(a.pgn).parent
    a.pgn = Path(a.pgn).name
    probe = v2_web.V2Analyzer(folder, background=False)
    games = positions(probe, a.pgn, a.player, a.games, a.per_game, a.start_ply)
    n = sum(len(g) for g in games)
    print(f"{n} positions from {len(games)} of {a.player}'s games, search '{a.depth}' "
          f"(root depth {v2_web.DEPTHS[a.depth]}); app default: {v2_web.default_threads()} threads, "
          f"{v2_web.default_hash_mb()} MB hash")

    res = {}
    if not a.skip_old:
        old = argparse.Namespace(**{**vars(a), "depth": "normal"})
        res["old"] = run("old", folder, games, old, 4, 256, 0)
        if a.repeat:
            res["old again"] = run("old again", folder, games, old, 4, 256, 0)
    res["new-cold"] = run("new-cold", folder, games, a, a.threads, None, 0)
    res["new-ahead"] = run("new-ahead", folder, games, a, a.threads, None, a.think)

    print("\n=== Summary (paste this to Claude)")
    ref = res.get("old")
    for name, (picks, waits) in res.items():
        same = "" if ref is None or name == "old" else \
            f", same move as old {sum(x == y for x, y in zip(picks, ref[0]))}/{len(picks)}"
        print(f"{name:<10} mean wait {statistics.mean(waits):5.1f}s  median {statistics.median(waits):5.1f}s  "
              f"worst {max(waits):5.1f}s{same}")


if __name__ == "__main__":
    main()
