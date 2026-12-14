"""Pick the top-player test set: download each candidate's recent Chess.com games (public API, one request per
month per player, one at a time) and keep the most active ones. Player data goes to results/strong/ (git-ignored).

  python -m student.pick_players --since 2026-11-01 --months 2026-11 2026-12 --keep 5
Candidates (verified on chess.com, Dec 2026): Hikaru (#1 blitz, top-5 bullet), MagnusCarlsen, Firouzja2003 (#2 blitz),
nihalsarin (#5 blitz), FabianoCaruana, GMWSO (Wesley So). GothamChess is always kept (our original strong player).
"""
from __future__ import annotations

import argparse, subprocess, sys, time
from pathlib import Path

from .friction_tests import load_games

CANDIDATES = ["Hikaru", "MagnusCarlsen", "Firouzja2003", "nihalsarin", "FabianoCaruana", "GMWSO"]
ALWAYS = ["GothamChess"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--since", default="2026-11-01", help="only games from this date (after all training data)")
    ap.add_argument("--months", nargs="+", default=["2026-11", "2026-12"])
    ap.add_argument("--keep", type=int, default=5, help="top players to keep besides GothamChess")
    ap.add_argument("--min-games", type=int, default=60)
    ap.add_argument("--dir", default="results/strong")
    a = ap.parse_args(argv)
    d = Path(a.dir); d.mkdir(parents=True, exist_ok=True)
    counts = {}
    for p in CANDIDATES + ALWAYS:
        f = d / f"{p}_chesscom.pgn"
        if not f.exists() or f.stat().st_size == 0:
            subprocess.run([sys.executable, "-m", "student.fetch_chesscom", p, *a.months, "--out", str(f)], check=False)
            time.sleep(2)                                    # be polite to the public API
        counts[p] = len(load_games(f, p, a.since)) if f.exists() else 0
        print(f"  {p:<16} {counts[p]:>5} usable games since {a.since}", flush=True)
    top = [p for p in sorted(CANDIDATES, key=lambda p: -counts[p]) if counts[p] >= a.min_games][: a.keep]
    chosen = top + [p for p in ALWAYS if counts[p] > 0]
    (d / "players.txt").write_text("\n".join(chosen) + "\n")
    print("chosen:", ", ".join(f"{p} ({counts[p]})" for p in chosen))


if __name__ == "__main__":
    main()
