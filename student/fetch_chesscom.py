"""Download a player's Chess.com games for given months into one PGN (public API, no login).

  python -m student.fetch_chesscom GothamChess 2026-11 2026-12 --out results/strong/GothamChess_chesscom.pgn

Player data: keep it out of git (results/ is ignored).
"""
import argparse, json, sys, urllib.request
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("user")
    ap.add_argument("months", nargs="+", help="YYYY-MM")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    out = []
    for ym in a.months:
        y, m = ym.split("-")
        url = f"https://api.chess.com/pub/player/{a.user.lower()}/games/{y}/{m}"
        req = urllib.request.Request(url, headers={"User-Agent": "friction-chess-research/0.1"})
        try:
            games = json.load(urllib.request.urlopen(req, timeout=60)).get("games", [])
        except Exception as e:
            print(f"{ym}: {e}", file=sys.stderr)
            continue
        keep = [g["pgn"] for g in games if g.get("rated") and g.get("rules") == "chess" and g.get("time_class") != "daily" and g.get("pgn")]
        print(f"{ym}: {len(games)} games, {len(keep)} rated standard non-daily")
        out += keep
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n\n".join(out) + "\n")
    print(f"saved {len(out)} games to {a.out}")


if __name__ == "__main__":
    main()
