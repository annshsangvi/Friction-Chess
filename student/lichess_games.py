"""Stream a Lichess monthly dump (CC0) and keep strong, clocked, standard games as JSONL.

  python -m student.lichess_games --month 2026-10 --out games.jsonl --n 8000 --min-elo 2000

Games come in the dump's order (by end time), so the first N matching games are the earliest of the month;
the file is read as a stream and abandoned once N games are found (a few hundred MB, not the whole 30 GB).
Each line: {"id", "m": "e2e4 e7e5 ...", "w", "b", "tc": "180+2", "clk": [secs after each ply], "res": "1-0"}.
"""
from __future__ import annotations

import argparse, io, json, re, sys
from pathlib import Path

import chess.pgn

URL = "https://database.lichess.org/standard/lichess_db_standard_rated_{month}.pgn.zst"
EVENT_OK = re.compile(r'\[Event "[^"]*(Blitz|Rapid|Classical)[^"]*"\]')
HDR = {k: re.compile(r'\[%s "([^"]*)"\]' % k) for k in ("WhiteElo", "BlackElo", "TimeControl", "Site", "Result", "Termination")}


def iter_game_texts(lines):
    """Split a PGN line stream into one text per game (a game starts at its [Event line)."""
    buf = []
    for line in lines:
        if line.startswith("[Event ") and buf:
            yield "".join(buf)
            buf = []
        buf.append(line)
    if buf:
        yield "".join(buf)


def parse_game(text, min_elo=2000, min_plies=24, max_plies=400):
    """A game dict, or None if it is filtered out (cheap text checks first, python-chess only for survivors)."""
    if "[%clk" not in text or "[FEN " in text or not EVENT_OK.search(text):
        return None
    h = {}
    for k, rx in HDR.items():
        m = rx.search(text)
        if not m:
            return None
        h[k] = m.group(1)
    try:
        w, b = int(h["WhiteElo"]), int(h["BlackElo"])
    except ValueError:
        return None
    if min(w, b) < min_elo or h["Termination"] != "Normal" or "+" not in h["TimeControl"]:
        return None
    game = chess.pgn.read_game(io.StringIO(text))
    if game is None or game.errors:
        return None
    ucis, clk = [], []
    for node in game.mainline():
        ucis.append(node.move.uci())
        c = node.clock()
        clk.append(None if c is None else int(c))
    if not (min_plies <= len(ucis) <= max_plies) or any(c is None for c in clk):
        return None
    return {"id": h["Site"].rsplit("/", 1)[-1], "m": " ".join(ucis), "w": w, "b": b, "tc": h["TimeControl"],
            "clk": clk, "res": h["Result"]}


def stream_lines(month):
    import requests, zstandard
    r = requests.get(URL.format(month=month), stream=True, timeout=60)
    r.raise_for_status()
    reader = zstandard.ZstdDecompressor().stream_reader(r.raw)
    return io.TextIOWrapper(reader, encoding="utf-8", errors="replace")


def collect(lines, n, min_elo=2000, log_every=2000):
    out, seen = [], 0
    for text in iter_game_texts(lines):
        seen += 1
        g = parse_game(text, min_elo)
        if g:
            out.append(g)
            if len(out) % log_every == 0:
                print(f"  kept {len(out)} of {seen} games read", flush=True)
            if len(out) >= n:
                break
    print(f"kept {len(out)} of {seen} games read", flush=True)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--month", default="2026-10")
    p.add_argument("--n", type=int, default=8000)
    p.add_argument("--min-elo", type=int, default=2000)
    p.add_argument("--out", type=Path, default=Path("games.jsonl"))
    a = p.parse_args(argv)
    games = []
    for month in (a.month, "2026-09"):            # September only if October's file is not there at all
        for attempt in range(1, 4):               # a dropped connection restarts the same month (same games, same order)
            try:
                print("reading", URL.format(month=month), f"(attempt {attempt})", flush=True)
                games = collect(stream_lines(month), a.n, a.min_elo)
                break
            except Exception as e:
                print(f"could not read {month}: {type(e).__name__}: {e}", flush=True)
                if "404" in str(e):
                    break
        if games:
            break
    if not games:
        sys.exit("no games kept: check the month's file exists at database.lichess.org")
    with open(a.out, "w") as f:
        for g in games:
            f.write(json.dumps(g) + "\n")
    print("wrote", a.out, len(games), "games")


if __name__ == "__main__":
    main()
