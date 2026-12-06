"""Build the elite over-the-board test set for the opponent-model benchmark.

Output: JSON lines, one game per line, no player names:
  {"id": "g000123", "w": 2650, "b": 2710, "m": "e2e4 e7e5 ...", "clk": [5400, 5390, ...] or null,
   "tc": "5400+30" or null, "tcclass": "classical", "date": "2026.11.14", "src": "broadcast"}

Rules (all on by default):
  * played ON or AFTER --after (default 2026-11-01). Allie 2.1 finished training on 28 Oct 2026 and
    its over-the-board data (TWIC, PGN Mentor, Lichess broadcasts) has no date cut-off, so only games
    played after training ended are guaranteed unseen. Games with no full date are dropped.
  * both players rated >= --min-rating (default 2400), standard chess from the start position,
    at least --min-plies plies (default 20), classical time control unless --keep-fast.
  * deduplicated (the same game often appears in TWIC and in broadcasts).
  * any game that is in our own elite training data (--exclude elite_games.jsonl, which also holds
    the held-out 5%) is removed: same full move list, or same first 40 plies with the same ratings.

Sources (combine freely):
  --broadcast-month 2026-11       Lichess broadcast database month (CC0), downloaded from
                                  https://database.lichess.org/broadcast/list.txt
  --twic 1670-1674                TWIC weekly zips (personal use only: never publish or commit)
  --pgn a.pgn b.pgn.zst c.zip     local files

Example:
  python build_testset.py --broadcast-month 2026-11 --broadcast-month 2026-12 \
      --exclude ~/friction_elite/data/elite_games.jsonl --out bench_data/testset.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import re
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import chess
import chess.pgn

UA = {"User-Agent": "friction-chess-benchmark/1.0"}
BROADCAST_LIST = "https://database.lichess.org/broadcast/list.txt"
TWIC_URL = "https://theweekinchess.com/zips/twic{n}g.zip"
FAST_WORDS = re.compile(r"\b(blitz|rapid|bullet|armageddon|speed|960|fischer ?random|freestyle)\b", re.I)


# ------------------------------------------------------------------ download helpers
def download(url: str, dest: Path, referer: str | None = None) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    h = dict(UA)
    if referer:
        h["Referer"] = referer
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            tmp.rename(dest)
            return dest
        except Exception as e:  # noqa: BLE001
            print(f"  download failed ({e}), retry {attempt + 1}/3", file=sys.stderr)
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"could not download {url}")


def broadcast_urls(month: str) -> list[str]:
    with urllib.request.urlopen(urllib.request.Request(BROADCAST_LIST, headers=UA), timeout=60) as r:
        urls = r.read().decode().split()
    hits = [u for u in urls if month in u.rsplit("/", 1)[-1]]
    if not hits:
        print(f"WARNING: no broadcast file for {month} yet (latest listed: {urls[-1:]}), skipping", file=sys.stderr)
    return hits


# ------------------------------------------------------------------ PGN reading
def open_text(path: Path):
    """Yield text streams for .pgn, .pgn.zst and .zip (every .pgn inside)."""
    name = path.name.lower()
    if name.endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            for n in z.namelist():
                if n.lower().endswith(".pgn"):
                    yield io.TextIOWrapper(z.open(n), encoding="utf-8", errors="replace")
    elif name.endswith(".zst"):
        import zstandard
        with open(path, "rb") as fh:
            yield io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding="utf-8", errors="replace")
    else:
        yield open(path, encoding="utf-8", errors="replace")


def parse_date(h) -> str | None:
    d = h.get("Date") or h.get("UTCDate") or ""
    m = re.fullmatch(r"(\d{4})\.(\d{2})\.(\d{2})", d.strip())
    return f"{m[1]}.{m[2]}.{m[3]}" if m else None


def parse_tc(tc: str | None) -> str | None:
    """'5400+30' style only; anything else (multi-period, '40/7200:1800') -> None (unknown)."""
    if tc and re.fullmatch(r"\d+(\+\d+)?", tc.strip()):
        return tc.strip()
    return None


def tc_class(h) -> str:
    """classical / rapid / blitz / unknown from TimeControl and the event name."""
    text = " ".join(h.get(k, "") for k in ("Event", "Round", "Site"))
    if FAST_WORDS.search(text):
        return "fast"
    tc = h.get("TimeControl", "")
    m = re.match(r"(\d+)(?:\+(\d+))?$", tc.strip())
    if m:
        est = int(m[1]) + 40 * int(m[2] or 0)
        return "classical" if est >= 3600 else ("rapid" if est >= 600 else "fast")
    m = re.match(r"(\d+)/(\d+)", tc.strip())          # '40/5400:...' multi-period = classical
    if m and int(m[2]) >= 3600:
        return "classical"
    return "unknown"


def game_to_rec(g, src: str) -> dict | None:
    h = g.headers
    if h.get("Variant", "Standard").lower() not in ("standard", "chess", "") or "FEN" in h or h.get("SetUp") == "1":
        return None
    try:
        w, b = int(h.get("WhiteElo", "0") or 0), int(h.get("BlackElo", "0") or 0)
    except ValueError:
        return None
    board = g.board()
    moves, clocks = [], []
    for node in g.mainline():
        moves.append(node.move.uci())
        clocks.append(node.clock())
        board.push(node.move)
    clk = [None if c is None else int(round(c)) for c in clocks]
    return {"w": w, "b": b, "m": " ".join(moves), "clk": clk if any(c is not None for c in clk) else None,
            "tc": parse_tc(h.get("TimeControl")), "tcclass": tc_class(h), "date": parse_date(h), "src": src}


def read_games(path: Path, src: str):
    for stream in open_text(path):
        while True:
            try:
                g = chess.pgn.read_game(stream)
            except Exception:  # noqa: BLE001 - a broken game, skip it
                continue
            if g is None:
                break
            if g.errors:
                continue
            r = game_to_rec(g, src)
            if r:
                yield r


# ------------------------------------------------------------------ dedupe / exclusion keys
def key_full(m: str) -> str:
    return hashlib.sha1(m.encode()).hexdigest()


def key_prefix(m: str, w: int, b: int, n: int = 40) -> str:
    return hashlib.sha1(f"{w}|{b}|{' '.join(m.split()[:n])}".encode()).hexdigest()


def load_exclusions(paths: list[Path]) -> tuple[set, set, int]:
    full, pref, n = set(), set(), 0
    for p in paths:
        with open(p) as f:
            for line in f:
                r = json.loads(line)
                full.add(key_full(r["m"]))
                pref.add(key_prefix(r["m"], r["w"], r["b"]))
                n += 1
    return full, pref, n


def keep(r: dict, a) -> str | None:
    """None if the game passes, else the reason it is dropped."""
    if not r["date"]:
        return "no_date"
    if r["date"].replace(".", "-") < a.after:
        return "before_cutoff"
    if min(r["w"], r["b"]) < a.min_rating:
        return "rating"
    if len(r["m"].split()) < a.min_plies:
        return "short"
    if not a.keep_fast and r["tcclass"] in ("fast", "rapid"):
        return "not_classical"
    return None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--broadcast-month", action="append", default=[], help="YYYY-MM, repeatable")
    p.add_argument("--twic", action="append", default=[], help="issue range like 1670-1674, repeatable")
    p.add_argument("--pgn", nargs="*", default=[], type=Path)
    p.add_argument("--exclude", nargs="*", default=[], type=Path,
                   help="our training jsonl files (elite_games.jsonl and any other elite data)")
    p.add_argument("--after", default="2026-11-01", help="keep games played on/after this date (YYYY-MM-DD)")
    p.add_argument("--min-rating", type=int, default=2400)
    p.add_argument("--min-plies", type=int, default=20)
    p.add_argument("--keep-fast", action="store_true", help="also keep rapid/blitz games")
    p.add_argument("--max-games", type=int, default=3000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--raw-dir", type=Path, default=Path("bench_data/raw"))
    p.add_argument("--out", type=Path, default=Path("bench_data/testset.jsonl"))
    a = p.parse_args(argv)
    if not a.exclude:
        print("WARNING: no --exclude file given, so overlap with our elite training set is NOT checked.",
              file=sys.stderr)

    files: list[tuple[Path, str]] = []
    for month in a.broadcast_month:
        for u in broadcast_urls(month):
            files.append((download(u, a.raw_dir / "broadcast" / u.rsplit("/", 1)[-1]), "broadcast"))
    for rng in a.twic:
        lo, _, hi = rng.partition("-")
        for n in range(int(lo), int(hi or lo) + 1):
            try:
                files.append((download(TWIC_URL.format(n=n), a.raw_dir / "twic" / f"twic{n}g.zip",
                                       referer="https://theweekinchess.com/twic"), "twic"))
            except RuntimeError as e:
                print(f"  skipping TWIC {n}: {e}", file=sys.stderr)
    files += [(f, "pgn") for f in a.pgn]
    if not files:
        p.error("give at least one source")

    ex_full, ex_pref, n_ex = load_exclusions(a.exclude)
    seen_full, seen_pref = set(), set()
    stats: dict[str, int] = {}
    kept = []
    for path, src in files:
        print(f"reading {path}")
        for r in read_games(path, src):
            why = keep(r, a)
            if why is None:
                kf, kp = key_full(r["m"]), key_prefix(r["m"], r["w"], r["b"])
                if kf in ex_full or kp in ex_pref:
                    why = "in_our_training_data"
                elif kf in seen_full or kp in seen_pref:
                    why = "duplicate"
                else:
                    seen_full.add(kf); seen_pref.add(kp)
                    kept.append(r)
            stats[why or "kept"] = stats.get(why or "kept", 0) + 1

    random.Random(a.seed).shuffle(kept)
    kept = kept[: a.max_games]
    kept.sort(key=lambda r: (r["date"], r["m"]))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for i, r in enumerate(kept):
            f.write(json.dumps({"id": f"g{i:06d}", **r}) + "\n")
    meta = {"after": a.after, "min_rating": a.min_rating, "excluded_training_games_checked": n_ex,
            "exclude_files": [str(x) for x in a.exclude], "sources": [str(x[0]) for x in files],
            "counts": stats, "written": len(kept),
            "date_range": [kept[0]["date"], kept[-1]["date"]] if kept else None,
            "with_clocks": sum(r["clk"] is not None for r in kept)}
    a.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))
    if stats.get("in_our_training_data"):
        print(f"removed {stats['in_our_training_data']} games that are in our elite training data")


if __name__ == "__main__":
    main()
