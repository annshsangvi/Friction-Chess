"""Game selection for the big run: Lichess games spread over a whole month by rating band, plus over-the-board games.

Lichess (CC0), one monthly dump read as a stream (default September 2026, after Allie's training data ends):
  - every speed except UltraBullet: bullet is kept (most of GothamChess's games are bullet)
  - games that ended normally OR on time (time scrambles are where people blunder)
  - standard start, clocks on every move, both ratings known, 16-400 plies
  - band = the two players' average rating: 800-1000, 1000-1200, ..., 2400-2600, and 2600+ (10 bands, equal quotas)
  - spread: each band may only be "ahead" of an even pace through the month (hour by hour), so its games come from
    every day and hour, not the first morning; rare bands take whatever comes
  - days 1 to TEST_FROM-1 -> training chunks; days TEST_FROM to the end -> the all-rating test (never trained on)
Over-the-board (Lichess broadcast exports, database.lichess.org/broadcast/lichess_db_broadcast_YYYY-MM.pgn.zst):
  - both players 2200+, average 2300+; every average-2500+ game first, then 2300-2500 until the quota; duplicates
    (the same moves and ratings relayed twice) removed; ratings are FIDE (the model also sees src = otb)
  - months up to October 2026 for training; November 2026 (2400+ average) is the over-the-board test

Output (each file uploaded to the private Hugging Face repo as soon as it is complete, so a stop loses nothing):
  games/lc_00000.jsonl ...  2,000 Lichess training games each       games/otb_00000.jsonl ... over-the-board
  games/test_sep.jsonl      Lichess test days                       games/test_otb.jsonl     over-the-board test
  games/lichess_done.json, otb_done.json   markers with counts
Line format as lichess_games: {"id","m","w","b","tc","clk","res"} plus "src" ("lichess"/"otb") and "band".
Rerunning regenerates exactly the same games (the selection is deterministic) and skips chunks already saved.
"""
from __future__ import annotations

import argparse, io, json, re, sys, time
from datetime import datetime, timezone
from pathlib import Path

import chess.pgn

LICHESS_URL = "https://database.lichess.org/standard/lichess_db_standard_rated_{month}.pgn.zst"
BROADCAST_URL = "https://database.lichess.org/broadcast/lichess_db_broadcast_{month}.pgn.zst"
SPEED = re.compile(r'\[Event "[^"]*?(UltraBullet|Bullet|Blitz|Rapid|Classical)')
HDR = {k: re.compile(r'\[%s "([^"]*)"\]' % k) for k in
       ("WhiteElo", "BlackElo", "TimeControl", "Site", "Result", "Termination", "UTCDate", "UTCTime")}
BANDS = [(800 + 200 * i, 1000 + 200 * i) for i in range(9)] + [(2600, 9999)]
CHUNK = 2000


def band_of(avg):
    for i, (lo, hi) in enumerate(BANDS):
        if lo <= avg < hi:
            return i
    return None


def iter_game_texts(lines):
    buf = []
    for line in lines:
        if line.startswith("[Event ") and buf:
            yield "".join(buf)
            buf = []
        buf.append(line)
    if buf:
        yield "".join(buf)


def stream_lines(url):
    import requests, zstandard
    r = requests.get(url, stream=True, timeout=60)
    r.raise_for_status()
    return io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(r.raw), encoding="utf-8", errors="replace")


def moves_and_clocks(text, need_clocks=True, min_plies=16, max_plies=400):
    game = chess.pgn.read_game(io.StringIO(text))
    if game is None or game.errors:
        return None
    ucis, clk = [], []
    for node in game.mainline():
        ucis.append(node.move.uci())
        c = node.clock()
        clk.append(None if c is None else int(c))
    if not (min_plies <= len(ucis) <= max_plies):
        return None
    if need_clocks and any(c is None for c in clk):
        return None
    return ucis, (clk if all(c is not None for c in clk) else None)


def headers(text):
    h = {}
    for k, rx in HDR.items():
        m = rx.search(text)
        h[k] = m.group(1) if m else None
    return h


class Pace:
    """Quota per band, released evenly over `hours`: a band may take a game only while it is behind its even pace."""

    def __init__(self, quota, hours):
        self.quota, self.hours = quota, hours
        self.n = [0] * len(BANDS)

    def wants(self, b, hour):
        return self.n[b] < self.quota and self.n[b] < self.quota * min(1.0, (hour + 1) / self.hours)

    def full(self):
        return all(x >= self.quota for x in self.n)


def lichess_quick(text):
    """Cheap checks on the raw text. Returns (headers, band) or None."""
    if "[%clk" not in text or "[FEN " in text:
        return None
    m = SPEED.search(text)
    if not m or m.group(1) == "UltraBullet":
        return None
    h = headers(text)
    if h["Termination"] not in ("Normal", "Time forfeit") or not h["TimeControl"] or "+" not in h["TimeControl"]:
        return None
    try:
        w, b = int(h["WhiteElo"]), int(h["BlackElo"])
    except (TypeError, ValueError):
        return None
    band = band_of((w + b) / 2)
    if band is None or not h["UTCDate"] or not h["UTCTime"]:
        return None
    return h, w, b, band


def select_lichess(lines, train_quota, test_quota, test_from=28, days=30, sink=None, log=print, log_every=2_000_000):
    """Stream one month; call sink(kind, game) for each kept game, kind 'train' or 'test'. Deterministic."""
    train_hours, test_hours = (test_from - 1) * 24, (days - test_from + 1) * 24
    tr, te = Pace(train_quota, train_hours), Pace(test_quota, test_hours)
    seen, t0 = 0, time.time()
    for text in iter_game_texts(lines):
        seen += 1
        if seen % log_every == 0:
            log(f"  read {seen:,} games ({time.time() - t0:.0f}s): train {sum(tr.n):,}, test {sum(te.n):,}")
        q = lichess_quick(text)
        if q is None:
            continue
        h, w, b, band = q
        d = datetime.strptime(h["UTCDate"] + " " + h["UTCTime"], "%Y.%m.%d %H:%M:%S").replace(tzinfo=timezone.utc)
        test = d.day >= test_from
        pace = te if test else tr
        hour = (d.day - (test_from if test else 1)) * 24 + d.hour
        if not pace.wants(band, hour):
            if tr.full() and te.full():
                break
            continue
        mc = moves_and_clocks(text, need_clocks=True)
        if mc is None:
            continue
        pace.n[band] += 1
        g = {"id": h["Site"].rsplit("/", 1)[-1], "m": " ".join(mc[0]), "w": w, "b": b, "tc": h["TimeControl"],
             "clk": mc[1], "res": h["Result"], "src": "lichess", "band": band, "date": h["UTCDate"]}
        sink("test" if test else "train", g)
        if tr.full() and te.full():
            break
    log(f"lichess: read {seen:,} games; kept train {tr.n} test {te.n}")
    return {"read": seen, "train_per_band": tr.n, "test_per_band": te.n}


def otb_candidates(lines, min_each=2200, min_avg=2300):
    """Over-the-board games from a broadcast export: standard start, both ratings known and high."""
    out = []
    for text in iter_game_texts(lines):
        if "[FEN " in text or '[Variant "' in text and '[Variant "Standard"' not in text:
            continue
        h = headers(text)
        try:
            w, b = int(h["WhiteElo"]), int(h["BlackElo"])
        except (TypeError, ValueError):
            continue
        if min(w, b) < min_each or (w + b) / 2 < min_avg:
            continue
        mc = moves_and_clocks(text, need_clocks=False, min_plies=16)
        if mc is None:
            continue
        tc = h["TimeControl"] if h["TimeControl"] and re.fullmatch(r"\d+\+\d+", h["TimeControl"]) else None
        out.append({"m": " ".join(mc[0]), "w": w, "b": b, "tc": tc, "clk": mc[1] if tc else None,
                    "res": h["Result"] or "*", "src": "otb", "date": (h["UTCDate"] or "")})
    return out


def pick_otb(cands, max_games):
    """Dedupe (same moves + ratings), then every 2500+ average game first, then 2300-2500, newest first."""
    seen, uniq = set(), []
    for g in cands:
        key = (g["m"], g["w"], g["b"])
        if key not in seen:
            seen.add(key)
            uniq.append(g)
    top = [g for g in uniq if (g["w"] + g["b"]) / 2 >= 2500]
    rest = [g for g in uniq if (g["w"] + g["b"]) / 2 < 2500]
    rest.sort(key=lambda g: g["date"], reverse=True)
    chosen = (top + rest)[:max_games]
    for i, g in enumerate(chosen):
        g["id"] = f"otb{i:06d}"
    return chosen


class Writer:
    """Chunked JSONL writer that skips chunks already saved (locally or in the repo) and uploads each new one."""

    def __init__(self, store, prefix, done_names):
        self.store, self.prefix, self.done = store, prefix, done_names
        self.buf, self.i, self.written = [], 0, 0

    def add(self, g):
        self.buf.append(g)
        if len(self.buf) >= CHUNK:
            self.flush()

    def flush(self):
        if not self.buf:
            return
        name = f"{self.prefix}_{self.i:05d}.jsonl"
        if name not in self.done:
            p = self.store.dir / name
            tmp = p.with_suffix(".tmp")
            tmp.write_text("".join(json.dumps(g) + "\n" for g in self.buf))
            tmp.replace(p)
            self.store.put_file(p)
            self.written += 1
        self.buf, self.i = [], self.i + 1


def write_one(store, name, games):
    p = store.dir / name
    p.write_text("".join(json.dumps(g) + "\n" for g in games))
    store.put_file(p, wait=True)


def run_lichess(store, month, train_positions, test_games, log=print, lines=None, test_from=28):
    """Select and save; returns the summary. Skips everything if lichess_done.json exists."""
    if store.has("lichess_done.json"):
        return json.loads(store.fetch("lichess_done.json").read_text())
    remote = set(store.remote_names())
    done = {n for n in remote | {f.name for f in store.dir.iterdir()} if n.startswith("lc_")}
    per_band_games = max(1, int(train_positions / 62 / len(BANDS)))   # ~62 positions per game after ply 8
    w = Writer(store, "lc", done)
    test = []
    log(f"lichess {month}: {per_band_games:,} training games per band x {len(BANDS)} bands, "
        f"{test_games // len(BANDS):,} test games per band; {len(done)} chunks already saved")
    for attempt in range(1, 4):
        try:
            src = lines if lines is not None else stream_lines(LICHESS_URL.format(month=month))
            w.buf, w.i, test = [], 0, []
            summ = select_lichess(src, per_band_games, test_games // len(BANDS), test_from=test_from,
                                  sink=lambda kind, g: w.add(g) if kind == "train" else test.append(g), log=log)
            break
        except Exception as e:
            if lines is not None or attempt == 3:
                raise
            log(f"lichess stream failed ({type(e).__name__}: {e}); restarting the month (attempt {attempt + 1})")
    w.flush()
    write_one(store, "test_sep.jsonl", test)
    summ.update(month=month, chunks=w.i, test_games=len(test))
    write_one(store, "lichess_done.json", [summ])     # one JSON line
    store.wait()
    return summ


def run_otb(store, months, test_month, max_games, log=print, fetch=None):
    """Over-the-board training chunks + test. fetch(month) -> line iterator (tests inject their own)."""
    if store.has("otb_done.json"):
        return json.loads(store.fetch("otb_done.json").read_text())
    fetch = fetch or (lambda m: stream_lines(BROADCAST_URL.format(month=m)))
    cands, missing = [], []
    for m in months:
        try:
            got = otb_candidates(fetch(m))
            cands += got
            log(f"  broadcasts {m}: {len(got)} games 2200+")
        except Exception as e:
            missing.append(m)
            log(f"  broadcasts {m}: not available ({type(e).__name__}); skipped")
    chosen = pick_otb(cands, max_games)
    train_keys = {(g["m"], g["w"], g["b"]) for g in chosen}
    test = []
    try:
        test = [g for g in otb_candidates(fetch(test_month), min_avg=2400) if (g["m"], g["w"], g["b"]) not in train_keys]
        test = pick_otb(test, 2000)
        for g in test:
            g["id"] = "t" + g["id"]
    except Exception as e:
        log(f"  over-the-board test month {test_month} not available ({type(e).__name__})")
    done = {n for n in set(store.remote_names()) | {f.name for f in store.dir.iterdir()} if n.startswith("otb_")}
    w = Writer(store, "otb", done)
    for g in chosen:
        w.add(g)
    w.flush()
    write_one(store, "test_otb.jsonl", test)
    summ = {"candidates": len(cands), "chosen": len(chosen), "chunks": w.i, "test_games": len(test),
            "top_2500": sum((g["w"] + g["b"]) / 2 >= 2500 for g in chosen), "missing_months": missing}
    write_one(store, "otb_done.json", [summ])
    store.wait()
    log(f"over-the-board: {summ}")
    return summ


def month_range(first, last):
    y, m = map(int, first.split("-"))
    out = []
    while f"{y:04d}-{m:02d}" <= last:
        out.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--hf-repo")
    ap.add_argument("--hf-prefix", default="big/games")
    ap.add_argument("--month", default="2026-09")
    ap.add_argument("--train-positions", type=float, default=12e6)
    ap.add_argument("--test-games", type=int, default=3000)
    ap.add_argument("--otb-games", type=int, default=42000, help="about 3M positions")
    ap.add_argument("--otb-first", default="2024-01")
    ap.add_argument("--otb-last", default="2026-10")
    ap.add_argument("--otb-test", default="2026-11")
    ap.add_argument("--skip-otb", action="store_true")
    ap.add_argument("--lichess-file", help="tests: read this PGN instead of downloading the month")
    ap.add_argument("--test-from", type=int, default=28, help="first day of the held-back test days")
    ap.add_argument("--chunk", type=int, default=CHUNK, help="games per chunk file")
    a = ap.parse_args(argv)
    globals()["CHUNK"] = a.chunk
    from .checkpoint import Store
    store = Store(a.dir, repo=a.hf_repo, prefix=a.hf_prefix)
    log = lambda s: print(s, flush=True)
    lines = open(a.lichess_file, errors="replace") if a.lichess_file else None
    run_lichess(store, a.month, a.train_positions, a.test_games, log=log, lines=lines, test_from=a.test_from)
    if not a.skip_otb:
        run_otb(store, month_range(a.otb_first, a.otb_last), a.otb_test, a.otb_games, log=log)
    store.wait()
    log("selection finished")


if __name__ == "__main__":
    main()
