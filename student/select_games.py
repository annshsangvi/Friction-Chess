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

import argparse, io, json, logging, os, re, sys, time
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


ZERO_CASTLE = re.compile(r"(?<![\d/.\-])0-0(-0)?(?![\d\-/])")
logging.getLogger("chess.pgn").setLevel(logging.CRITICAL)     # bad games are skipped; no log spam


def fix_castling(text):
    """Some broadcasts write castling with zeros (0-0, 0-0-0); PGN needs letters (O-O). Results stay untouched."""
    if "0-0" not in text:
        return text
    head, sep, moves = text.partition("\n\n")
    return head + sep + ZERO_CASTLE.sub(lambda m: "O-O-O" if m.group(1) else "O-O", moves)


def moves_and_clocks(text, need_clocks=True, min_plies=16, max_plies=400):
    game = chess.pgn.read_game(io.StringIO(fix_castling(text)))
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


# ------------------------------------------------------------------ fast path: parallel download + parallel scan
# The first big run spent 7 GPU hours waiting here: one Python thread read the month line by line from one HTTP
# stream while both GPUs idled. The fast path below (1) downloads the month in parallel byte ranges a few parts
# ahead, (2) scans 32 MB blocks of games in several worker processes, (3) applies exactly the same Pace rules in
# the same file order, so it keeps exactly the games the slow path keeps (chunks saved earlier stay valid).
B_SPEED = re.compile(rb'\[Event "[^"]*?(UltraBullet|Bullet|Blitz|Rapid|Classical)')
B_HDR = {k: re.compile(rb'\[%s "([^"]*)"\]' % k.encode()) for k in
         ("WhiteElo", "BlackElo", "TimeControl", "Termination", "UTCDate", "UTCTime")}
B_GAME = re.compile(rb"\n\[Event ")


def _b(rx, buf, s, e):
    m = rx.search(buf, s, e)
    return m.group(1) if m else None


def quick_block(job):
    """Worker: every game in a block that passes lichess_quick -> arrays (start, end, band, test, hour)."""
    import numpy as np
    buf, test_from = job
    starts = [0] + [m.start() + 1 for m in B_GAME.finditer(buf)]
    ends = starts[1:] + [len(buf)]
    out = [], [], [], [], []
    for s, e in zip(starts, ends):
        if buf.find(b"[%clk", s, e) < 0 or buf.find(b"[FEN ", s, e) >= 0:
            continue
        m = B_SPEED.search(buf, s, e)
        if not m or m.group(1) == b"UltraBullet":
            continue
        term, tc = _b(B_HDR["Termination"], buf, s, e), _b(B_HDR["TimeControl"], buf, s, e)
        if term not in (b"Normal", b"Time forfeit") or not tc or b"+" not in tc:
            continue
        try:
            w, bl = int(_b(B_HDR["WhiteElo"], buf, s, e)), int(_b(B_HDR["BlackElo"], buf, s, e))
        except (TypeError, ValueError):
            continue
        band = band_of((w + bl) / 2)
        date, tm = _b(B_HDR["UTCDate"], buf, s, e), _b(B_HDR["UTCTime"], buf, s, e)
        if band is None or not date or not tm:
            continue
        day, hr = int(date[8:10]), int(tm[:2])
        test = day >= test_from
        out[0].append(s); out[1].append(e); out[2].append(band); out[3].append(test)
        out[4].append((day - (test_from if test else 1)) * 24 + hr)
    return (np.array(out[0], np.int64), np.array(out[1], np.int64), np.array(out[2], np.int8),
            np.array(out[3], bool), np.array(out[4], np.int64), len(starts))


def _full_game(buf, s, e):
    text = buf[s:e].decode("utf-8", errors="replace")
    h = headers(text)
    mc = moves_and_clocks(text, need_clocks=True)
    if mc is None:
        return None
    w, b = int(h["WhiteElo"]), int(h["BlackElo"])
    return {"id": h["Site"].rsplit("/", 1)[-1], "m": " ".join(mc[0]), "w": w, "b": b, "tc": h["TimeControl"],
            "clk": mc[1], "res": h["Result"], "src": "lichess", "band": band_of((w + b) / 2), "date": h["UTCDate"]}


def select_lichess_fast(blocks, train_quota, test_quota, test_from=28, days=30, sink=None, log=print, workers=3,
                        log_every_s=120):
    """Same result as select_lichess, from an iterator of byte blocks that each end on a game boundary."""
    import collections, multiprocessing as mp
    import numpy as np
    train_hours, test_hours = (test_from - 1) * 24, (days - test_from + 1) * 24
    tr, te = Pace(train_quota, train_hours), Pace(test_quota, test_hours)
    seen, nbytes, t0, last = 0, 0, time.time(), time.time()
    pool = mp.get_context("spawn").Pool(max(1, workers))   # spawn: upload threads exist, fork could deadlock
    pending = collections.deque()
    it = iter(blocks)

    def handle(buf, res):
        s_, e_, band, test, hour, n = res
        got = []
        for is_test, pace in ((False, tr), (True, te)):
            for b in range(len(BANDS)):
                if pace.n[b] >= pace.quota:
                    continue
                idx = np.nonzero((test == is_test) & (band == b))[0]
                if not len(idx):
                    continue
                thr = pace.quota * np.minimum(1.0, (hour[idx] + 1) / pace.hours)
                j = 0
                while j < len(idx) and pace.n[b] < pace.quota:
                    ok = np.nonzero(thr[j:] > pace.n[b])[0]
                    if not len(ok):
                        break
                    j += int(ok[0])
                    i = idx[j]
                    g = _full_game(buf, int(s_[i]), int(e_[i]))
                    if g is not None:
                        pace.n[b] += 1
                        got.append((int(s_[i]), is_test, g))
                    j += 1
        for _, is_test, g in sorted(got, key=lambda x: x[0]):
            sink("test" if is_test else "train", g)
        return n

    try:
        done = False
        while not done or pending:
            while not done and len(pending) < 2 * max(1, workers):
                buf = next(it, None)
                if buf is None:
                    done = True
                    break
                pending.append((buf, pool.apply_async(quick_block, ((buf, test_from),))))
            if not pending:
                break
            buf, ar = pending.popleft()
            seen += handle(buf, ar.get())
            nbytes += len(buf)
            if time.time() - last > log_every_s:
                last, dt = time.time(), time.time() - t0
                log(f"  scanned {seen:,} games, {nbytes / 1e9:.1f} GB ({seen / dt:,.0f} games/s, {nbytes / 1e6 / dt:.0f} MB/s)"
                    f": train {sum(tr.n):,}/{tr.quota * len(BANDS):,}, test {sum(te.n):,}")
            if tr.full() and te.full():
                break
    finally:
        pool.terminate()
    log(f"lichess: read {seen:,} games in {(time.time() - t0) / 60:.0f} min; kept train {tr.n} test {te.n}")
    return {"read": seen, "train_per_band": tr.n, "test_per_band": te.n}


def cut_blocks(raw_chunks, block=32 << 20):
    """Bytes pieces -> blocks of about `block` bytes that end just before a line starting with '[Event '."""
    buf = bytearray()
    for piece in raw_chunks:
        buf += piece
        if len(buf) >= block:
            cut = buf.rfind(b"\n[Event ")
            if cut > 0:
                yield bytes(buf[:cut + 1])
                del buf[:cut + 1]
    if buf:
        yield bytes(buf)


def file_pieces(path, size=8 << 20):
    with open(path, "rb") as f:
        while True:
            b = f.read(size)
            if not b:
                return
            yield b


class Deadline(Exception):
    """The session's time is up: what was downloaded is cached, the next session continues."""


class CachedDownload:
    """Polite download of one big file: ONE connection at a time, parts of `part_bytes` fetched in order with byte
    ranges, HTTP 429/5xx answered by waiting (Retry-After, else 30 s doubling to 15 min), a dropped connection
    resumed where it stopped. Each finished part is saved to `cache` (a Store on the private HF repo) before it is
    read, so a later session reads those parts back from Hugging Face and continues downloading where this one
    stopped. read() returns the file's bytes in order (a file-like object for the zstd reader).
    (The first fix used 8 parallel range requests: database.lichess.org answered every one with HTTP 429.)"""

    def __init__(self, url, tmp, cache=None, part_bytes=512 << 20, log=print, deadline=None, ahead=2,
                 user_agent="friction-chess-research/1.0 (one connection)", min_wait=30.0):
        import queue, threading, requests
        self.url, self.tmp, self.cache, self.P, self.log = url, Path(tmp), cache, part_bytes, log
        self.deadline, self.min_wait = deadline, min_wait
        self.tmp.mkdir(parents=True, exist_ok=True)
        self.sess = requests.Session()
        self.sess.headers["User-Agent"] = user_agent
        self.size, self.cur, self.done_reading = None, None, False
        self.q = queue.Queue(maxsize=ahead)
        self.err = None
        self.got_net = 0
        self.t0 = time.time()
        self.stop_flag = False
        names = set(cache.remote_names()) if cache is not None else set()
        self.cached = {n for n in names if n.startswith("part_")}
        if "size.json" in names:
            self.size = json.loads(cache.fetch("size.json").read_text())["size"]
        self.th = threading.Thread(target=self._produce, daemon=True)
        self.th.start()

    # ---------------------------------------------------------------- producer (one background thread)
    def _sleep(self, s):
        end = time.time() + s
        while time.time() < end:
            if self.stop_flag:
                raise Deadline()
            if self.deadline and time.time() > self.deadline:
                raise Deadline()
            time.sleep(min(5, max(0, end - time.time())))

    def _get_range(self, a, b, path):
        """Bytes a..b (b None = to the end, only for the very first request) appended to `path`; resumes."""
        wait = self.min_wait
        while True:
            have = path.stat().st_size if path.exists() else 0
            if b is not None and have >= b - a + 1:
                return
            if self.deadline and time.time() > self.deadline:
                raise Deadline()
            end = "" if b is None else str(b)
            try:
                r = self.sess.get(self.url, headers={"Range": f"bytes={a + have}-{end}"}, stream=True, timeout=(30, 120))
                if r.status_code in (429, 500, 502, 503, 504):
                    ra = r.headers.get("Retry-After", "")
                    s = int(ra) if ra.isdigit() else wait
                    r.close()
                    self.log(f"  server busy (HTTP {r.status_code}); waiting {min(s, 900)} s, then the same single request")
                    self._sleep(min(s, 900))
                    wait = min(max(wait * 2, self.min_wait), 900)
                    continue
                if r.status_code != 206:
                    raise IOError(f"range request answered {r.status_code}")
                if self.size is None:
                    self.size = int(r.headers["Content-Range"].rsplit("/", 1)[1])
                    if b is None:                      # first request: only learn the size here
                        r.close()
                        return
                with open(path, "ab") as f:
                    for c in r.iter_content(1 << 20):
                        f.write(c)
                        self.got_net += len(c)
                        if self.stop_flag or (self.deadline and time.time() > self.deadline):
                            r.close()
                            raise Deadline()
                r.close()
                wait = self.min_wait
            except Deadline:
                raise
            except Exception as e:                       # dropped connection, timeout: wait, then resume
                self.log(f"  download interrupted ({type(e).__name__}: {e}); resuming in {wait} s")
                self._sleep(wait)
                wait = min(wait * 2, 900)

    def _produce(self):
        try:
            if self.size is None:
                self._get_range(0, None, self.tmp / "probe")
                (self.tmp / "probe").unlink(missing_ok=True)
                if self.cache is not None:
                    p = self.cache.dir / "size.json"
                    p.write_text(json.dumps({"size": self.size, "url": self.url}))
                    self.cache.put_file(p, wait=True)
            n = (self.size + self.P - 1) // self.P
            self.log(f"file is {self.size / 1e9:.1f} GB = {n} parts; {len(self.cached)} parts already saved on Hugging Face")
            for k in range(n):
                name = f"part_{k:05d}"
                path = self.tmp / name
                if name in self.cached:
                    path = self._from_cache(name)
                else:
                    a, b = k * self.P, min((k + 1) * self.P, self.size) - 1
                    part = self.tmp / (name + ".partial")
                    t = time.time()
                    self._get_range(a, b, part)
                    os.replace(part, path)
                    self.log(f"  part {k + 1}/{n} downloaded from Lichess ({(b - a + 1) / 1e6 / max(time.time() - t, 1e-3):.1f} MB/s)")
                    if self.cache is not None:
                        self.cache.put_file(path, wait=True)     # saved before it is read: a stop loses nothing
                self.q.put(path)
                if self.stop_flag:
                    return
            self.q.put(None)
        except BaseException as e:
            self.err = e
            self.q.put(None)

    def _from_cache(self, name):
        return self.cache.fetch_to(name, self.tmp / name)

    # ---------------------------------------------------------------- reader
    def read(self, n=-1):
        while True:
            if self.cur is None:
                if self.done_reading:
                    return b""
                p = self.q.get()
                if p is None:
                    self.done_reading = True
                    if self.err is not None:
                        raise self.err
                    return b""
                self.cur = (open(p, "rb"), p)
            data = self.cur[0].read(n if n and n > 0 else 1 << 24)
            if data:
                return data
            self.cur[0].close()
            self.cur[1].unlink()
            self.cur = None

    def close(self):
        self.stop_flag = True


def Store_(store, prefix, tmp):
    from .checkpoint import Store
    return Store(Path(tmp or store.dir / "_download") / "cache", repo=store.repo, token=store.token, prefix=prefix,
                 log=store.log)


def zst_pieces(fileobj, size=16 << 20):
    import zstandard
    d = zstandard.ZstdDecompressor()
    try:
        r = d.stream_reader(fileobj, read_across_frames=True)
    except TypeError:
        r = d.stream_reader(fileobj)
    while True:
        b = r.read(size)
        if not b:
            return
        yield b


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


def run_lichess(store, month, train_positions, test_games, log=print, lines=None, test_from=28, path=None,
                workers=3, tmp=None, deadline=None):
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
    sink = lambda kind, g: w.add(g) if kind == "train" else test.append(g)
    for attempt in range(1, 4):
        pf = None
        try:
            w.buf, w.i, test = [], 0, []
            if lines is not None:                               # tests: the old line-by-line path
                summ = select_lichess(lines, per_band_games, test_games // len(BANDS), test_from=test_from,
                                      sink=sink, log=log)
            else:
                if path is not None:
                    pieces = zst_pieces(open(path, "rb")) if str(path).endswith(".zst") else file_pieces(path)
                else:
                    raw = Store_(store, f"big/raw/{month}", tmp) if store.api else None
                    pf = CachedDownload(LICHESS_URL.format(month=month), Path(tmp or store.dir / "_download"),
                                        cache=raw, log=log, deadline=deadline)
                    pieces = zst_pieces(pf)
                summ = select_lichess_fast(cut_blocks(pieces), per_band_games, test_games // len(BANDS),
                                           test_from=test_from, sink=sink, log=log, workers=workers)
            break
        except Deadline:
            log("time is up: every downloaded part is saved on Hugging Face; run the notebook again to continue")
            raise
        except Exception as e:
            if lines is not None or path is not None or attempt == 3:
                raise
            log(f"lichess download failed ({type(e).__name__}: {e}); restarting the month (attempt {attempt + 1})")
        finally:
            if pf is not None:
                pf.close()
    w.flush()
    write_one(store, "test_sep.jsonl", test)
    summ.update(month=month, chunks=w.i, test_games=len(test))
    write_one(store, "lichess_done.json", [summ])     # one JSON line
    store.wait()
    if store.api and path is None and lines is None:   # the raw month is not needed any more: free the HF space
        try:
            store.api.delete_folder(f"big/raw/{month}", repo_id=store.repo, commit_message="selection done: drop raw month")
            store.api.super_squash_history(repo_id=store.repo)     # deleted big files still count until squashed
            log("deleted the cached raw month from Hugging Face")
        except Exception as e:
            log(f"could not delete big/raw/{month} ({type(e).__name__}); delete it by hand to free space")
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
    ap.add_argument("--lichess-file", help="read this PGN (or .pgn.zst) instead of downloading the month")
    ap.add_argument("--slow-path", action="store_true", help="tests: the old one-thread line reader")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1), help="scan processes")
    ap.add_argument("--tmp", help="where download parts wait (default <dir>/_download)")
    ap.add_argument("--max-hours", type=float, help="stop cleanly after this long (exit 3); the next run continues")
    ap.add_argument("--test-from", type=int, default=28, help="first day of the held-back test days")
    ap.add_argument("--chunk", type=int, default=CHUNK, help="games per chunk file")
    a = ap.parse_args(argv)
    globals()["CHUNK"] = a.chunk
    from .checkpoint import Store
    store = Store(a.dir, repo=a.hf_repo, prefix=a.hf_prefix)
    log = lambda s: print(s, flush=True)
    lines = open(a.lichess_file, errors="replace") if a.lichess_file and a.slow_path else None
    path = a.lichess_file if a.lichess_file and not a.slow_path else None
    if not a.skip_otb:              # small files, minutes: done first so labelling can start on them early
        run_otb(store, month_range(a.otb_first, a.otb_last), a.otb_test, a.otb_games, log=log)
    deadline = time.time() + a.max_hours * 3600 if a.max_hours else None
    try:
        run_lichess(store, a.month, a.train_positions, a.test_games, log=log, lines=lines, test_from=a.test_from,
                    path=path, workers=a.workers, tmp=a.tmp, deadline=deadline)
    except Deadline:
        store.wait()
        log("STOPPED at the time limit; saved. Run again to continue.")
        sys.exit(3)
    store.wait()
    if store.upload_errors:
        sys.exit(f"{store.upload_errors} uploads failed: run again (finished files are skipped)")
    log("selection finished")


if __name__ == "__main__":
    main()
