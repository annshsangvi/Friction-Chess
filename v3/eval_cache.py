"""On-disk Stockfish eval cache for v3 (sqlite, keyed by position, depth, multipv).

CachedEvaluator is v2's Evaluator with the same results remembered between runs, so
re-running the benchmark on the same positions skips Stockfish. Default folder is
v3/cache/ (gitignored, local only). Entries from searches that stopped before the
requested depth (time cap) are NOT stored, so a cache hit is always a full-depth result.
Stockfish threads/hash are not part of the key: results can differ slightly between
settings; delete the cache folder if you want a clean slate.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import chess
import chess.engine

import _v2path  # noqa: F401
from sf_eval import MATE_CP, Evaluator, Line, _key, _terminal_cp

DEFAULT_DIR = Path(__file__).resolve().parent / "cache"


class DiskCache:
    def __init__(self, folder):
        folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(folder / "sf_evals.sqlite")
        self.db.execute("CREATE TABLE IF NOT EXISTS ev (k TEXT PRIMARY KEY, v TEXT)")
        self.hits = self.misses = 0

    def get(self, key: str):
        row = self.db.execute("SELECT v FROM ev WHERE k=?", (key,)).fetchone()
        if row is None:
            self.misses += 1; return None
        self.hits += 1
        return json.loads(row[0])

    def put(self, key: str, value) -> None:
        self.db.execute("INSERT OR REPLACE INTO ev VALUES (?,?)", (key, json.dumps(value)))
        self.db.commit()

    def close(self) -> None:
        self.db.close()


class CachedEvaluator(Evaluator):
    def __init__(self, engine_path=None, threads=1, hash_mb=256, cache_dir=DEFAULT_DIR):
        super().__init__(engine_path, threads, hash_mb)
        self.disk = DiskCache(cache_dir) if cache_dir else None

    def close(self) -> None:
        if self.disk:
            self.disk.close()
        super().close()

    def _stats(self) -> str:
        return f"cache hits {self.disk.hits}, misses {self.disk.misses}" if self.disk else "cache off"

    # --- v2 interface -------------------------------------------------
    def analyse(self, board, multipv, depth):
        key = (_key(board), multipv, depth)
        if self.disk is None or key in self._lines_cache:
            return super().analyse(board, multipv, depth)
        n = min(multipv, board.legal_moves.count())
        if n == 0:
            return []
        k = f"lines|{key[0]}|{depth}|{n}"
        hit = self.disk.get(k)
        if hit is not None:
            lines = [Line(chess.Move.from_uci(u), cp, tuple(pv)) for u, cp, pv in hit]
            self._lines_cache[key] = lines
            if lines:
                self._value_cache.setdefault((key[0], depth), lines[0].cp)
            return lines
        lines = super().analyse(board, multipv, depth)
        self.disk.put(k, [(l.move.uci(), l.cp, list(l.pv)) for l in lines])
        return lines

    def value(self, board, depth):
        if self.disk is None or _terminal_cp(board) is not None or (_key(board), depth) in self._value_cache:
            return super().value(board, depth)
        k = f"value|{_key(board)}|{depth}|1"
        hit = self.disk.get(k)
        if hit is None:
            hit = super().value(board, depth)
            self.disk.put(k, hit)
        self._value_cache[(_key(board), depth)] = hit
        return hit

    # --- deep checks used by benchmark_v3 (time-limited) ----------------
    def deep_best(self, board, depth, secs):
        k = f"best|{_key(board)}|{depth}|1"
        hit = self.disk.get(k) if self.disk else None
        if hit is not None:
            return chess.Move.from_uci(hit[0]), hit[1], hit[2]
        info = self.engine.analyse(board, chess.engine.Limit(depth=depth, time=secs))
        move, cp, d = info["pv"][0], int(info["score"].relative.score(mate_score=MATE_CP)), info.get("depth", 0)
        if self.disk and d >= depth:
            self.disk.put(k, [move.uci(), cp, d])
        return move, cp, d

    def deep_value(self, board, depth, secs):
        t = _terminal_cp(board)
        if t is not None:
            return t, depth
        k = f"dvalue|{_key(board)}|{depth}|1"
        hit = self.disk.get(k) if self.disk else None
        if hit is not None:
            return hit[0], hit[1]
        info = self.engine.analyse(board, chess.engine.Limit(depth=depth, time=secs))
        cp, d = int(info["score"].relative.score(mate_score=MATE_CP)), info.get("depth", 0)
        if self.disk and d >= depth:
            self.disk.put(k, [cp, d])
        return cp, d


def add_cache_args(ap) -> None:
    ap.add_argument("--cache-dir", default=str(DEFAULT_DIR), help="Stockfish eval cache folder (gitignored)")
    ap.add_argument("--no-cache", action="store_true")


def cache_dir_from_args(args):
    return None if args.no_cache else args.cache_dir
