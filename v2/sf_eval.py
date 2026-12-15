"""Stockfish helper for Friction Chess v2.

Everything here is from the SIDE TO MOVE's point of view unless a name says
otherwise. Scores are centipawns with mates mapped to +/-MATE_CP, and are
converted to win probability with the Lichess formula so that "how bad is a
mistake" means the same thing at +0.3 and at +6.0.
"""

from __future__ import annotations

import math
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import chess
import chess.engine

MATE_CP = 10_000
MAX_SEARCH_S = 60.0   # safety cap: a depth-limited search can very rarely run away (seen once at 30+ min)
MAX_CACHE = 300_000   # cached positions per table before it is cleared (a long app session stays small)


class Cancelled(Exception):
    """A search was stopped because `Evaluator.cancel` was set (the app drops a background job for a real request)."""


def win_prob(cp: float) -> float:
    """Lichess win-probability curve (0..1) for a side-to-move centipawn score."""
    cp = max(-MATE_CP, min(MATE_CP, cp))
    return 1.0 / (1.0 + math.exp(-0.00368208 * cp))


def find_stockfish(explicit: str | os.PathLike | None = None) -> str:
    candidates = [explicit, os.environ.get("STOCKFISH_PATH"),
                  "/opt/homebrew/bin/stockfish", "/usr/local/bin/stockfish",
                  shutil.which("stockfish")]
    for c in candidates:
        if c and Path(c).expanduser().is_file() and os.access(Path(c).expanduser(), os.X_OK):
            return str(Path(c).expanduser())
    raise FileNotFoundError("Stockfish not found: pass --engine or set STOCKFISH_PATH")


@dataclass(frozen=True)
class Line:
    move: chess.Move
    cp: int            # side-to-move POV, mates mapped to +/-MATE_CP
    pv: tuple[str, ...] = ()


def _terminal_cp(board: chess.Board) -> int | None:
    if board.is_checkmate():
        return -MATE_CP
    if board.is_stalemate() or board.is_insufficient_material() or board.can_claim_draw():
        return 0
    return None


def _key(board: chess.Board) -> str:
    # Position without move counters; repetition history is ignored on purpose.
    return board.epd()


class Evaluator:
    """Thin, cached wrapper around one Stockfish process."""

    def __init__(self, engine_path: str | None = None, threads: int = 1, hash_mb: int = 256):
        self.engine = chess.engine.SimpleEngine.popen_uci(find_stockfish(engine_path))
        self.engine.configure({"Threads": threads, "Hash": hash_mb})
        self._value_cache: dict[tuple[str, int], int] = {}
        self._lines_cache: dict[tuple[str, int, int], list[Line]] = {}
        self.calls = 0
        # Set to a threading.Event to make searches stoppable: once it is set, the running search stops
        # and Cancelled is raised. None (the default) = plain blocking searches, exactly as before.
        self.cancel = None

    def _check_cancel(self) -> None:
        if self.cancel is not None and self.cancel.is_set():
            raise Cancelled()

    def _search(self, board: chess.Board, limit: chess.engine.Limit, multipv: int | None):
        """engine.analyse, but stoppable through self.cancel. Same results when it runs to the end."""
        self._check_cancel()
        if self.cancel is None:
            return self.engine.analyse(board, limit, multipv=multipv)
        with self.engine.analysis(board, limit, multipv=multipv) as an:
            for _ in an:
                if self.cancel.is_set():
                    an.stop()
                    break
            an.wait()
            self._check_cancel()
            return an.multipv if multipv is not None else an.info

    def _trim(self) -> None:
        for c in (self._value_cache, self._lines_cache):
            if len(c) > MAX_CACHE:
                c.clear()

    def close(self) -> None:
        self.engine.quit()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def analyse(self, board: chess.Board, multipv: int, depth: int) -> list[Line]:
        """Top `multipv` moves, best first."""
        key = (_key(board), multipv, depth)
        if key in self._lines_cache:
            return self._lines_cache[key]
        n = min(multipv, board.legal_moves.count())
        if n == 0:
            return []
        self.calls += 1
        infos = self._search(board, chess.engine.Limit(depth=depth, time=MAX_SEARCH_S), n)
        if isinstance(infos, dict):
            infos = [infos]
        lines = []
        for info in infos:
            pv = info.get("pv")
            if not pv or "score" not in info:
                continue
            cp = info["score"].relative.score(mate_score=MATE_CP)
            lines.append(Line(pv[0], int(cp), tuple(m.uci() for m in pv[:6])))
        lines.sort(key=lambda l: l.cp, reverse=True)
        self._trim()
        self._lines_cache[key] = lines
        if lines:
            self._value_cache.setdefault((_key(board), depth), lines[0].cp)
        return lines

    def value(self, board: chess.Board, depth: int) -> int:
        """Score of the position for the side to move."""
        t = _terminal_cp(board)
        if t is not None:
            return t
        key = (_key(board), depth)
        if key not in self._value_cache:
            self.calls += 1
            info = self._search(board, chess.engine.Limit(depth=depth, time=MAX_SEARCH_S), None)
            self._trim()
            self._value_cache[key] = int(info["score"].relative.score(mate_score=MATE_CP))
        return self._value_cache[key]
