"""Background pre-computation in the v2 app engine: same answers, instant when ready, real requests go first."""
from __future__ import annotations

import sys
import threading
import time
import unittest
from pathlib import Path

import chess

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "v2"), str(ROOT / "v2" / "tests")]

import v2_web                                                   # noqa: E402
from sf_eval import Cancelled                                   # noqa: E402
from test_friction_v2 import ScriptedEvaluator, ScriptedModel   # noqa: E402


class SlowEvaluator(ScriptedEvaluator):
    """Scripted Stockfish whose root search takes `delay` seconds and stops when .cancel is set, like sf_eval."""

    def __init__(self, delay=0.0):
        super().__init__()
        self.delay, self.cancel, self.cancelled, self.roots_done = delay, None, 0, []

    def analyse(self, board, multipv, depth):
        end = time.time() + self.delay
        while time.time() < end:
            if self.cancel is not None and self.cancel.is_set():
                self.cancelled += 1
                raise Cancelled()
            time.sleep(0.005)
        self.roots_done.append(board.fen())
        return super().analyse(board, multipv, depth)

    def close(self):
        pass


def analyser(delay=0.0):
    an = v2_web.V2Analyzer(Path("."), threads=1, hash_mb=16)
    an._ev = SlowEvaluator(delay)
    an._opponent = lambda *a, **k: ScriptedModel({})
    return an


KW = dict(pgn=None, player=None, opp_elo=1500, my_elo=1500, tc=None, depth="fast", opp_clock=None, my_clock=None)


def wait_idle(an, timeout=10.0):
    end = time.time() + timeout
    while an.pending() and time.time() < end:
        time.sleep(0.01)


class TestPrefetch(unittest.TestCase):
    def test_prefetched_answer_is_instant_and_identical(self) -> None:
        board = chess.Board()
        board.push_uci("e2e4")
        cold = analyser().analyse(board, **KW)
        an = analyser(delay=0.2)
        self.assertEqual(an.prefetch([(board, KW, 0)]), 1)
        wait_idle(an)
        t = time.time()
        warm = an.analyse(board, **KW)
        self.assertLess(time.time() - t, 0.1)
        self.assertTrue(warm["from_cache"])
        self.assertFalse(cold["from_cache"])
        for k in ("move", "san", "candidates", "risk_prob"):
            self.assertEqual(warm[k], cold[k])
        an.close()

    def test_real_request_stops_a_background_guess(self) -> None:
        an = analyser(delay=1.5)
        guess = chess.Board()
        guess.push_uci("d2d4")
        an.prefetch([(guess, KW, 0)])
        time.sleep(0.2)                                  # the guess is now searching
        real = chess.Board()
        real.push_uci("e2e4")
        t = time.time()
        an.analyse(real, **KW)
        self.assertLess(time.time() - t, 2.9)            # did not wait for the guess to finish first
        self.assertGreaterEqual(an._ev.cancelled, 1)
        wait_idle(an)                                    # the guess is resumed afterwards
        self.assertIsNotNone(an.cached(guess, **KW))
        an.close()

    def test_request_for_the_running_guess_waits_for_it(self) -> None:
        an = analyser(delay=0.5)
        board = chess.Board()
        board.push_uci("e2e4")
        an.prefetch([(board, KW, 0)])
        time.sleep(0.1)
        r = an.analyse(board, **KW)
        self.assertTrue(r["from_cache"])
        self.assertEqual(an._ev.cancelled, 0)
        self.assertEqual(an._ev.roots_done.count(board.fen()), 1)   # searched once, not twice
        an.close()

    def test_expand_queues_positions_after_likely_replies(self) -> None:
        an = analyser()
        board = chess.Board()
        board.push_uci("e2e4")                          # the opponent (black) is to move
        an._opponent = lambda *a, **k: ScriptedModel({board.epd(): {"e7e5": 0.6, "c7c5": 0.3, "e7e6": 0.1}})
        an.prefetch([(board, KW, 2)])
        wait_idle(an)
        for reply in ("e7e5", "c7c5"):
            b = board.copy(); b.push_uci(reply)
            self.assertIsNotNone(an.cached(b, **KW), reply)
        b = board.copy(); b.push_uci("e7e6")
        self.assertIsNone(an.cached(b, **KW))
        an.close()

    def test_new_prefetch_drops_stale_guesses(self) -> None:
        an = analyser(delay=0.3)
        a, b = chess.Board(), chess.Board()
        a.push_uci("e2e4"); b.push_uci("d2d4")
        an.prefetch([(a, KW, 0)])
        time.sleep(0.05)
        an.prefetch([(b, KW, 0)])                      # the position changed: the first guess is not wanted now
        wait_idle(an)
        self.assertIsNone(an.cached(a, **KW))
        self.assertIsNotNone(an.cached(b, **KW))
        an.close()


if __name__ == "__main__":
    unittest.main()
