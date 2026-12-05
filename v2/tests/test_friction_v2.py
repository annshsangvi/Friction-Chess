"""Plumbing tests with a scripted evaluator (no Stockfish or Maia weights needed).

Run from the v2 folder:  python -m pytest tests -q
"""

import sys
from pathlib import Path

import chess
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from friction_v2 import FrictionEngine, Settings          # noqa: E402
from opponent_model import PersonalBook, UniformPolicy     # noqa: E402
from sf_eval import Line, win_prob                         # noqa: E402


class ScriptedEvaluator:
    """values: epd -> cp for side to move (default 0). roots: epd -> [(uci, cp)]."""

    def __init__(self, values=None, roots=None):
        self.values, self.roots, self.calls = values or {}, roots or {}, 0

    def analyse(self, board, multipv, depth):
        self.calls += 1
        if board.epd() in self.roots:
            lines = [Line(chess.Move.from_uci(u), cp) for u, cp in self.roots[board.epd()]]
        else:
            lines = []
            for m in board.legal_moves:
                b = board.copy(); b.push(m)
                lines.append(Line(m, -self.value(b, depth)))
        lines.sort(key=lambda l: l.cp, reverse=True)
        return lines[:multipv]

    def value(self, board, depth):
        self.calls += 1
        return self.values.get(board.epd(), 0)


class ScriptedModel:
    def __init__(self, table):
        self.table = table  # epd -> {uci: prob}

    def predict(self, board):
        d = self.table.get(board.epd())
        if d is None:
            return UniformPolicy().predict(board)
        return {chess.Move.from_uci(u): p for u, p in d.items()}


def after(*ucis, fen=chess.STARTING_FEN):
    b = chess.Board(fen)
    for u in ucis:
        b.push_uci(u)
    return b


START = chess.Board().epd()


def trap_setup(d4_cp=0):
    # e4 and d4 equal for Stockfish; after e4 the opponent is predicted to blunder with f6.
    roots = {START: [("e2e4", 0), ("d2d4", d4_cp), ("g1f3", -120)]}
    values = {after("e2e4", "f7f6").epd(): 300}   # we (White) are to move, +300
    model = ScriptedModel({after("e2e4").epd(): {"f7f6": 0.7, "e7e5": 0.3},
                           after("d2d4").epd(): {"d7d5": 1.0}})
    return ScriptedEvaluator(values, roots), model


def test_prefers_line_where_model_predicts_blunder():
    ev, model = trap_setup()
    d = FrictionEngine(ev, model, Settings()).choose(chess.Board())
    assert d.san == "e4"
    e4 = next(c for c in d.candidates if c.san == "e4")
    assert e4.gain == pytest.approx(0.7 * (win_prob(300) - 0.5), abs=1e-3)
    assert e4.blunder_prob == pytest.approx(0.7)


def test_weight_zero_is_plain_stockfish():
    ev, model = trap_setup(d4_cp=10)
    d = FrictionEngine(ev, model, Settings(friction_weight=0)).choose(chess.Board())
    assert d.san == "d4"


def test_cap_blocks_unsound_moves_even_with_huge_gain():
    ev, model = trap_setup(d4_cp=0)
    ev.roots[START] = [("d2d4", 0), ("e2e4", -80)]   # e4 now loses 80cp
    d = FrictionEngine(ev, model, Settings(cap_cp=50)).choose(chess.Board())
    assert d.san == "d4"
    assert not next(c for c in d.candidates if c.san == "e4").sound


def test_unexamined_replies_assume_best_defence():
    ev, model = trap_setup()
    d = FrictionEngine(ev, model, Settings(reply_mass=0.5, max_replies=1)).choose(chess.Board())
    e4 = next(c for c in d.candidates if c.san == "e4")
    assert e4.replies and len(e4.replies) == 1
    assert e4.expected_wp == pytest.approx(0.7 * win_prob(300) + 0.3 * 0.5, abs=1e-3)


def test_two_ply_finds_delayed_trap():
    # After d4 d5 c4, the model says Black blunders with dxc4?? b3?? style; scripted +400.
    roots = {START: [("e2e4", 0), ("d2d4", 0)]}
    b_d4d5 = after("d2d4", "d7d5")
    roots[b_d4d5.epd()] = [("c2c4", 0), ("g1f3", 0)]
    values = {after("d2d4", "d7d5", "c2c4", "e7e5").epd(): 400}
    model = ScriptedModel({after("e2e4").epd(): {"e7e5": 1.0},
                           after("d2d4").epd(): {"d7d5": 1.0},
                           after("d2d4", "d7d5", "c2c4").epd(): {"e7e5": 0.6, "e7e6": 0.4},
                           after("d2d4", "d7d5", "g1f3").epd(): {"g8f6": 1.0}})
    ev = ScriptedEvaluator(values, roots)
    one = FrictionEngine(ev, model, Settings(plies=1)).choose(chess.Board())
    two = FrictionEngine(ev, model, Settings(plies=2)).choose(chess.Board())
    assert next(c for c in two.candidates if c.san == "d4").gain > 0.1
    assert next(c for c in one.candidates if c.san == "d4").gain == pytest.approx(0)
    assert two.san == "d4"


def test_personal_book_blends_counts_with_prior():
    b = chess.Board()
    book = PersonalBook(UniformPolicy(), prior_strength=4).add_many([(b.fen(), "g2g4")] * 4)
    d = book.predict(b)
    assert sum(d.values()) == pytest.approx(1)
    assert d[chess.Move.from_uci("g2g4")] == pytest.approx((4 + 4 / 20) / 8)


def test_loss_summary_separates_mate_scores():
    from benchmark_v2 import summarise_losses
    rows = [
        # missed a mate in a won position: huge "cp loss", ~0 win% loss
        {"best_cp": 9990, "chosen_cp": 2200, "loss_cp": 7790, "loss_wp": win_prob(9990) - win_prob(2200)},
        {"best_cp": 30, "chosen_cp": 10, "loss_cp": 20, "loss_wp": win_prob(30) - win_prob(10)},
        {"best_cp": 0, "chosen_cp": 0, "loss_cp": 0, "loss_wp": 0.0},
    ]
    s = summarise_losses(rows)
    assert s["mate_positions"] == 1 and s["mate_missed_still_winning"] == 1
    assert s["non_mate_positions"] == 2 and s["worst_loss_cp_non_mate"] == 20
    assert s["worst_loss_win_pct"] < 2
