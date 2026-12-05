"""Tests for difficulty, weakness report, clock awareness and elite mode. No Stockfish/Maia needed."""

import argparse
import io
import sys
from pathlib import Path

import chess
import chess.pgn
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _v2path  # noqa: E402,F401
from clock import (BUCKETS, ClockAdjustedOpponent, bucket, calibrate, load_multipliers,  # noqa: E402
                   parse_time_control, ply_clocks)
from difficulty import DifficultyConfig, only_move_streak, position_difficulty, structural_parts  # noqa: E402
from friction_v2 import Settings                                                    # noqa: E402
from friction_v3 import (FrictionEngineV3, V3Settings, add_v3_args, apply_elite,    # noqa: E402
                         prepare_elite, v3_settings)
from opponent_model import UniformPolicy                                            # noqa: E402
from sf_eval import Line, win_prob                                                  # noqa: E402
import weakness_report as wr                                                        # noqa: E402


def L(uci, cp, pv=()):
    return Line(chess.Move.from_uci(uci), cp, tuple(pv))


class Scripted:
    """analyse() from a {epd: [(uci, cp, pv)]} table, falling back to a default; value() from a function."""
    def __init__(self, table=None, default=None, value=lambda b: 0):
        self.table, self.default, self.valf, self.calls = table or {}, default, value, 0

    def analyse(self, board, multipv, depth):
        rows = self.table.get(board.epd(), self.default)
        if rows is None:
            rows = [(m.uci(), -10 * i, ()) for i, m in enumerate(board.legal_moves)]
        return [L(u, cp, pv) for u, cp, pv in rows][:multipv]

    def value(self, board, depth):
        return self.valf(board)


# ---------------------------------------------------------------- difficulty
def test_structural_parts_narrow_vs_wide():
    cfg = DifficultyConfig(multipv=4)
    only = [L("e2e4", 300), L("d2d4", -300), L("a2a3", -400), L("h2h3", -500)]
    wide = [L("e2e4", 30), L("d2d4", 28), L("a2a3", 25), L("h2h3", 20)]
    n1, g1, nar1, sh1 = structural_parts(only, cfg)
    n2, g2, nar2, sh2 = structural_parts(wide, cfg)
    assert n1 == 1 and nar1 == 1.0 and sh1 == 1.0 and g1 > 0.3
    assert n2 == 4 and nar2 == 0.0 and sh2 < 0.05
    assert structural_parts([L("e2e4", 0)], cfg) == (1, 0.0, 0.0, 0.0)      # forced move is not "hard"


def test_only_move_streak_follows_pv_and_caps():
    cfg = DifficultyConfig(streak_max=3)
    b = chess.Board()
    # opponent (white here) has an only move at every node; pv = e4 e5 Nf3 Nc6 Bb5 a6
    pv = ("e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6")
    b2 = b.copy(); [b2.push_uci(u) for u in pv[:2]]
    b3 = b2.copy(); [b3.push_uci(u) for u in pv[2:4]]
    table = {b2.epd(): [("g1f3", 200, pv[2:]), ("a2a3", -300, ())],
             b3.epd(): [("f1b5", 200, pv[4:]), ("a2a3", -300, ())]}
    ev = Scripted(table)
    first = [L("e2e4", 200, pv), L("a2a3", -300)]
    assert only_move_streak(ev, b, first, cfg, 12) == 3
    assert only_move_streak(ev, b, first, DifficultyConfig(streak_max=2), 12) == 2
    flat = [L("e2e4", 20, pv), L("d2d4", 15)]
    assert only_move_streak(ev, b, flat, cfg, 12) == 0


def test_position_difficulty_combines_structure_and_model():
    ev = Scripted({chess.Board().epd(): [("e2e4", 300, ()), ("d2d4", -300, ()), ("a2a3", -400, ())]})
    hard = position_difficulty(ev, chess.Board(), err_mass=0.8, cfg=DifficultyConfig(), depth=12)
    easy = position_difficulty(Scripted(default=[("e2e4", 10, ()), ("d2d4", 9, ()), ("c2c4", 8, ())]),
                               chess.Board(), err_mass=0.0, cfg=DifficultyConfig(), depth=12)
    assert hard.combined > easy.combined and hard.n_near == 1 and easy.n_near == 3
    assert 0 <= easy.combined <= hard.combined <= 1


def sound_two_move_ev():
    """Root: e4 and d4 both sound. After e4 the opponent has an only move; after d4 many fine moves."""
    root = chess.Board(); e4 = root.copy(); e4.push_uci("e2e4"); d4 = root.copy(); d4.push_uci("d2d4")
    return Scripted({root.epd(): [("e2e4", 20, ()), ("d2d4", 20, ())],
                     e4.epd(): [("e7e5", 200, ()), ("a7a6", -300, ()), ("h7h6", -300, ())],
                     d4.epd(): [("d7d5", 20, ()), ("g8f6", 19, ()), ("e7e6", 18, ())]})


def test_difficulty_weight_zero_changes_nothing_but_reports():
    ev = sound_two_move_ev()
    plain = FrictionEngineV3(ev, UniformPolicy(), Settings()).choose(chess.Board())
    rep = FrictionEngineV3(ev, UniformPolicy(), V3Settings(), difficulty=DifficultyConfig()).choose(chess.Board())
    assert rep.san == plain.san and [c.score for c in rep.candidates] == [c.score for c in plain.candidates]
    assert set(rep.difficulty) == {"e2e4", "d2d4"} and rep.difficulty["e2e4"]["bonus"] == 0


def test_difficulty_weight_prefers_harder_position_but_not_unsound():
    ev = sound_two_move_ev()
    d = FrictionEngineV3(ev, UniformPolicy(), V3Settings(difficulty_weight=0.5)).choose(chess.Board())
    assert d.san == "e4" and d.difficulty["e2e4"]["combined"] > d.difficulty["d2d4"]["combined"]
    # an unsound hard move is never picked
    root = chess.Board(); e4 = root.copy(); e4.push_uci("e2e4")
    ev2 = Scripted({root.epd(): [("d2d4", 20, ()), ("e2e4", -200, ())], e4.epd(): [("e7e5", 200, ()), ("a7a6", -300, ())]})
    d2 = FrictionEngineV3(ev2, UniformPolicy(), V3Settings(difficulty_weight=5.0)).choose(chess.Board())
    assert d2.san == "d4" and "e2e4" not in d2.difficulty


# ---------------------------------------------------------------- clock
PGN_CLK = '''[White "P"]
[Black "Q"]
[TimeControl "60+1"]

1. e4 {[%clk 0:00:58]} e5 {[%clk 0:00:57]} 2. Nf3 {[%clk 0:00:08]} Nc6 {[%clk 0:00:50]} 3. Bb5 {[%clk 0:00:20]} *
'''


def test_clock_extraction_and_buckets():
    g = chess.pgn.read_game(io.StringIO(PGN_CLK))
    c = ply_clocks(g)
    assert parse_time_control("60+1") == (60.0, 1.0) and parse_time_control("-") == (None, 0.0)
    assert c[0] == 60.0 and c[1] == 60.0                      # first moves: base time, no increment yet
    assert c[2] == 58 + 1 and c[3] == 57 + 1                  # previous reading + increment
    assert c[4] == 8 + 1
    assert [bucket(x) for x in (None, 5, 10, 29, 30, 200)] == [None, "<10s", "10-30s", "10-30s", ">=30s", ">=30s"]
    nog = chess.pgn.read_game(io.StringIO('[White "P"]\n[Black "Q"]\n\n1. e4 e5 *\n'))
    assert ply_clocks(nog) == [None, None]


def rows_for(n, rates):
    out = []
    for b, r in zip(BUCKETS, rates):
        k = int(n * r)
        out += [{"bucket": b, "loss": 0.2}] * k + [{"bucket": b, "loss": 0.0}] * (n - k)
    return out


def test_calibration_multipliers_and_shrinkage(tmp_path):
    cal = calibrate(rows_for(100, (0.4, 0.2, 0.1)))
    m = {b: v["multiplier"] for b, v in cal["buckets"].items()}
    assert m["<10s"] > 1 > m[">=30s"] and m["<10s"] > m["10-30s"] > m[">=30s"]
    assert m["<10s"] < 0.4 / cal["overall_error_rate"]           # shrunk towards 1
    small = calibrate(rows_for(100, (0.2, 0.2, 0.2)) + [{"bucket": "<10s", "loss": 0.3}] * 0)
    assert all(abs(v["multiplier"] - 1) < 1e-6 for v in small["buckets"].values())
    tiny = calibrate(rows_for(100, (0.2, 0.2, 0.2))[:100] + [{"bucket": "<10s", "loss": 0.5}] * 5)
    assert not tiny["buckets"]["<10s"]["reliable"] or tiny["buckets"]["<10s"]["n"] >= 30
    f = tmp_path / "w.json"; import json; f.write_text(json.dumps({"clock_calibration": cal}))
    assert load_multipliers(f) == m
    assert calibrate([{"bucket": None, "loss": 0.3}])["buckets"] == {}
    with pytest.raises(ValueError):
        f.write_text(json.dumps({"clock_calibration": calibrate([])})); load_multipliers(f)


def test_clock_adjusted_opponent_scales_only_error_moves():
    b = chess.Board()
    ev = Scripted({b.epd(): [("e2e4", 30, ()), ("d2d4", 28, ()), ("a2a3", -400, ())]})
    base = UniformPolicy()
    p0 = base.predict(b)
    tight = ClockAdjustedOpponent(base, ev, {"<10s": 3.0, "10-30s": 1.0, ">=30s": 0.5}, 5, multipv=3)
    calm = ClockAdjustedOpponent(base, ev, {"<10s": 3.0, "10-30s": 1.0, ">=30s": 0.5}, 120, multipv=3)
    mid = ClockAdjustedOpponent(base, ev, {"<10s": 3.0, "10-30s": 1.0, ">=30s": 0.5}, 20, multipv=3)
    pt, pc, pm = tight.predict(b), calm.predict(b), mid.predict(b)
    assert pm == p0 and tight.bucket == "<10s"
    assert pytest.approx(sum(pt.values())) == 1 and pytest.approx(sum(pc.values())) == 1
    err = lambda p: sum(v for m, v in p.items() if m.uci() not in ("e2e4", "d2d4"))   # moves outside the near-best set
    assert err(pt) > err(p0) > err(pc)
    # ratio between two near-best moves is unchanged
    assert pt[chess.Move.from_uci("e2e4")] / pt[chess.Move.from_uci("d2d4")] == pytest.approx(1.0)


# ---------------------------------------------------------------- weakness report
GAME = '''[White "P"]
[Black "Q"]
[Opening "Italian Game: Two Knights"]
[TimeControl "60+0"]

1. e4 {[%clk 0:00:59]} e5 {[%clk 0:00:59]} 2. Nf3 {[%clk 0:00:09]} Nc6 {[%clk 0:00:58]} 3. Bc4 {[%clk 0:00:08]} Nf6 {[%clk 0:00:57]} 4. Bxf7+ {[%clk 0:00:05]} Kxf7 *
'''


def static(board):
    vals = {chess.PAWN: 100, chess.KNIGHT: 300, chess.BISHOP: 300, chess.ROOK: 500, chess.QUEEN: 900}
    return sum(vals.get(p.piece_type, 0) * (1 if p.color == board.turn else -1) for p in board.piece_map().values())


def fake_value(board):
    """Material for the side to move after the best single capture (so a hanging piece is seen)."""
    best = static(board)
    for m in board.legal_moves:
        if board.is_capture(m):
            c = board.copy(); c.push(m); best = max(best, -static(c))
    return best


def test_weakness_rows_groups_and_clock_buckets():
    g = chess.pgn.read_game(io.StringIO(GAME))
    rows, done = wr.analyse_games(Scripted(value=fake_value), [g], [chess.WHITE], depth=8, max_plies=80,
                                  max_eval=500, deadline=None, log=lambda *_: None)
    assert done == 1 and all(r["colour"] == "White" for r in rows)
    worst = max(rows, key=lambda r: r["loss"])
    assert worst["san"] == "Bxf7+" and worst["loss"] > 0.15          # gave up a bishop for a pawn
    assert next(r for r in rows if r["san"] == "Bxf7+")["bucket"] == "<10s"
    assert next(r for r in rows if r["san"] == "e4")["bucket"] == ">=30s"
    assert rows[0]["opening"] == "Italian Game"
    rep = wr.build_report(rows * 5, min_n=1, games_done=1, games_total=1)
    assert rep["sections"]["time left"][0]["group"] == "<10s"      # leak ranked first by total loss
    assert rep["clock_calibration"]["moves_with_clock"] == len(rows) * 5
    assert rep["worst_moves"][0]["san"] == "Bxf7+"
    text = wr.format_report("P", rep)
    assert "Weakness report for P" in text and "time left" in text and "Italian Game" in text


def test_weakness_skips_decided_positions_and_respects_deadline():
    g = chess.pgn.read_game(io.StringIO(GAME))
    rows, _ = wr.analyse_games(Scripted(value=lambda b: 900), [g], [chess.WHITE], 8, 80, 500, None, log=lambda *_: None)
    assert rows == []
    rows, done = wr.analyse_games(Scripted(value=fake_value), [g, g], [chess.WHITE] * 2, 8, 80, 500, deadline=1.0,
                                  log=lambda *_: None)
    assert done == 0 and rows == []                                # deadline already passed
    nog = chess.pgn.read_game(io.StringIO('[White "P"]\n[Black "Q"]\n\n1. e4 e5 *\n'))
    rows, _ = wr.analyse_games(Scripted(value=fake_value), [nog], [chess.WHITE], 8, 80, 500, None, log=lambda *_: None)
    assert rows and all(r["bucket"] is None for r in rows)
    assert "no %clk" in wr.format_report("P", wr.build_report(rows, 1, 1, 1))


# ---------------------------------------------------------------- elite mode
def parse(argv):
    from friction_v2 import add_common_args
    ap = argparse.ArgumentParser(); add_common_args(ap); add_v3_args(ap)
    return ap.parse_args(["--player", "X"] + argv)


def test_default_settings_unchanged_and_elite_preset():
    s = v3_settings(parse([]))
    assert vars(s) == {**vars(Settings()), "difficulty_weight": 0.0}
    e = v3_settings(parse(["--elite"]))
    assert (e.cap_cp, e.cap_wp, e.root_depth, e.reply_depth, e.root_multipv, e.plies) == (30, 0.018, 22, 16, 12, 1)
    assert v3_settings(parse(["--elite", "--elite-plies", "2"])).plies == 2


def test_explicit_flags_beat_elite_preset():
    e = v3_settings(parse(["--elite", "--cap-cp", "20", "--root-depth", "24"]))
    assert e.cap_cp == 20 and e.root_depth == 24 and e.root_multipv == 12
    assert apply_elite(Settings(plies=2), 1).plies == 2


def test_elite_base_checkpoint_rules(tmp_path):
    ck = tmp_path / "elite.pt"; ck.write_bytes(b"x")
    a = parse(["--elite", "--elite-base", str(ck)]); prepare_elite(a, log=lambda *_: None)
    assert a.checkpoint == str(ck) and a.opp_elo == 2400
    a = parse(["--elite", "--elite-base", str(ck), "--checkpoint", "mine.pt", "--opp-elo", "2600"]); prepare_elite(a, log=lambda *_: None)
    assert a.checkpoint == "mine.pt" and a.opp_elo == 2600
    msgs = []
    a = parse(["--elite", "--elite-base", str(tmp_path / "nope.pt")]); prepare_elite(a, log=msgs.append)
    assert a.checkpoint is None and any("not found" in m for m in msgs)
    a = parse(["--elite-base", str(ck)]); prepare_elite(a, log=lambda *_: None)
    assert a.checkpoint is None                                  # no --elite: nothing changes
