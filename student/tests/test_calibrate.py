"""Calibration (rating offset + temperature) and the engine test's confidence intervals, with fake models."""
import io, sys
from pathlib import Path

import chess, chess.pgn
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from student import calibrate_player as cp, engine_compare as ec


class FakeModel:
    """Puts probability on the real move that peaks when the rating fed in = true_rating, softened by T_true."""

    def __init__(self, games, true_offset=500, sharp=6.0):
        self.real = {}
        for g in games:
            b = chess.Board()
            for m in g["moves"]:
                self.real[b.fen()] = m
                b.push(m)
        self.true_offset, self.sharp, self.ctx, self.cache = true_offset, sharp, None, {}

    def predict(self, board):
        legal = list(board.legal_moves)
        err = abs(self.ctx.w - (self.g_w + self.true_offset)) / 400
        q = 0.25 * np.exp(-err)                      # prob on the real move, best at the true offset
        real = self.real.get(board.fen())
        wrong = next(m for m in legal if m != real)  # overconfident: 0.7 on a move the player does not play
        rest = (1 - q - 0.7) / max(len(legal) - 2, 1)
        return ec._norm({m: q if m == real else 0.7 if m == wrong else rest for m in legal})


def mk_games(n=12):
    out = []
    for i in range(n):
        b, moves = chess.Board(), []
        rng = np.random.default_rng(i)
        while len(moves) < 40 and not b.is_game_over():
            m = list(b.legal_moves)[rng.integers(0, b.legal_moves.count())]
            moves.append(m); b.push(m)
        out.append(dict(moves=moves, clocks=[60.0] * len(moves), w=400, b=420, tc="60+0", color=chess.WHITE,
                        id=f"g{i}", date=f"2026-11-{i + 1:02d}"))
    return out


def test_offset_and_temperature_fit_and_split():
    games = mk_games()
    fit, test = cp.split_games(games, "2026-11-10")
    assert len(fit) == 9 and len(test) == 3 and all(g["date"] >= "2026-11-10" for g in test)
    m = FakeModel(games); m.g_w = 400
    res = cp.calibrate({"student": m}, games, "P", "2026-11-10", 60, 40, -400, 1200, 400, 0, log=lambda *_: None)
    r = res["models"]["student"]
    assert r["offset"] == 500
    assert r["temperature"] > 1.0                      # fake model is overconfident
    assert r["test_calibrated"]["logloss"] < r["test_raw"]["logloss"]


def test_temper_and_ci():
    d = {"a": 0.9, "b": 0.1}
    t = ec._temper(d, 2.0)
    assert abs(sum(t.values()) - 1) < 1e-9 and t["a"] < 0.9 and ec._temper(d, 1.0) is d
    rows = [dict(same_pick=i % 3 != 0, friction_lost=0.0 if i % 3 else 0.02, allie_pick_gain=0.05) for i in range(60)]
    s = ec.bootstrap_ci(rows, ec._same)
    assert s[0] < 66.7 < s[1]
    assert abs(ec._kept(rows) - (100 * (1 - 20 * 0.02 / (60 * 0.05)))) < 1e-9


def test_load_games_reads_dates(tmp_path):
    g = chess.pgn.Game()
    g.headers.update({"White": "Me", "Black": "You", "WhiteElo": "2900", "BlackElo": "2850", "TimeControl": "60",
                      "UTCDate": "2026.12.03"})
    node, b = g, chess.Board()
    for _ in range(16):
        m = list(b.legal_moves)[0]; node = node.add_variation(m); b.push(m)
    f = tmp_path / "x.pgn"; f.write_text(str(g) + "\n")
    out = cp.load_games(f, "me")
    assert len(out) == 1 and out[0]["date"] == "2026-12-03" and out[0]["color"] == chess.WHITE
