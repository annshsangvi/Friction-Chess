"""The engine-side student wrapper must feed the model exactly what training fed it."""
import sys
from pathlib import Path

import chess
import numpy as np
import torch

from student import encode
from student.model import make
from student.policy import StudentPolicy
from student.tests.test_ab import random_game

ROOT = Path(__file__).resolve().parents[2]


def _save(tmp_path, preset="toyv2", **kw):
    torch.manual_seed(0)
    net = make(preset, **kw)
    p = tmp_path / "m.pt"
    torch.save({"model": net.state_dict(), "preset": preset, "kw": kw}, p)
    return p, net.eval()


def test_inputs_match_training_and_probs_match_model(tmp_path):
    p, net = _save(tmp_path, src=True)
    g = random_game("t", np.random.default_rng(4))
    g["src"] = "otb"
    arr = encode.game_arrays(g)
    base, inc = encode.parse_tc(g["tc"])
    ucis, clk = g["m"].split(), g["clk"]
    pol = StudentPolicy(p, tc=g["tc"], src="otb", device="cpu")
    checked = 0
    for r in range(len(arr["ply"])):
        k = int(arr["ply"][r])
        if k < 4:
            continue
        board = chess.Board()
        for u in ucis[:k]:
            board.push_uci(u)
        me, opp = (g["w"], g["b"]) if board.turn == chess.WHITE else (g["b"], g["w"])
        pol.opp_elo, pol.my_elo = me, opp                       # the mover is "the opponent" for the policy
        c = lambda j: base if j < 0 else clk[j]
        pol.set_clocks(opp_clock=c(k - 2), my_clock=c(k - 1), opp_last_think=c(k - 4) - c(k - 2) + inc)
        hist, gl, gx = pol._inputs(board)
        assert np.array_equal(hist, arr["boards"][r])
        assert np.allclose(gl, arr["glob"][r], atol=1e-6)
        assert np.allclose(gx, arr["glob_x"][r], atol=1e-6)
        dist = pol.predict(board)
        with torch.no_grad():
            logits = net(torch.from_numpy(arr["boards"][r:r + 1]), torch.from_numpy(arr["glob"][r:r + 1]),
                         torch.from_numpy(arr["glob_x"][r:r + 1]))[0][0]
        n = arr["nlegal"][r]
        legal_abs = arr["legal"][r][:n].astype(np.int64)
        legal_mv = encode.orient_legal(arr["legal"][r:r + 1], arr["mover_white"][r:r + 1])[0][:n]
        ref = torch.softmax(logits[torch.from_numpy(legal_mv.astype(np.int64))], 0).numpy()
        mine = np.array([dist[chess.Move.from_uci(encode.MOVES[i])] for i in legal_abs])
        assert np.allclose(mine, ref, atol=1e-5)
        checked += 1
        if checked >= 6:
            break
    assert checked >= 3


def test_engine_runs_with_student(tmp_path):
    p, _ = _save(tmp_path, src=True)
    sys.path.insert(0, str(ROOT / "v2"))
    sys.path.insert(0, str(ROOT / "v2" / "tests"))
    from friction_v2 import FrictionEngine, Settings
    from test_friction_v2 import ScriptedEvaluator
    pol = StudentPolicy(p, opp_elo=1800, my_elo=1700, tc="180+2", device="cpu")
    pol.set_clocks(opp_clock=150, my_clock=160, opp_last_think=3)
    board = chess.Board()
    for u in "e2e4 e7e5 g1f3 b8c6".split():
        board.push_uci(u)
    d = FrictionEngine(ScriptedEvaluator(), pol, Settings(root_multipv=3)).choose(board)
    assert d.move in board.legal_moves and pol.calls > 0
    dist = pol.predict(chess.Board("8/8/8/8/8/5k2/8/4K2R w K - 0 1"))       # bare FEN works too
    assert abs(sum(dist.values()) - 1) < 1e-5
