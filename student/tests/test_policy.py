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


def test_line_search_v4_runs_and_stays_sound(tmp_path):
    """v4 looks two opponent decisions deep; its pick must still be a sound move and the WDL leaf must be a distribution."""
    p, _ = _save(tmp_path, src=True)
    sys.path.insert(0, str(ROOT / "v2"))
    sys.path.insert(0, str(ROOT / "v2" / "tests"))
    sys.path.insert(0, str(ROOT / "v4"))
    from friction_v4 import LineSearchEngine, SettingsV4
    from test_friction_v2 import ScriptedEvaluator
    pol = StudentPolicy(p, opp_elo=2400, my_elo=2300, tc="180+0", device="cpu")
    board = chess.Board()
    for u in "e2e4 e7e5 g1f3 b8c6".split():
        board.push_uci(u)
    eng = LineSearchEngine(ScriptedEvaluator(), pol, SettingsV4(root_multipv=3, inner_multipv=2, max_replies=3))
    d = eng.choose(board)
    assert d.move in board.legal_moves and eng.nodes > 1
    chosen = [c for c in d.candidates if c.uci == d.move.uci()][0]
    assert chosen.sound
    w, dr, l = pol.wdl(board)
    assert abs(w + dr + l - 1) < 1e-5


def test_friction_tests_run_and_write_reports(tmp_path):
    """Both tests end to end on a tiny made-up player (random bot, shallow Stockfish), then the combined report."""
    import shutil, subprocess
    import chess.pgn, random
    sf = shutil.which("stockfish") or ("/usr/games/stockfish" if Path("/usr/games/stockfish").exists() else None)
    if not sf:
        import pytest
        pytest.skip("no stockfish")
    p, _ = _save(tmp_path, src=True)
    rng = random.Random(1)
    games = []
    for i in range(8):
        g, b = chess.pgn.Game(), chess.Board()
        me_w = i % 2 == 0
        g.headers.update({"White": "Tester" if me_w else f"o{i}", "Black": f"o{i}" if me_w else "Tester", "WhiteElo": "1500",
                          "BlackElo": "1600", "TimeControl": "180+2", "UTCDate": f"2026.11.{i + 1:02d}", "Site": f"g{i}"})
        node, left = g, [180, 180]
        for k in range(30):
            ms = list(b.legal_moves)
            if not ms:
                break
            m = rng.choice(ms); node = node.add_variation(m); b.push(m)
            left[k % 2] = max(1, left[k % 2] - rng.randint(0, 6) + 2); node.set_clock(left[k % 2])
        games.append(str(g))
    pgn = tmp_path / "t.pgn"; pgn.write_text("\n\n".join(games) + "\n")
    common = ["--pgn", str(pgn), "--player", "Tester", "--student", str(p), "--engine", sf, "--threads", "1",
              "--root-depth", "5", "--reply-depth", "3", "--judge-depth", "4", "--out", str(tmp_path / "o")]
    run = lambda *x: subprocess.run([sys.executable, "-m", "student.friction_tests", *x], cwd=ROOT, capture_output=True,
                                    text=True, timeout=600)
    r1 = run("replay", *common, "--positions", "8")
    r2 = run("match", *common, "--openings", "2", "--max-plies", "16", "--fake-bot")
    assert r1.returncode == 0 and r2.returncode == 0, r1.stderr[-2000:] + r2.stderr[-2000:]
    r3 = run("report", "--out", str(tmp_path / "o"))
    assert r3.returncode == 0, r3.stderr[-2000:]
    for t in ("replay", "match"):
        h = (tmp_path / "o" / t / "report.html").read_text()
        assert "What the numbers mean" in h and "Accuracy" in h
    assert "Every move of every game" in (tmp_path / "o" / "match" / "report.md").read_text()
