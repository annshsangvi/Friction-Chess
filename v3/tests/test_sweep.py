"""Sweep tests: no Stockfish or Maia weights needed.  Run from the v3 folder:  python -m pytest tests -q"""

import sys
from pathlib import Path

import chess

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _v2path  # noqa: E402,F401
from sweep_v3 import build_grid, cap_wp_for, format_table, load_state, recommend, summarise_setting, sweep  # noqa: E402
from friction_v2 import FrictionEngine, Settings  # noqa: E402
from opponent_model import UniformPolicy  # noqa: E402
from sf_eval import Line  # noqa: E402


class Pos:
    def __init__(self, fen): self.fen = fen


class Scripted:
    calls = 0

    def analyse(self, board, multipv, depth):
        moves = list(board.legal_moves)[:multipv]
        return [Line(m, -10 * i) for i, m in enumerate(moves)]

    def value(self, board, depth):
        return 0


def check(board, d):
    return {"loss_cp": 0, "loss_wp": 0.0, "deviates": d.move.uci() != d.candidates[0].uci,
            "second_search": False, "best_cp": 0, "chosen_cp": 0, "sf_best_deep": d.best_san, "shallow": False}


def test_grid_and_caps():
    g = build_grid([0, 1], [1, 2], [30, 50])
    assert len(g) == 8 and g[0][0] == "w=0 p=1 cap=30 mv=8"
    g2 = build_grid([1], [1, 2], [50], [8, 12])
    assert [l for l, _ in g2] == ["w=1 p=1 cap=50 mv=8", "w=1 p=2 cap=50 mv=8",
                                   "w=1 p=1 cap=50 mv=12", "w=1 p=2 cap=50 mv=12"]
    assert g2[2][1].root_multipv == 12 and g2[1][1].plies == 2
    assert cap_wp_for(50) == 0.03 and g[0][1].cap_wp == cap_wp_for(30)


def test_sweep_runs_and_resumes(tmp_path):
    path = tmp_path / "s.json"
    grid = build_grid([0, 1], [1], [50])
    pos = [Pos(chess.STARTING_FEN)] * 3
    state = load_state(path, {"a": 1})
    made = []
    def mk(s):
        made.append(s.friction_weight); return FrictionEngine(Scripted(), UniformPolicy(), s)
    sweep(grid, pos, mk, check, 3, 600, state, path, log=lambda *_: None)
    assert made == [0.0, 1.0] and path.is_file()
    # resume: a new run with the first setting removed from disk only redoes that one
    state = load_state(path, {"a": 1}); del state["done"]["w=0 p=1 cap=50 mv=8"]
    made.clear()
    sweep(grid, pos, mk, check, 3, 600, state, path, log=lambda *_: None)
    assert made == [0.0]
    assert load_state(path, {"a": 2})["done"] == {}          # different options: fresh file


def test_table_and_recommendation():
    grid = build_grid([0, 1, 2], [1], [50]); st = dict(grid)
    base = {"avg_loss": 0.1, "worst_loss": 1.0, "share_over_3": 0.0, "deviates": 0.2, "gain_sf": 4.0, "edge": 0.5,
            "blunder_chosen": 8.0, "blunder_sf": 7.0, "secs_per_move": 5.0}
    res = {"w=0 p=1 cap=50 mv=8": {**base, "gain_chosen": 4.0, "edge": 0.0},
           "w=1 p=1 cap=50 mv=8": {**base, "gain_chosen": 5.0, "edge": 0.8},
           "w=2 p=1 cap=50 mv=8": {**base, "gain_chosen": 6.0, "edge": 2.0, "worst_loss": 3.5}}   # over the 3% cap
    assert recommend(res, st) == "w=1 p=1 cap=50 mv=8"
    t = format_table(res, st)
    assert "model-predicted" in t and "Recommended: w=1 p=1 cap=50 mv=8" in t
    assert recommend({k: {**v, "worst_loss": 9} for k, v in res.items()}, st) is None


def test_summarise_setting():
    ev = Scripted(); eng = FrictionEngine(ev, UniformPolicy(), Settings())
    rows, sk = [], 0
    from benchmark_v3 import run_positions
    rows, sk = run_positions([Pos(chess.STARTING_FEN)] * 2, eng.choose, check, 2, 600, progress=False)
    s = summarise_setting(rows, sk)
    assert s["positions"] == 2 and "gain_chosen" in s and s["worst_loss"] == 0.0


def test_recommend_ranks_by_edge_not_gain():
    st = dict(build_grid([1], [1, 2], [50])); a, b = "w=1 p=1 cap=50 mv=8", "w=1 p=2 cap=50 mv=8"
    base = {"avg_loss": 0.1, "worst_loss": 1.0, "gain_sf": 0, "blunder_chosen": 0, "blunder_sf": 0}
    res = {a: {**base, "gain_chosen": 4.8, "edge": 0.55}, b: {**base, "gain_chosen": 6.9, "edge": 0.15}}
    assert recommend(res, st) == a


def test_select_positions_fixed_and_skips_lost():
    from sweep_v3 import select_positions
    lost = "7k/8/8/8/8/8/5q2/K7 w - - 0 1"
    fens = [lost, chess.STARTING_FEN, chess.STARTING_FEN]
    an = lambda b, mv, d: [Line(next(iter(b.legal_moves)), -900 if b.fen() == lost else 0)]
    got = select_positions([Pos(f) for f in fens], an, 18, 8, 2, 600)
    assert [p.fen for p in got] == [chess.STARTING_FEN] * 2
