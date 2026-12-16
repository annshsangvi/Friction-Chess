"""v3 tests: no Stockfish or Maia weights needed.  Run from the v3 folder:  python -m pytest tests -q"""

import io
import sys
from pathlib import Path

import chess
import chess.pgn
import chess.engine
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _v2path  # noqa: E402,F401
from benchmark_v3 import deep_check                                  # noqa: E402
from friction_v3 import FrictionEngineV3                             # noqa: E402
from friction_v2 import Settings                                     # noqa: E402
from opening_tree import OpeningTree, build_trees, summary           # noqa: E402
from opponent_model import UniformPolicy                            # noqa: E402
from pgn_data import PlayerGames                                     # noqa: E402
from sf_eval import Line                                             # noqa: E402


def game(sans, white="P", black="Q"):
    pgn = f'[White "{white}"]\n[Black "{black}"]\n\n{sans} *\n'
    return chess.pgn.read_game(io.StringIO(pgn))


def player_games(lines, color=chess.WHITE):
    gs = [game(s) for s in lines]
    return PlayerGames("P", gs, [color] * len(gs))


class Scripted:
    def __init__(self, roots):
        self.roots, self.calls = roots, 0

    def analyse(self, board, multipv, depth):
        return [Line(chess.Move.from_uci(u), cp) for u, cp in self.roots[board.epd()]][:multipv]

    def value(self, board, depth):
        return 0


E4_E5 = "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6"
E4_C5 = "1. e4 c5 2. Nf3 d6"
D4 = "1. d4 d5 2. c4 e6"


def tree():
    pg = player_games([E4_E5] * 4 + [E4_C5] * 3 + [D4])
    return OpeningTree.from_games(pg, chess.WHITE, min_visits=3)


def test_frequencies_and_book_status():
    t = tree()
    root = t.info(chess.Board())
    assert root.visits == 8 and root.in_book
    assert root.top_moves[0] == ("e2e4", pytest.approx(7 / 8))
    d4 = chess.Board(); d4.push_san("d4")
    assert t.info(d4).visits == 1 and not t.info(d4).in_book      # seen once: out of book at min_visits=3
    assert t.info(chess.Board("8/8/8/4k3/8/8/4K3/8 w - - 0 1")).familiarity == 0.0


def test_transposition_and_counters_ignored():
    t = OpeningTree.from_games(player_games(["1. Nf3 d5 2. d4 e6", "1. d4 d5 2. Nf3 e6", "1. d4 d5 2. Nf3 e6"]),
                               chess.WHITE, min_visits=2)
    b = chess.Board()
    for m in ("d4", "d5", "Nf3"):
        b.push_san(m)
    b.halfmove_clock, b.fullmove_number = 7, 40       # counters must not matter
    assert t.info(b).visits == 3


def test_earliest_exit_picks_first_move_leaving_book():
    t = tree()
    b = chess.Board(); b.push_san("e4"); b.push_san("e5")      # White to move, in book after e4 e5
    moves = [chess.Move.from_uci(u) for u in ("g1f3", "f1c4", "b1c3")]
    assert t.info_after(b, moves[0]).in_book
    # Nf3 is in book (4 games); Bc4 never seen -> first exit
    assert t.earliest_exit(b, moves) == moves[1]
    assert t.earliest_exit(b, moves[:1]) is None


def test_book_depth_and_exit_points():
    t = tree()
    assert sorted(t.book_plies(3))[-1] == 6          # e4 e5 Nf3 Nc6 Bb5 a6 all seen 4 times
    pts = t.exit_points()
    assert pts and sum(n for n, _, _ in pts) <= t.n_games
    s = summary(build_trees(player_games([E4_E5] * 4)), "P")
    assert "Repertoire of P" in s and "As White: 4 games" in s


def test_opening_term_reranks_sound_moves_only():
    start = chess.Board().epd()
    # e4 (known to opponent) and Nf3 equal; c4 unsound.
    ev = Scripted({start: [("e2e4", 0), ("g1f3", 0), ("c2c4", -200)]})
    pg = player_games(["1. e4 e5"] * 5, color=chess.BLACK)          # opponent (Black) knows e4 only
    trees = build_trees(pg, min_visits=3)
    off = FrictionEngineV3(ev, UniformPolicy(), Settings(), trees, opening_weight=0.0).choose(chess.Board())
    on = FrictionEngineV3(ev, UniformPolicy(), Settings(), trees, opening_weight=0.05).choose(chess.Board())
    assert on.san == "Nf3"                       # leaves their book
    assert on.opening[next(c.uci for c in on.candidates if c.san == "Nf3")]["in_book"] is False
    assert on.book_now["opponent_in_book"] and on.book_now["earliest_exit"] == "Nf3"
    c4 = next(c for c in on.candidates if c.san == "c4")
    assert not c4.sound and c4.uci not in on.opening                 # soundness filter untouched
    assert off.san in ("e4", "Nf3") and off.opening.get(
        next(c.uci for c in off.candidates if c.san == "e4"))["bonus"] == 0.0


def test_opening_term_cannot_override_soundness():
    start = chess.Board().epd()
    ev = Scripted({start: [("e2e4", 0), ("g1f3", -80)]})            # Nf3 loses 80cp > cap
    trees = build_trees(player_games(["1. e4 e5"] * 5, color=chess.BLACK), min_visits=3)
    d = FrictionEngineV3(ev, UniformPolicy(), Settings(), trees, opening_weight=10.0).choose(chess.Board())
    assert d.san == "e4"


class DeepScripted:
    def __init__(self, best, best_cp, after_cp):
        self.best, self.best_cp, self.after_cp, self.value_calls = best, best_cp, after_cp, 0

    def deep_best(self, board, depth, secs):
        return chess.Move.from_uci(self.best), self.best_cp, depth

    def deep_value(self, board, depth, secs):
        self.value_calls += 1
        return -self.after_cp, depth - 4          # timed out early


def test_deep_check_skips_second_search_when_chosen_is_best():
    ev = DeepScripted("e2e4", 30, 0)
    r = deep_check(ev, chess.Board(), chess.Move.from_uci("e2e4"), 22, 25)
    assert r["loss_cp"] == 0 and not r["second_search"] and ev.value_calls == 0


def test_deep_check_measures_loss_and_flags_shallow():
    ev = DeepScripted("e2e4", 50, 20)
    r = deep_check(ev, chess.Board(), chess.Move.from_uci("d2d4"), 22, 25)
    assert r["loss_cp"] == 30 and r["second_search"] and r["shallow"] and r["deviates"]


# ---- hopeless-position skipping + disk cache (no Stockfish needed) ----------
from types import SimpleNamespace as NS                              # noqa: E402
from benchmark_v3 import is_hopeless, run_positions                  # noqa: E402
from eval_cache import CachedEvaluator, DiskCache                    # noqa: E402


def test_is_hopeless():
    assert is_hopeless(-700, 600) and is_hopeless(-9990, 600)
    assert not is_hopeless(-300, 600) and not is_hopeless(500, 600)


def test_run_positions_skips_lost_and_keeps_sampling_to_n():
    cps = iter([-9990, 40, -800, 10, 30, 20])         # 2 hopeless, then useful ones
    def choose(board):
        cp = next(cps)
        c = NS(uci="e2e4", cp=cp, gain=0.0, blunder_prob=0.0)
        return NS(candidates=[c], move=chess.Move.from_uci("e2e4"), san="e4", seconds=0.0)
    pos = [NS(fen=chess.STARTING_FEN)] * 6
    rows, skipped = run_positions(pos, choose, lambda b, d: {"loss_wp": 0.0}, n=3, skip_below_cp=600, progress=False)
    assert len(rows) == 3 and skipped == 2


class FakeSF:
    def __init__(self): self.calls = 0
    def analyse(self, board, limit, multipv=None):
        self.calls += 1
        info = {"pv": [next(iter(board.legal_moves))], "score": chess.engine.PovScore(chess.engine.Cp(25), board.turn), "depth": 22}
        return [info] if multipv else info


def make_cached(tmp_path, sf):
    ev = CachedEvaluator.__new__(CachedEvaluator)
    ev.engine, ev._value_cache, ev._lines_cache, ev.calls, ev.cancel = sf, {}, {}, 0, None
    ev.disk = DiskCache(tmp_path)
    return ev


def test_disk_cache_survives_new_evaluator_and_skips_stockfish(tmp_path):
    b = chess.Board()
    sf1 = FakeSF(); ev1 = make_cached(tmp_path, sf1)
    lines = ev1.analyse(b, 3, 12); v = ev1.value(b, 12); best = ev1.deep_best(b, 22, 5)
    assert sf1.calls >= 2; ev1.disk.close()
    sf2 = FakeSF(); ev2 = make_cached(tmp_path, sf2)       # fresh process, same cache folder
    assert ev2.analyse(b, 3, 12) == lines and ev2.value(b, 12) == v and ev2.deep_best(b, 22, 5) == best
    assert sf2.calls == 0 and ev2.disk.hits >= 2
    ev2.analyse(b, 3, 14)                                   # different depth = different key
    assert sf2.calls == 1


def test_shallow_deep_checks_are_not_cached(tmp_path):
    class Shallow(FakeSF):
        def analyse(self, board, limit, multipv=None):
            r = super().analyse(board, limit, multipv); (r[0] if multipv else r)["depth"] = 15; return r
    sf = Shallow(); ev = make_cached(tmp_path, sf)
    ev.deep_best(chess.Board(), 22, 1); ev.deep_best(chess.Board(), 22, 1)
    assert sf.calls == 2
