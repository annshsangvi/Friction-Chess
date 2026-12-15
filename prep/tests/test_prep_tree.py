"""Prep tree logic with a fake engine (no Stockfish, no model): python -m pytest prep/tests -q"""
import sys
from pathlib import Path

import chess
import chess.pgn
import io

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from prep.prep_tree import PrepTree, TreeBuilder, TreeSettings, all_decisions, to_pgn  # noqa: E402


def fake_decide(board):
    """Sound candidates = first 4 legal moves (sorted by uci); v2 score falls with index, gain varies."""
    moves = sorted(board.legal_moves, key=lambda m: m.uci())[:5]
    cands = []
    for i, m in enumerate(moves):
        gain = 0.01 * ((len(m.uci()) + i * 3) % 5)
        cands.append(dict(san=board.san(m), uci=m.uci(), cp=20 - 5 * i, cp_loss=5 * i, wp=0.55 - 0.005 * i,
                          wp_loss=0.005 * i, gain=gain, blunder_prob=gain / 2, risk=None, score=1.0 - 0.01 * i,
                          sound=i < 4, replies=[]))
    best = cands[0]
    return dict(move=best["uci"], san=best["san"], best=best["san"], candidates=cands)


def fake_replies(board):
    moves = sorted(board.legal_moves, key=lambda m: m.uci())
    probs = [0.5, 0.3, 0.1, 0.05, 0.03]
    return {m: p for m, p in zip(moves, probs)}


def fake_best(board):
    moves = sorted(board.legal_moves, key=lambda m: m.uci())
    return moves[-1] if moves else None      # a move the model gives ~0%: the "critical" branch


def build(**kw):
    s = TreeSettings(**{"our_moves": 3, **kw})
    return TreeBuilder(fake_decide, fake_replies, fake_best, s).build(chess.Board(), meta={"x": 1})


def test_root_lines_and_v2_order():
    t = build()
    root = t["root"]
    assert [c["line"] for c in root["children"]] == ["A", "B", "C"]
    # step 1: v2's order, so line A's first move is v2's pick
    assert root["children"][0]["uci"] == root["decision"]["move"]
    assert all(len(n["children"]) <= 1 for path, n in _ours(root) if path)


def test_inner_moves_are_v2_picks():
    t = build()
    for path, node in _ours(t["root"]):
        if path and node["children"]:
            assert node["children"][0]["uci"] == node["decision"]["move"]


def test_branching_rules():
    t = build(min_reach=0.2, min_side=0.06)
    them = t["root"]["children"][0]["them"]
    kinds = {c["san"]: c["kind"] for c in them["children"]}
    probs = sorted((c["prob"] for c in them["children"]), reverse=True)
    assert probs[0] == 0.5 and 0.3 in probs
    assert any("best" in k for k in kinds.values())            # Stockfish's best reply always followed
    assert any("side" in k for k in kinds.values())            # 0.1 < min_reach -> side branch
    # nothing under min_side apart from the critical reply
    for c in them["children"]:
        assert c["prob"] >= 0.06 or "best" in c["kind"]


def test_depth_limit():
    t = build(our_moves=2)
    for path, node in _ours(t["root"]):
        assert len(path) <= 2


def test_line_values_add_up():
    t = build()
    ch = t["root"]["children"][0]
    c = next(x for x in t["root"]["decision"]["candidates"] if x["uci"] == ch["uci"])
    deeper = sum(r["prob"] * r["us"]["best_line"]["friction"] for r in ch["them"]["children"] if r["us"])
    assert abs(ch["friction"] - (c["gain"] + deeper)) < 1e-3
    assert abs(ch["value"] - (c["wp"] + ch["friction"])) < 1e-3


def test_tree_rank_orders_by_value():
    t = build(rank="tree")
    vals = [c["value"] for c in t["root"]["children"]]
    assert vals == sorted(vals, reverse=True)


def test_follow_the_tree():
    t = build()
    tree = PrepTree(t)
    b = chess.Board()
    rec = tree.recommend(b)
    assert rec["move"] == t["root"]["decision"]["move"] and len(rec["lines"]) == 3
    assert rec["lines"][0]["main_line"].startswith("1. ")
    # play line A and their likeliest reply: the tree answers instantly with the inner v2 pick
    b.push_uci(rec["move"])
    reply = max(t["root"]["children"][0]["them"]["children"], key=lambda r: r["prob"])
    b.push_uci(reply["uci"])
    rec2 = tree.recommend(b)
    assert rec2 is not None and rec2["move"] == reply["us"]["decision"]["move"]
    # a reply outside the tree: no recommendation (the app falls back to v2)
    b2 = chess.Board(); b2.push_uci(rec["move"])
    outside = [m for m in b2.legal_moves if m.uci() not in {r["uci"] for r in t["root"]["children"][0]["them"]["children"]}]
    b2.push(outside[0])
    assert tree.recommend(b2) is None


def test_pgn_export_parses():
    t = build()
    text = to_pgn(t, {"Event": "test"})
    g = chess.pgn.read_game(io.StringIO(text))
    assert g is not None and len(g.variations) == 3


def test_decision_cap():
    s = TreeSettings(our_moves=4, max_decisions=5)
    b = TreeBuilder(fake_decide, fake_replies, fake_best, s)
    t = b.build(chess.Board())
    assert t["decisions"] <= 5 and t["root"]["children"]


def _ours(node, path=()):
    if not node:
        return
    if node["side"] == "us":
        yield list(path), node
        for ch in node["children"]:
            yield from _ours(ch["them"], path + (ch["uci"],))
    else:
        for ch in node["children"]:
            yield from _ours(ch["us"], path + (ch["uci"],))


def test_tree_rank_engine_picks_a_sound_move():
    """Step 2 engine with a scripted evaluator (all positions equal, uniform model): runs, picks a sound move,
    and skips the tree when the real move (replay test) is not a sound candidate."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "v2"))
    from opponent_model import UniformPolicy
    from sf_eval import Line
    from prep.tree_rank import SettingsTree, TreeRankEngine

    class Eval:
        calls = 0

        def analyse(self, board, multipv, depth):
            moves = sorted(board.legal_moves, key=lambda m: m.uci())
            return [Line(m, 30 - i) for i, m in enumerate(moves)][:multipv]

        def value(self, board, depth):
            return 0

    s = SettingsTree(root_multipv=4, tree_moves=2, tree_lines=2, tree_replies=2, tree_min_reach=0.0)
    eng = TreeRankEngine(Eval(), UniformPolicy(), s, risk_cal=None)
    d = eng.choose(chess.Board())
    assert any(c.sound and c.uci == d.move.uci() for c in d.candidates)
    assert eng.last_tree is not None and len(eng.last_tree["root"]["children"]) == 2
    eng.only_if_sound = chess.Move.from_uci("h2h4")       # not among the 4 candidates
    eng.choose(chess.Board())
    assert eng.last_tree is None
