"""Step 2 experiment: choose the first move by LINE value (prep tree) instead of v2's one-reply score.

TreeRankEngine.choose() runs v2 at the root as usual, then grows a small prep tree under v2's best few sound moves
(inner decisions = a cheaper v2 search) and picks the move whose whole line is worth most
(Stockfish win chance + expected win chance the opponent gives away over the line). Everything else in the
Decision (candidates, risk forecasts, Stockfish's best) is v2's, so student/friction_tests.py reads it unchanged:

  python -m student.friction_tests replay --engine-version v2,tree ...      (see student/run_tree_replay.sh)

v4 (a similar lookahead) drew FEWER real mistakes than v2, so this only goes into the app if the replay test shows
it beats v2 with a 95% range above zero.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, replace
from pathlib import Path

import chess

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT / "v2"), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from friction_v2 import Decision, FrictionEngine, Settings  # noqa: E402
from prep.prep_tree import TreeBuilder, TreeSettings  # noqa: E402


@dataclass
class SettingsTree(Settings):
    tree_moves: int = 3          # our decisions per line, root included
    tree_lines: int = 3          # root moves compared (v2's best few sound moves)
    tree_replies: int = 3        # their replies followed at each turn ...
    tree_min_reach: float = 0.10  # ... while the branch is at least this likely
    inner_depth: int = 10        # Stockfish depth of the v2 search at inner decisions
    inner_multipv: int = 4       # candidates at inner decisions


class TreeRankEngine(FrictionEngine):
    def __init__(self, evaluator, opponent, settings: SettingsTree | None = None, **kw):
        super().__init__(evaluator, opponent, settings or SettingsTree(), **kw)
        s = self.s
        inner = replace(Settings(), root_depth=s.inner_depth, root_multipv=s.inner_multipv,
                        reply_depth=min(s.reply_depth, s.inner_depth), cap_cp=s.cap_cp, cap_wp=s.cap_wp,
                        friction_weight=s.friction_weight)
        self.inner = FrictionEngine(evaluator, opponent, inner, risk_cal=self.risk_cal)
        self.only_if_sound: chess.Move | None = None   # replay test: skip the tree when this real move is unsound
        self.last_tree: dict | None = None

    def choose(self, board: chess.Board) -> Decision:
        d = super().choose(board)
        self.last_tree = None
        sound = [c for c in d.candidates if c.sound]
        if len(sound) < 2:
            return d
        if self.only_if_sound is not None and not any(c.uci == self.only_if_sound.uci() for c in sound):
            return d             # the real move is not a sound candidate: the pick cannot change the test's groups
        s = self.s
        root_dict = d.to_dict()
        root_fen = board.fen()
        base = getattr(self.opp, "base", self.opp)

        def decide(b: chess.Board) -> dict:
            if b.fen() == root_fen:
                return root_dict
            return self.inner.choose(b).to_dict()

        def replies(b: chess.Board) -> dict:
            if hasattr(base, "set_clocks"):
                base.set_clocks(None, None, None)    # clocks are only known at the root
            return dict(self.opp.predict(b))

        ts = TreeSettings(our_moves=s.tree_moves, root_lines=s.tree_lines, inner_width=1, reply_mass=0.9,
                          max_replies=s.tree_replies, min_reach=s.tree_min_reach, min_side=1.01,
                          include_best_reply=False, max_decisions=1 + s.tree_lines * (1 + s.tree_replies) ** 2,
                          rank="tree", friction_weight=s.friction_weight)
        tree = TreeBuilder(decide, replies, None, ts).build(board)
        self.last_tree = tree
        pick = tree["root"]["children"][0]["uci"]
        chosen = next(c for c in d.candidates if c.uci == pick)
        return Decision(chess.Move.from_uci(pick), chosen.san, d.best_san, d.candidates, d.seconds, d.engine_calls)
