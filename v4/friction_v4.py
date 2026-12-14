"""Friction Chess v4: line search. Looks several moves ahead along the lines THIS opponent is likely to play.

v2 (one reply) asks: "after my move, how likely is the opponent to go wrong on their very next move?"
v4 asks:              "after my move, over the next N opponent decisions, with me replying soundly each time,
                       how much are they expected to give away?"

The search, for each sound root move (same soundness rule as v2: within cap_cp and cap_wp of Stockfish's best):
  opponent node   the opponent model (s6v2) gives the probability of each reply; we follow the likely ones (until
                  reply_mass is covered, at most max_replies, and only while the whole line is still at least
                  min_line_prob likely). Replies not followed count as "they play well" (Stockfish value).
  our node        Stockfish's top inner_multipv moves; only sound ones (within cap_cp of the best there) and only
                  while the line's total sacrifice stays inside line_budget_cp. We pick the one with the best value.
  leaf            after the last opponent decision: Stockfish's win chance, blended (leaf_blend) with the model's own
                  forecast of how people of these ratings score from the position before that decision (the
                  "practical chances" the opponent faces beyond the horizon).
Score of a root move = its Stockfish win chance + friction_weight * (expected - base), as in v2, so v2's reports
and tests read v4's decisions unchanged.

  python v4/friction_v4.py --moves "e4 e5 Nf3 Nc6" --opp-elo 2400 --my-elo 2300 --tc 180+0 --plies 2
"""
from __future__ import annotations

import sys, time
from dataclasses import dataclass
from pathlib import Path

import chess

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "v2"))
sys.path.insert(0, str(HERE.parent))

from friction_v2 import Candidate, Decision, FrictionEngine, Reply, Settings, _top_replies  # noqa: E402
from sf_eval import win_prob  # noqa: E402


@dataclass
class SettingsV4(Settings):
    plies: int = 2                # opponent decisions to look through
    inner_multipv: int = 3
    inner_depth: int = 10         # Stockfish depth at our inner nodes and at the leaves
    max_replies: int = 5
    min_line_prob: float = 0.03   # stop following a line once it is less likely than this
    line_budget_cp: int = 80      # total centipawns we may give up along one line (root + inner moves)
    leaf_blend: float = 0.2       # 0 = Stockfish only at the leaves; 1 = the model's practical-chances forecast only


class LineSearchEngine(FrictionEngine):
    def __init__(self, evaluator, opponent, settings: SettingsV4 | None = None):
        super().__init__(evaluator, opponent, settings or SettingsV4())
        self.nodes = 0

    # --- opponent to move ------------------------------------------------------
    def _opp(self, board, plies_left, line_prob, budget_left):
        """(base, expected, blunder_prob, replies), our POV."""
        s = self.s
        self.nodes += 1
        depth = s.reply_depth if plies_left == s.plies else s.inner_depth
        base = 1.0 - win_prob(self.ev.value(board, depth))
        if board.is_game_over():
            return base, base, 0.0, []
        dist = self.opp.predict(board)
        chosen = [(m, p) for m, p in _top_replies(dist, s.reply_mass, s.max_replies) if line_prob * p >= s.min_line_prob
                  or not plies_left < s.plies]                 # the first decision always looks at its top replies
        children = []
        for m, _ in chosen:
            b = board.copy(); b.push(m); children.append(b)
        if plies_left > 1 and hasattr(self.opp, "predict_many"):
            grand = []
            for c in children:                                # warm the model for the next level in one batch
                if not c.is_game_over():
                    for l in self.ev.analyse(c, s.inner_multipv, s.inner_depth):
                        g = c.copy(); g.push(l.move); grand.append(g)
            if grand:
                self.opp.predict_many(grand)
        ev_sum, covered, blunder, replies = 0.0, 0.0, 0.0, []
        for (m, p), child in zip(chosen, children):
            if plies_left > 1 and not child.is_game_over():
                v = self._ours(child, plies_left - 1, line_prob * p, budget_left)
            else:
                v = win_prob(self.ev.value(child, depth))
            v = max(v, base)                                  # a reply can't be better for them than their best
            ev_sum += p * v; covered += p
            if v - base >= s.blunder_wp:
                blunder += p
            replies.append(Reply(board.san(m), round(p, 4), round(v, 4)))
        expected = ev_sum + (1.0 - covered) * base
        if plies_left == 1 and s.leaf_blend > 0 and hasattr(self.opp, "wdl"):
            w = self.opp.wdl(board)                           # the opponent's (win, draw, loss), people's view
            if w is not None:
                practical = w[2] + 0.5 * w[1]                 # our expected score as they see it
                expected = (1 - s.leaf_blend) * expected + s.leaf_blend * max(practical, base)
        return base, expected, blunder, replies

    # --- us to move (inner node) ----------------------------------------------
    def _ours(self, board, plies_left, line_prob, budget_left):
        s = self.s
        self.nodes += 1
        lines = self.ev.analyse(board, s.inner_multipv, s.inner_depth)
        if not lines:
            return win_prob(self.ev.value(board, s.inner_depth))
        best_cp = lines[0].cp
        best = win_prob(best_cp)                              # playing Stockfish's best is always allowed
        for l in lines:
            loss = best_cp - l.cp
            if loss > s.cap_cp or loss > budget_left or win_prob(l.cp) < win_prob(best_cp) - s.cap_wp:
                continue
            b = board.copy(); b.push(l.move)
            base, expected, _, _ = self._opp(b, plies_left, line_prob, budget_left - loss)
            best = max(best, win_prob(l.cp) + s.friction_weight * (expected - base))
        return min(1.0, best)

    # --- root ------------------------------------------------------------------
    def choose(self, board: chess.Board) -> Decision:
        s = self.s
        t0, calls0, self.nodes = time.time(), self.ev.calls, 0
        lines = self.ev.analyse(board, s.root_multipv, s.root_depth)
        if not lines:
            raise ValueError("no legal moves")
        best = lines[0]
        if hasattr(self.opp, "predict_many"):                 # one batch for every root candidate's replies
            kids = []
            for l in lines:
                b = board.copy(); b.push(l.move); kids.append(b)
            self.opp.predict_many(kids)
        cands = []
        for l in lines:
            cp_loss = best.cp - l.cp
            wp_loss = win_prob(best.cp) - win_prob(l.cp)
            sound = (cp_loss <= s.cap_cp and wp_loss <= s.cap_wp) or l.move == best.move
            b = board.copy(); b.push(l.move)
            if sound:
                base, expected, blunder, replies = self._opp(b, s.plies, 1.0, s.line_budget_cp - cp_loss)
            else:
                base = expected = 1.0 - win_prob(self.ev.value(b, s.reply_depth)); blunder = 0.0; replies = []
            gain = expected - base
            cands.append(Candidate(
                san=board.san(l.move), uci=l.move.uci(), cp=l.cp, cp_loss=cp_loss,
                wp=round(win_prob(l.cp), 4), wp_loss=round(wp_loss, 4),
                base_wp=round(base, 4), expected_wp=round(expected, 4), gain=round(gain, 4),
                blunder_prob=round(blunder, 4), score=round(win_prob(l.cp) + s.friction_weight * gain, 5),
                sound=sound, replies=replies))
        chosen = max((c for c in cands if c.sound), key=lambda c: c.score)
        return Decision(chess.Move.from_uci(chosen.uci), chosen.san, cands[0].san, cands,
                        time.time() - t0, self.ev.calls - calls0)


def main():
    import argparse
    from friction_v2 import add_common_args, build_opponent
    from sf_eval import Evaluator
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fen", default=chess.STARTING_FEN)
    ap.add_argument("--moves", help="the game so far, UCI or SAN")
    ap.add_argument("--my-clock", type=float)
    ap.add_argument("--opp-clock", type=float)
    ap.add_argument("--opp-last-think", type=float)
    add_common_args(ap)                                       # v2's options (Settings fields included)
    for f in ("inner_depth", "min_line_prob", "line_budget_cp", "leaf_blend"):
        d = SettingsV4.__dataclass_fields__[f].default
        ap.add_argument("--" + f.replace("_", "-"), type=type(d), default=d)
    ap.set_defaults(plies=2, max_replies=5)
    a = ap.parse_args()
    board = chess.Board(a.fen)
    for tok in (a.moves or "").split():
        try:
            board.push_uci(tok)
        except ValueError:
            board.push_san(tok)
    st = SettingsV4(**{k: getattr(a, k) for k in SettingsV4.__dataclass_fields__})
    with Evaluator(a.engine, a.threads, a.hash) as ev:
        opp = build_opponent(a, ev)
        base = getattr(opp, "base", opp)
        if hasattr(base, "set_clocks"):
            base.set_clocks(a.opp_clock, a.my_clock, a.opp_last_think)
        eng = LineSearchEngine(ev, opp, st)
        d = eng.choose(board)
    print(f"Chosen: {d.san}   (Stockfish best: {d.best_san})   {d.seconds:.1f}s, {d.engine_calls} Stockfish calls, "
          f"{eng.nodes} search nodes")
    print(f"{'move':<8}{'cp':>6}{'loss':>6}{'sound':>7}{'gain%':>7}{'risk%':>7}{'score':>8}   likely replies")
    for c in d.candidates:
        reps = ", ".join(f"{r.san} {r.prob:.0%}" for r in c.replies[:4])
        print(f"{c.san:<8}{c.cp:>6}{c.cp_loss:>6}{'yes' if c.sound else 'no':>7}"
              f"{100 * c.gain:>7.1f}{100 * c.blunder_prob:>7.1f}{c.score:>8.3f}   {reps}")


if __name__ == "__main__":
    main()
