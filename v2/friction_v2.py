"""Friction Chess v2: sound moves that maximise the chance THIS opponent goes wrong.

For each sound candidate move (within a cap of Stockfish's best, from a deep
search) we ask the opponent model how likely each reply is, evaluate those
replies with Stockfish, and measure how much the opponent is expected to give
away:

    base      = our win prob if they find their best reply      (eval of position after our move)
    EV        = sum_r p(r) * our win prob after reply r          (unlikely replies get the best-reply value)
    gain      = EV - base          = expected win prob the opponent gives away
    blunder   = P(reply loses >= blunder_wp for them)
    score     = deep_wp(candidate) + friction_weight * gain

friction_weight = 1 is plain expectimax against the model; 0 is Stockfish.
With plies > 1 the reply positions are searched again (our best few moves,
their predicted replies) before evaluating, so traps two moves deep count.

All win probabilities are from OUR point of view (the side to move at the root).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
import json
import time
from dataclasses import dataclass, field, asdict

import chess

from opponent_model import OpponentModel
from sf_eval import win_prob
import risk_calibration


@dataclass
class Settings:
    root_depth: int = 18          # deep search that decides what is "sound"
    root_multipv: int = 8         # how many candidates to consider
    cap_cp: int = 50              # max centipawn loss vs best ...
    cap_wp: float = 0.03          # ... and max win-prob loss vs best (both must hold)
    reply_depth: int = 12         # depth for positions after the opponent's reply
    reply_mass: float = 0.90      # model replies to look at: until this much probability ...
    max_replies: int = 6          # ... or this many
    plies: int = 1                # opponent decisions to look through (1 or 2 are practical)
    inner_multipv: int = 3        # our candidates at inner nodes when plies > 1
    friction_weight: float = 1.0
    blunder_wp: float = 0.15      # a reply that gives away >= 15% win prob counts as a blunder


@dataclass
class Reply:
    san: str
    prob: float
    wp_us: float


@dataclass
class Candidate:
    san: str
    uci: str
    cp: int                 # deep eval after our move, our POV
    cp_loss: int
    wp: float
    wp_loss: float
    base_wp: float          # shallow eval if they reply perfectly
    expected_wp: float      # expectation over the model's replies
    gain: float             # expected_wp - base_wp
    blunder_prob: float
    score: float
    sound: bool
    replies: list[Reply] = field(default_factory=list)
    risk: float | None = None   # calibrated chance of a 15%+ error reply (see risk_calibration.py)


@dataclass
class Decision:
    move: chess.Move
    san: str
    best_san: str
    candidates: list[Candidate]
    seconds: float
    engine_calls: int

    def to_dict(self) -> dict:
        return {"move": self.move.uci(), "san": self.san, "best": self.best_san,
                "seconds": round(self.seconds, 2), "engine_calls": self.engine_calls,
                "candidates": [asdict(c) for c in self.candidates]}


def _top_replies(dist: dict[chess.Move, float], mass: float, k: int) -> list[tuple[chess.Move, float]]:
    out, total = [], 0.0
    for m, p in sorted(dist.items(), key=lambda kv: kv[1], reverse=True):
        if total >= mass or len(out) >= k:
            break
        out.append((m, p)); total += p
    return out


class FrictionEngine:
    def __init__(self, evaluator, opponent: OpponentModel, settings: Settings | None = None,
                 risk_cal: dict | None | str = "auto", tc: str | None = None):
        self.ev = evaluator
        self.opp = opponent
        self.s = settings or Settings()
        # "auto": models/risk_calibration.json if it exists; None: show raw forecasts; or a loaded dict
        self.risk_cal = risk_calibration.load() if risk_cal == "auto" else risk_cal
        self.bullet = risk_calibration.is_bullet(tc)

    # --- opponent to move: expectation over the model -----------------------
    def _opp_node(self, board: chess.Board, plies_left: int):
        """Returns (base_wp, expected_wp, blunder_prob, replies), our POV."""
        s = self.s
        base = 1.0 - win_prob(self.ev.value(board, s.reply_depth))
        if board.is_game_over():
            return base, base, 0.0, []
        dist = self.opp.predict(board)
        chosen = _top_replies(dist, s.reply_mass, s.max_replies)
        children = []
        for m, _ in chosen:
            b = board.copy(); b.push(m); children.append(b)
        ev_sum, covered, blunder, replies = 0.0, 0.0, 0.0, []
        for (m, p), child in zip(chosen, children):
            if plies_left > 1 and not child.is_game_over():
                v = self._our_node(child, plies_left - 1)
            else:
                v = win_prob(self.ev.value(child, s.reply_depth))
            # A reply can't be better for them than their best reply; clamp eval noise.
            v = max(v, base)
            ev_sum += p * v; covered += p
            if v - base >= s.blunder_wp:
                blunder += p
            replies.append(Reply(board.san(m), round(p, 4), round(v, 4)))
        expected = ev_sum + (1.0 - covered) * base   # unexamined replies: assume they play well
        return base, expected, blunder, replies

    # --- us to move at an inner node: best sound friction move ---------------
    def _our_node(self, board: chess.Board, plies_left: int) -> float:
        s = self.s
        lines = self.ev.analyse(board, s.inner_multipv, s.reply_depth)
        if not lines:
            return win_prob(self.ev.value(board, s.reply_depth))
        best_cp = lines[0].cp
        best_score = 0.0
        for l in lines:
            if l.cp < best_cp - s.cap_cp or win_prob(l.cp) < win_prob(best_cp) - s.cap_wp:
                continue
            b = board.copy(); b.push(l.move)
            base, expected, _, _ = self._opp_node(b, plies_left)
            best_score = max(best_score, win_prob(l.cp) + s.friction_weight * (expected - base))
        return min(1.0, best_score)

    # --- root ----------------------------------------------------------------
    def choose(self, board: chess.Board) -> Decision:
        s = self.s
        t0, calls0 = time.time(), self.ev.calls
        lines = self.ev.analyse(board, s.root_multipv, s.root_depth)
        if not lines:
            raise ValueError("no legal moves")
        best = lines[0]
        cands: list[Candidate] = []
        for l in lines:
            cp_loss = best.cp - l.cp
            wp_loss = win_prob(best.cp) - win_prob(l.cp)
            sound = (cp_loss <= s.cap_cp and wp_loss <= s.cap_wp) or l.move == best.move
            b = board.copy(); b.push(l.move)
            if sound:
                base, expected, blunder, replies = self._opp_node(b, s.plies)
            else:
                base = expected = 1.0 - win_prob(self.ev.value(b, s.reply_depth)); blunder = 0.0; replies = []
            gain = expected - base
            cands.append(Candidate(
                san=board.san(l.move), uci=l.move.uci(), cp=l.cp, cp_loss=cp_loss,
                wp=round(win_prob(l.cp), 4), wp_loss=round(wp_loss, 4),
                base_wp=round(base, 4), expected_wp=round(expected, 4), gain=round(gain, 4),
                blunder_prob=round(blunder, 4),
                score=round(win_prob(l.cp) + s.friction_weight * gain, 5),
                sound=sound, replies=replies,
                risk=round(risk_calibration.apply(self.risk_cal, blunder, self.bullet), 4) if sound else None))
        chosen = max((c for c in cands if c.sound), key=lambda c: c.score)
        return Decision(chess.Move.from_uci(chosen.uci), chosen.san, cands[0].san, cands,
                        time.time() - t0, self.ev.calls - calls0)


# ---------------------------------------------------------------------------
def build_opponent(args, evaluator):
    """Shared by the CLI and the benchmark: Maia-2 (+ fine-tune) + personal book."""
    from opponent_model import Maia2Policy, PersonalBook, StockfishSoftmax
    from pgn_data import load_player_games

    games = load_player_games(args.pgn, args.player) if args.pgn else None
    train = games.split(args.test_fraction)[0] if games else None
    if args.model == "student":
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # repo root: the student package
        from student.policy import DEFAULT_MODEL, StudentPolicy
        elo = args.opp_elo or (games.median_elo if games else 1500)
        base = StudentPolicy(args.student or DEFAULT_MODEL, opp_elo=elo, my_elo=args.my_elo or elo, tc=args.tc,
                             src=args.src, device="cpu" if args.device == "auto" else args.device,
                             temperature=args.temperature)
    elif args.model == "maia2":
        elo = args.opp_elo or (games.median_elo if games else 1500)
        base = Maia2Policy(elo_self=elo, elo_oppo=args.my_elo or elo, model_type=args.maia_type,
                           device=args.device, checkpoint=args.checkpoint)
    else:
        base = StockfishSoftmax(evaluator)
    if train and args.book_k > 0:
        rows = [(p.fen, p.move) for p in train.positions() if p.mover_is_player]
        return PersonalBook(base, args.book_k).add_many(rows)
    return base


def add_common_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--player", default="opponent", help="opponent's username as in the PGN")
    ap.add_argument("--pgn", help="opponent's combined PGN (for book, rating, test split)")
    ap.add_argument("--model", choices=["student", "maia2", "sfsoftmax"], default="student",
                    help="opponent model: student = our model trained from Allie (default), maia2, sfsoftmax")
    ap.add_argument("--student", help="student model file (default models/student_big_s6v2.pt)")
    ap.add_argument("--tc", help="time control of the game, e.g. 180+2 (student: enables the clock inputs)")
    ap.add_argument("--src", choices=["online", "otb"], default="online", help="online game or over-the-board")
    ap.add_argument("--temperature", type=float, default=1.0, help="student: >1 flatter, <1 sharper")
    ap.add_argument("--maia-type", choices=["blitz", "rapid"], default="blitz")
    ap.add_argument("--checkpoint", help="fine-tuned Maia-2 checkpoint from finetune_maia2.py")
    ap.add_argument("--device", default="auto", help="auto | mps | cuda | cpu")
    ap.add_argument("--opp-elo", type=int, help="override the opponent's rating")
    ap.add_argument("--my-elo", type=int, help="your rating (default: same as opponent)")
    ap.add_argument("--book-k", type=float, default=4.0, help="personal-book prior strength; 0 disables")
    ap.add_argument("--test-fraction", type=float, default=0.2)
    ap.add_argument("--engine", help="Stockfish path")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--hash", type=int, default=256)
    for f in Settings.__dataclass_fields__.values():
        ap.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=f.default)


def settings_from_args(args) -> Settings:
    return Settings(**{k: getattr(args, k) for k in Settings.__dataclass_fields__})


def main() -> None:
    from sf_eval import Evaluator
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fen", default=chess.STARTING_FEN)
    ap.add_argument("--moves", help="the game so far from the start, UCI or SAN, space separated (better than --fen: "
                                    "the student uses the last 8 positions)")
    ap.add_argument("--my-clock", type=float, help="your clock in seconds now")
    ap.add_argument("--opp-clock", type=float, help="the opponent's clock in seconds now")
    ap.add_argument("--opp-last-think", type=float, help="seconds the opponent spent on their last move")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--risk-calibration", help="calibration json (default models/risk_calibration.json if it exists; "
                                               "'none' shows the raw forecast)")
    add_common_args(ap)
    args = ap.parse_args()
    with Evaluator(args.engine, args.threads, args.hash) as ev:
        board = chess.Board(args.fen)
        for tok in (args.moves or "").split():
            try:
                board.push_uci(tok)
            except ValueError:
                board.push_san(tok)
        opp = build_opponent(args, ev)
        base = getattr(opp, "base", opp)
        if hasattr(base, "set_clocks"):
            base.set_clocks(args.opp_clock, args.my_clock, args.opp_last_think)
        cal = None if args.risk_calibration == "none" else risk_calibration.load(args.risk_calibration)
        eng = FrictionEngine(ev, opp, settings_from_args(args), risk_cal=cal, tc=args.tc)
        d = eng.choose(board)
    if args.json:
        print(json.dumps(d.to_dict(), indent=2)); return
    print(f"Chosen: {d.san}   (Stockfish best: {d.best_san})   {d.seconds:.1f}s, {d.engine_calls} engine calls")
    print(f"Risk = chance the opponent's reply gives away 15%+ win chance "
          f"({'calibrated on real games' if eng.risk_cal else 'RAW model forecast, not calibrated'})")
    print(f"{'move':<8}{'cp':>6}{'loss':>6}{'sound':>7}{'gain%':>7}{'risk%':>8}{'score':>8}   likely replies")
    for c in d.candidates:
        reps = ", ".join(f"{r.san} {r.prob:.0%}" for r in c.replies[:4])
        print(f"{c.san:<8}{c.cp:>6}{c.cp_loss:>6}{'yes' if c.sound else 'no':>7}"
              f"{100*c.gain:>7.1f}{'-' if c.risk is None else f'{100*c.risk:.1f}':>8}{c.score:>8.3f}   {reps}")


if __name__ == "__main__":
    main()
