"""Friction Chess v3 move selection: v2 plus optional terms and presets.

Everything is OFF by default, in which case this is exactly v2:
  --opening-weight W     each SOUND candidate: score += W * (1 - familiarity after the move)
  --difficulty-weight W  each SOUND candidate: score += W * difficulty of the opponent's position
                         (difficulty.py: few near-best replies, sharp gap, only-move streak, model error odds)
  --opp-clock SECONDS    assume the opponent has this much time left; scales how often the model
                         expects them to err (needs --clock-calibration from weakness_report.py; clock.py)
  --elite                strong-opponent preset: cap 30cp / 1.8% win, root depth 22, reply depth 16,
                         12 candidates, up to 8 replies; --elite-plies 2 adds a second opponent ply;
                         --elite-base PATH loads an elite-trained Maia-2 base checkpoint if the file exists
The soundness filter (cap vs the deep best) is v2's and is never touched by these terms: they only
re-rank moves that already passed it.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, field, replace

import chess

import _v2path  # noqa: F401
from friction_v2 import (Decision, FrictionEngine, Settings, add_common_args, build_opponent,
                         settings_from_args)
from opening_tree import OpeningTree, build_trees
from difficulty import DifficultyConfig, err_mass_from_replies, position_difficulty


@dataclass
class V3Settings(Settings):
    difficulty_weight: float = 0.0     # 0 = difficulty is not used for ranking


# Elite preset: only fields still at their v2 default are overridden, so explicit flags win.
ELITE_PRESET = {"cap_cp": 30, "cap_wp": 0.018, "root_depth": 22, "root_multipv": 12,
                "reply_depth": 16, "max_replies": 8}
ELITE_DEFAULT_ELO = 2400      # used when no PGN/--opp-elo is given (Maia-2's top bucket is 2000+)


def apply_elite(s: Settings, plies: int = 1) -> Settings:
    base = Settings()
    changes = {k: v for k, v in ELITE_PRESET.items() if getattr(s, k) == getattr(base, k)}
    if plies > 1 and s.plies == base.plies:
        changes["plies"] = plies
    return replace(s, **changes)


@dataclass
class DecisionV3(Decision):
    opening: dict = field(default_factory=dict)      # uci -> {in_book, visits, familiarity, bonus}
    book_now: dict = field(default_factory=dict)     # state of the root position
    difficulty: dict = field(default_factory=dict)   # uci -> Difficulty dict + bonus

    def to_dict(self) -> dict:
        d = super().to_dict()
        d["opening"], d["book_now"], d["difficulty"] = self.opening, self.book_now, self.difficulty
        return d


class FrictionEngineV3(FrictionEngine):
    def __init__(self, evaluator, opponent, settings: Settings | None = None,
                 trees: dict[chess.Color, OpeningTree] | None = None, opening_weight: float = 0.0,
                 difficulty: DifficultyConfig | None = None):
        super().__init__(evaluator, opponent, settings)
        self.trees, self.opening_weight = trees or {}, opening_weight
        # difficulty is computed (and reported) when a config is given or its weight is > 0
        self.diff_cfg = difficulty or (DifficultyConfig() if self.difficulty_weight > 0 else None)

    @property
    def difficulty_weight(self) -> float:
        return getattr(self.s, "difficulty_weight", 0.0)

    def choose(self, board: chess.Board) -> DecisionV3:
        d = super().choose(board)
        tree = self.trees.get(not board.turn)       # the opponent's repertoire
        if tree is None and self.diff_cfg is None:
            return DecisionV3(**vars(d))
        dw = self.difficulty_weight
        cands, opening, diff = [], {}, {}
        for c in d.candidates:
            if not c.sound:
                cands.append(c); continue
            bonus = 0.0
            if tree is not None:
                i = tree.info_after(board, chess.Move.from_uci(c.uci))
                ob = self.opening_weight * (1.0 - i.familiarity)
                opening[c.uci] = {"in_book": i.in_book, "visits": i.visits,
                                  "familiarity": round(i.familiarity, 3), "bonus": round(ob, 5)}
                if self.opening_weight > 0:
                    bonus += ob
            if self.diff_cfg is not None:
                child = board.copy(); child.push(chess.Move.from_uci(c.uci))
                em = err_mass_from_replies(c.replies, c.base_wp, self.diff_cfg.window_wp)
                df = position_difficulty(self.ev, child, em, self.diff_cfg, self.s.reply_depth)
                db = dw * df.combined
                diff[c.uci] = {**df.to_dict(), "bonus": round(db, 5)}
                bonus += db
            cands.append(replace(c, score=round(c.score + bonus, 5)) if bonus else c)
        book_now = {}
        if tree is not None:
            now = tree.info(board)
            exit_move = tree.earliest_exit(board, [chess.Move.from_uci(c.uci) for c in
                                                   sorted((c for c in cands if c.sound),
                                                          key=lambda c: c.score, reverse=True)])
            book_now = {"opponent_in_book": now.in_book, "visits": now.visits,
                        "familiarity": round(now.familiarity, 3),
                        "earliest_exit": board.san(exit_move) if exit_move else None}
        chosen = max((c for c in cands if c.sound), key=lambda c: c.score)
        fields = vars(d) | {"candidates": cands, "move": chess.Move.from_uci(chosen.uci), "san": chosen.san}
        return DecisionV3(**fields, opening=opening, book_now=book_now, difficulty=diff)


# --- shared CLI helpers (also used by benchmark_v3.py and sweep_v3.py) -----------------------
def add_v3_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--difficulty-weight", type=float, default=0.0, help="0 = off")
    ap.add_argument("--opp-clock", type=float, help="assumed seconds left on the OPPONENT's clock")
    ap.add_argument("--clock-calibration", help="results/<player>_weakness.json from weakness_report.py")
    ap.add_argument("--elite", action="store_true", help="strong-opponent preset (see friction_v3.py)")
    ap.add_argument("--elite-plies", type=int, default=1, choices=[1, 2])
    ap.add_argument("--elite-base", help="elite-trained Maia-2 checkpoint (used if it exists and no --checkpoint)")


def v3_settings(args) -> V3Settings:
    s = V3Settings(**vars(settings_from_args(args)), difficulty_weight=args.difficulty_weight)
    return apply_elite(s, args.elite_plies) if args.elite else s


def prepare_elite(args, log=print) -> None:
    """Mutates args for --elite: elite base checkpoint and a default strong-opponent rating."""
    if not args.elite:
        return
    if args.elite_base:
        if args.checkpoint:
            log(f"  --checkpoint given: using it; --elite-base {args.elite_base} ignored")
        elif os.path.isfile(args.elite_base):
            args.checkpoint = args.elite_base
        else:
            log(f"  WARNING: --elite-base {args.elite_base} not found; using the standard Maia-2 base")
    if not args.opp_elo and not args.pgn:
        args.opp_elo = ELITE_DEFAULT_ELO


def build_opponent_v3(args, evaluator):
    """v2's opponent (Maia-2 + personal book) plus the optional clock adjustment."""
    prepare_elite(args)
    opp = build_opponent(args, evaluator)
    if args.opp_clock is not None:
        from clock import ClockAdjustedOpponent, load_multipliers
        if not args.clock_calibration:
            raise SystemExit("--opp-clock needs --clock-calibration (run weakness_report.py first)")
        opp = ClockAdjustedOpponent(opp, evaluator, load_multipliers(args.clock_calibration), args.opp_clock)
        print(f"  opponent clock {args.opp_clock:g}s -> bucket {opp.bucket}, error multiplier {opp.multiplier}")
    return opp


def main() -> None:
    from pgn_data import load_player_games
    from eval_cache import CachedEvaluator, add_cache_args, cache_dir_from_args
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fen", default=chess.STARTING_FEN)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--opening-weight", type=float, default=0.0, help="0 = off (plain v2)")
    ap.add_argument("--book-min-visits", type=int, default=3)
    add_common_args(ap)
    add_v3_args(ap)
    add_cache_args(ap)
    args = ap.parse_args()
    trees = None
    if args.pgn and args.opening_weight > 0:
        train = load_player_games(args.pgn, args.player).split(args.test_fraction)[0]
        trees = build_trees(train, args.book_min_visits)
    with CachedEvaluator(args.engine, args.threads, args.hash, cache_dir_from_args(args)) as ev:
        opp = build_opponent_v3(args, ev)
        s = v3_settings(args)
        eng = FrictionEngineV3(ev, opp, s, trees, args.opening_weight)
        d = eng.choose(chess.Board(args.fen))
    if args.json:
        print(json.dumps(d.to_dict(), indent=2)); return
    if args.elite:
        print(f"ELITE preset: cap {s.cap_cp}cp/{100*s.cap_wp:.1f}%, root depth {s.root_depth}, reply depth {s.reply_depth}, "
              f"{s.root_multipv} candidates, plies {s.plies}")
    print(f"Chosen: {d.san}   (Stockfish best: {d.best_san})   {d.seconds:.1f}s, {d.engine_calls} engine calls")
    if d.book_now:
        print(f"Opponent in book: {d.book_now['opponent_in_book']}  (seen {d.book_now['visits']} games, "
              f"familiarity {d.book_now['familiarity']})  earliest sound exit: {d.book_now['earliest_exit']}")
    print(f"{'move':<8}{'cp':>6}{'loss':>6}{'sound':>7}{'gain%':>7}{'blund%':>8}{'book':>6}{'diff':>6}{'score':>8}   likely replies")
    for c in d.candidates:
        o, df = d.opening.get(c.uci), d.difficulty.get(c.uci)
        bk = "-" if not o else ("in" if o["in_book"] else "OUT")
        dv = "-" if not df else f"{df['combined']:.2f}"
        reps = ", ".join(f"{r.san} {r.prob:.0%}" for r in c.replies[:4])
        print(f"{c.san:<8}{c.cp:>6}{c.cp_loss:>6}{'yes' if c.sound else 'no':>7}"
              f"{100*c.gain:>7.1f}{100*c.blunder_prob:>8.1f}{bk:>6}{dv:>6}{c.score:>8.3f}   {reps}")


if __name__ == "__main__":
    main()
