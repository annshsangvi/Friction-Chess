"""Phase 3: Friction Scoring & Move Selection Engine.

Combines the opponent weakness profile (Phase 1) with Stockfish candidate
evaluations (Phase 2) to select moves that maximize psychological discomfort
within an objective safety threshold.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chess
import chess.pgn

from pgn_profiler import (
    _classify_phase,
    _classify_structure,
    _detect_castling_side,
    _has_iqp,
)
from stockfish_wrapper import ScoredMove, StockfishEvaluator

STRICT_MAX_CPL_LOSS = 50

# Relative weights for how strongly each matched trait contributes to Discomfort Metric
TRAIT_WEIGHTS = {
    "pawn_structure": 0.30,
    "center_type": 0.25,
    "game_phase": 0.20,
    "castling_scenario": 0.15,
    "tactical_trait": 0.10,
}


@dataclass(frozen=True)
class EvaluatedCandidate:
    """A legal candidate move annotated with objective and friction scores."""

    scored_move: ScoredMove
    is_safe: bool
    eval_drop_cp: int
    discomfort_metric: float
    total_score: float
    matched_traits: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.scored_move.to_dict(),
            "is_safe": self.is_safe,
            "eval_drop_cp": self.eval_drop_cp,
            "cpl_loss": self.eval_drop_cp,
            "discomfort_metric": round(self.discomfort_metric, 4),
            "total_score": round(self.total_score, 2),
            "matched_traits": {k: round(v, 4) for k, v in self.matched_traits.items()},
        }


@dataclass(frozen=True)
class FrictionDecision:
    """Final move selection output from the Friction Engine."""

    chosen: EvaluatedCandidate
    best_objective: ScoredMove
    candidates: list[EvaluatedCandidate]

    def to_dict(self) -> dict[str, Any]:
        return {
            "chosen_move": self.chosen.scored_move.san,
            "chosen_uci": self.chosen.scored_move.uci,
            "best_objective_move": self.best_objective.san,
            "chosen_eval": self.chosen.scored_move.score_str,
            "discomfort_metric": round(self.chosen.discomfort_metric, 4),
            "total_score": round(self.chosen.total_score, 2),
            "candidates": [c.to_dict() for c in self.candidates],
        }


def load_weakness_profile(profile_path: str | Path) -> dict[str, Any]:
    """Load a Phase 1 weakness_profile.json file."""
    path = Path(profile_path)
    if not path.is_file():
        raise FileNotFoundError(f"Weakness profile not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _build_lookup(entries: list[dict[str, Any]]) -> dict[str, float]:
    return {entry["name"]: float(entry["discomfort_score"]) for entry in entries}


def compute_discomfort_metric(
    board_after: chess.Board,
    profile: dict[str, Any],
    opponent_color: chess.Color,
) -> tuple[float, dict[str, float]]:
    """Score how closely `board_after` matches the opponent's weakness zones.

    Returns (discomfort_metric_in_0_1, matched_traits_breakdown).
    """
    weaknesses = profile.get("weaknesses", {})
    default_discomfort = float(profile.get("overall", {}).get("discomfort_score", 0.35))

    struct_map = _build_lookup(weaknesses.get("pawn_structures", []))
    center_map = _build_lookup(weaknesses.get("center_types", []))
    castling_map = _build_lookup(weaknesses.get("castling_scenarios", []))
    phase_map = _build_lookup(weaknesses.get("game_phases", []))
    trait_map = _build_lookup(weaknesses.get("tactical_traits", []))

    structure_type, center_type = _classify_structure(board_after)
    phase = _classify_phase(board_after, board_after.fullmove_number)

    w_side = _detect_castling_side(board_after.king(chess.WHITE))
    b_side = _detect_castling_side(board_after.king(chess.BLACK))
    if w_side and b_side:
        castling_scenario = "same_side" if w_side == b_side else "opposite_side"
    else:
        castling_scenario = "uncastled_or_mixed"

    queens_absent = (
        not board_after.pieces(chess.QUEEN, chess.WHITE)
        and not board_after.pieces(chess.QUEEN, chess.BLACK)
    )
    if queens_absent and board_after.fullmove_number <= 12:
        queen_trait = "queens_traded_early"
    else:
        queen_trait = "queens_kept_past_move_12"

    matched_traits: dict[str, float] = {
        f"pawn_structure:{structure_type}": struct_map.get(structure_type, default_discomfort),
        f"center_type:{center_type}": center_map.get(center_type, default_discomfort),
        f"game_phase:{phase}": phase_map.get(phase, default_discomfort),
        f"castling:{castling_scenario}": castling_map.get(castling_scenario, default_discomfort),
        f"trait:{queen_trait}": trait_map.get(queen_trait, default_discomfort),
    }

    weighted_sum = (
        TRAIT_WEIGHTS["pawn_structure"] * matched_traits[f"pawn_structure:{structure_type}"]
        + TRAIT_WEIGHTS["center_type"] * matched_traits[f"center_type:{center_type}"]
        + TRAIT_WEIGHTS["game_phase"] * matched_traits[f"game_phase:{phase}"]
        + TRAIT_WEIGHTS["castling_scenario"] * matched_traits[f"castling:{castling_scenario}"]
        + TRAIT_WEIGHTS["tactical_trait"] * matched_traits[f"trait:{queen_trait}"]
    )
    total_weight = sum(TRAIT_WEIGHTS.values())

    if _has_iqp(board_after, opponent_color) and "isolated_queen_pawn" in trait_map:
        iqp_score = trait_map["isolated_queen_pawn"]
        matched_traits["trait:isolated_queen_pawn"] = iqp_score
        weighted_sum += 0.10 * iqp_score
        total_weight += 0.10

    discomfort_metric = weighted_sum / total_weight
    return discomfort_metric, matched_traits


def _is_candidate_safe(
    candidate: ScoredMove,
    best: ScoredMove,
    max_eval_drop_cp: int,
) -> tuple[bool, int]:
    """Check whether `candidate` stays within `max_eval_drop_cp` (<= 50 cp) of `best`."""
    cpl_loss = best.effective_cp - candidate.effective_cp
    strict_cap = min(max_eval_drop_cp, STRICT_MAX_CPL_LOSS)

    # Never walk into a forced mate if a non-mated move exists
    if candidate.mate_in is not None and candidate.mate_in < 0:
        if best.mate_in is None or best.mate_in >= 0:
            return False, cpl_loss

    # Never throw away a forced mate for a non-mate move
    if best.mate_in is not None and best.mate_in > 0:
        if candidate.mate_in is None or candidate.mate_in <= 0:
            return False, cpl_loss

    return cpl_loss <= strict_cap, cpl_loss


def select_friction_move(
    board_or_fen: chess.Board | str,
    profile: dict[str, Any],
    evaluator: StockfishEvaluator,
    *,
    num_candidates: int = 5,
    depth: int | None = 15,
    time_limit: float | None = None,
    discomfort_weight: float = 100.0,
    max_eval_drop_cp: int = STRICT_MAX_CPL_LOSS,
) -> FrictionDecision:
    """Evaluate top moves and choose the one maximizing Friction Score safely.

    Strictly discards any candidate with cpl_loss > 50 cp compared to the best
    move, falling back to the absolute best move (0 cp loss) if needed.
    Total Score = Objective Evaluation (cp) + (Discomfort Weight * Discomfort Metric)
    """
    board = (
        board_or_fen.copy(stack=False)
        if isinstance(board_or_fen, chess.Board)
        else chess.Board(board_or_fen)
    )
    scored_moves = evaluator.get_scored_moves(
        board,
        limit=num_candidates,
        depth=depth,
        time_limit=time_limit,
    )
    if not scored_moves:
        raise ValueError("No legal moves available in the given position.")

    best_objective = max(scored_moves, key=lambda m: m.effective_cp)
    opponent_color = not board.turn
    strict_cap = min(max_eval_drop_cp, STRICT_MAX_CPL_LOSS)
    safe_candidates: list[EvaluatedCandidate] = []
    best_evaluated: EvaluatedCandidate | None = None

    for sm in scored_moves:
        is_safe, cpl_loss = _is_candidate_safe(sm, best_objective, strict_cap)
        is_best = sm.uci == best_objective.uci
        # Strict 50 cp filter: discard any alternative move with cpl_loss > 50
        if not is_safe and not is_best:
            continue

        sim_board = board.copy(stack=False)
        sim_board.push(sm.move)
        discomfort_metric, matched_traits = compute_discomfort_metric(
            sim_board,
            profile,
            opponent_color=opponent_color,
        )
        total_score = sm.effective_cp + (discomfort_weight * discomfort_metric)

        candidate = EvaluatedCandidate(
            scored_move=sm,
            is_safe=is_safe or is_best,
            eval_drop_cp=cpl_loss,
            discomfort_metric=discomfort_metric,
            total_score=total_score,
            matched_traits=matched_traits,
        )
        if is_best:
            best_evaluated = candidate
        if is_safe:
            safe_candidates.append(candidate)

    # Safe fallback to the absolute best move (0 cp loss) if no alternative passes
    if not safe_candidates:
        assert best_evaluated is not None
        safe_candidates = [best_evaluated]

    chosen = max(safe_candidates, key=lambda c: c.total_score)
    return FrictionDecision(
        chosen=chosen,
        best_objective=best_objective,
        candidates=safe_candidates,
    )


def simulate_game(
    profile: dict[str, Any],
    evaluator: StockfishEvaluator,
    *,
    start_fen: str = chess.STARTING_FEN,
    friction_color: chess.Color = chess.WHITE,
    max_plies: int = 30,
    num_candidates: int = 5,
    depth: int | None = 12,
    discomfort_weight: float = 100.0,
    max_eval_drop_cp: int = 50,
) -> chess.pgn.Game:
    """Simulate a game: Friction Engine vs. pure Stockfish (top objective move)."""
    board = chess.Board(start_fen)
    game = chess.pgn.Game()
    game.setup(board)
    game.headers["Event"] = "Friction Chess Simulation"
    game.headers["White"] = (
        "FrictionEngine" if friction_color == chess.WHITE else profile.get("player", "Opponent")
    )
    game.headers["Black"] = (
        "FrictionEngine" if friction_color == chess.BLACK else profile.get("player", "Opponent")
    )
    node: chess.pgn.GameNode = game

    for ply in range(1, max_plies + 1):
        if board.is_game_over():
            break

        if board.turn == friction_color:
            decision = select_friction_move(
                board,
                profile,
                evaluator,
                num_candidates=num_candidates,
                depth=depth,
                discomfort_weight=discomfort_weight,
                max_eval_drop_cp=max_eval_drop_cp,
            )
            chosen_move = decision.chosen.scored_move.move
            tag = (
                f"[Friction] {decision.chosen.scored_move.san} "
                f"(eval={decision.chosen.scored_move.score_str}, "
                f"discomfort={decision.chosen.discomfort_metric:.3f}, "
                f"total={decision.chosen.total_score:.1f}; "
                f"top_obj={decision.best_objective.san})"
            )
        else:
            top = evaluator.get_scored_moves(board, limit=1, depth=depth)
            chosen_move = top[0].move
            tag = f"[Opponent] {top[0].san} (eval={top[0].score_str})"

        print(f"Ply {ply:>2}: {tag}")
        board.push(chosen_move)
        node = node.add_variation(chosen_move)

    game.headers["Result"] = board.result() if board.is_game_over() else "*"
    return game


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Friction Chess Engine: select or simulate moves using an opponent weakness profile."
    )
    parser.add_argument(
        "--profile",
        type=str,
        default="weakness_profile.json",
        help="Path to Phase 1 weakness_profile.json (default: weakness_profile.json).",
    )
    parser.add_argument(
        "--fen",
        type=str,
        default=chess.STARTING_FEN,
        help="FEN string to analyze or start simulation from.",
    )
    parser.add_argument(
        "--candidates",
        type=int,
        default=5,
        help="Number of top Stockfish candidate moves to evaluate (default: 5).",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=14,
        help="Stockfish search depth (default: 14).",
    )
    parser.add_argument(
        "--weight",
        type=float,
        default=100.0,
        help="Discomfort weight in centipawn-equivalents (default: 100.0).",
    )
    parser.add_argument(
        "--max-drop",
        type=int,
        default=50,
        help="Max allowed centipawn drop from best objective move (default: 50).",
    )
    parser.add_argument(
        "--engine",
        type=str,
        default=None,
        help="Optional explicit path to Stockfish binary.",
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Run a multi-ply game simulation instead of single-position evaluation.",
    )
    parser.add_argument(
        "--plies",
        type=int,
        default=20,
        help="Number of plies to simulate when --simulate is set (default: 20).",
    )
    parser.add_argument(
        "--color",
        choices=["white", "black"],
        default="white",
        help="Side played by the Friction Engine in --simulate mode (default: white).",
    )
    args = parser.parse_args()

    profile = load_weakness_profile(args.profile)

    with StockfishEvaluator(engine_path=args.engine) as evaluator:
        if args.simulate:
            friction_color = chess.WHITE if args.color == "white" else chess.BLACK
            game = simulate_game(
                profile,
                evaluator,
                start_fen=args.fen,
                friction_color=friction_color,
                max_plies=args.plies,
                num_candidates=args.candidates,
                depth=args.depth,
                discomfort_weight=args.weight,
                max_eval_drop_cp=args.max_drop,
            )
            print("\nSimulated PGN:")
            print(game)
        else:
            decision = select_friction_move(
                args.fen,
                profile,
                evaluator,
                num_candidates=args.candidates,
                depth=args.depth,
                discomfort_weight=args.weight,
                max_eval_drop_cp=args.max_drop,
            )
            print(f"Target Opponent: {profile.get('player', 'Unknown')}")
            print(f"FEN: {args.fen}")
            print(
                f"Chosen Move: {decision.chosen.scored_move.san} "
                f"(eval={decision.chosen.scored_move.score_str}, "
                f"discomfort={decision.chosen.discomfort_metric:.4f}, "
                f"total={decision.chosen.total_score:.2f})"
            )
            print("\nCandidate Breakdown:")
            for idx, c in enumerate(decision.candidates, start=1):
                safe_flag = "SAFE" if c.is_safe else "UNSAFE"
                print(
                    f"  {idx}. {c.scored_move.san:<6} [{safe_flag:<6}] "
                    f"eval={c.scored_move.score_str:<7} drop={c.eval_drop_cp:>3}cp  "
                    f"discomfort={c.discomfort_metric:.4f}  total={c.total_score:>7.2f}"
                )


if __name__ == "__main__":
    main()
