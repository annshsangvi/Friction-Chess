"""Advisor Mode for Friction Chess.

Evaluates legal moves for the current side to move against an opponent's
weakness_profile.json, applies the safety guard filter, and outputs a ranked
list of recommended moves maximizing psychological friction.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import chess

from friction_engine import (
    EvaluatedCandidate,
    FrictionDecision,
    load_weakness_profile,
    select_friction_move,
)
from stockfish_wrapper import StockfishEvaluator


def recommend_moves(
    board_or_fen: chess.Board | str,
    profile: dict[str, Any],
    evaluator: StockfishEvaluator,
    *,
    num_candidates: int = 5,
    depth: int | None = 14,
    time_limit: float | None = None,
    discomfort_weight: float = 100.0,
    max_eval_drop_cp: int = 50,
) -> tuple[FrictionDecision, list[EvaluatedCandidate]]:
    """Evaluate candidates and return (decision, ranked_candidates).

    `ranked_candidates` places SAFE moves first (sorted by highest total_score),
    followed by UNSAFE moves (sorted by highest total_score).
    """
    decision = select_friction_move(
        board_or_fen,
        profile,
        evaluator,
        num_candidates=num_candidates,
        depth=depth,
        time_limit=time_limit,
        discomfort_weight=discomfort_weight,
        max_eval_drop_cp=max_eval_drop_cp,
    )
    ranked = sorted(
        decision.candidates,
        key=lambda c: (c.is_safe, c.total_score),
        reverse=True,
    )
    return decision, ranked


def format_recommendations_table(
    ranked: list[EvaluatedCandidate],
    target_player: str,
    fen: str,
) -> str:
    """Format ranked advisor recommendations as a clean terminal table."""
    lines = [
        f"Advisor Mode — Target Opponent: {target_player}",
        f"FEN: {fen}",
        "",
        f"{'Rank':<5} {'Move':<11} {'Status':<8} {'Total':>9} {'Obj Eval':>9} {'Drop':>7} {'Discomfort':>11}",
        "-" * 66,
    ]
    for idx, c in enumerate(ranked, start=1):
        status = "SAFE" if c.is_safe else "UNSAFE"
        move_lbl = f"{c.scored_move.san} ({c.scored_move.uci})"
        lines.append(
            f"{idx:<5} {move_lbl:<11} {status:<8} "
            f"{c.total_score:>9.2f} {c.scored_move.score_str:>9} "
            f"{c.eval_drop_cp:>5}cp {c.discomfort_metric:>11.4f}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Friction Chess Advisor: recommend moves to exploit an opponent's weakness profile."
    )
    parser.add_argument(
        "--fen",
        type=str,
        default=chess.STARTING_FEN,
        help="FEN string to analyze (defaults to standard starting position).",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default="weakness_profile.json",
        help="Path to opponent weakness_profile.json (default: weakness_profile.json).",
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
    args = parser.parse_args()

    profile = load_weakness_profile(Path(args.profile))
    with StockfishEvaluator(engine_path=args.engine) as evaluator:
        decision, ranked = recommend_moves(
            args.fen,
            profile,
            evaluator,
            num_candidates=args.candidates,
            depth=args.depth,
            discomfort_weight=args.weight,
            max_eval_drop_cp=args.max_drop,
        )

    print(
        format_recommendations_table(
            ranked,
            target_player=profile.get("player", "Unknown"),
            fen=args.fen,
        )
    )
    print(
        f"\nTop Recommended Move: {decision.chosen.scored_move.san} "
        f"(Total={decision.chosen.total_score:.2f}, "
        f"Eval={decision.chosen.scored_move.score_str}, "
        f"Discomfort={decision.chosen.discomfort_metric:.4f})"
    )


if __name__ == "__main__":
    main()
