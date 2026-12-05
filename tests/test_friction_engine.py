"""Unit tests for friction_engine.py."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock

import chess

from friction_engine import (
    compute_discomfort_metric,
    load_weakness_profile,
    select_friction_move,
    simulate_game,
)
from stockfish_wrapper import ScoredMove


def _make_scored(board: chess.Board, uci: str, cp: int | None = None, mate_in: int | None = None) -> ScoredMove:
    move = chess.Move.from_uci(uci)
    if mate_in is not None:
        sign = 1 if mate_in > 0 else -1
        eff = sign * (100_000 - abs(mate_in) * 100)
        score_str = f"#{mate_in}" if mate_in > 0 else f"-#{abs(mate_in)}"
    else:
        assert cp is not None
        eff = cp
        score_str = f"{cp / 100:+.2f}"
    return ScoredMove(
        move=move,
        uci=uci,
        san=board.san(move),
        centipawns=cp,
        mate_in=mate_in,
        effective_cp=eff,
        score_str=score_str,
        pv=[uci],
        depth=14,
    )


class TestFrictionEngine(unittest.TestCase):
    def setUp(self) -> None:
        # Synthetic profile: opponent struggles heavily in closed / locked_center
        # positions and does well in open / open_center positions.
        self.profile = {
            "player": "SyntheticOpponent",
            "overall": {"discomfort_score": 0.35},
            "weaknesses": {
                "pawn_structures": [
                    {"name": "closed", "discomfort_score": 0.85},
                    {"name": "semi_open", "discomfort_score": 0.30},
                    {"name": "open", "discomfort_score": 0.15},
                ],
                "center_types": [
                    {"name": "locked_center", "discomfort_score": 0.85},
                    {"name": "mobile_center", "discomfort_score": 0.30},
                    {"name": "open_center", "discomfort_score": 0.15},
                ],
                "castling_scenarios": [
                    {"name": "same_side", "discomfort_score": 0.40},
                    {"name": "opposite_side", "discomfort_score": 0.60},
                    {"name": "uncastled_or_mixed", "discomfort_score": 0.35},
                ],
                "game_phases": [
                    {"name": "opening", "discomfort_score": 0.30},
                    {"name": "middlegame", "discomfort_score": 0.45},
                    {"name": "endgame", "discomfort_score": 0.65},
                ],
                "tactical_traits": [
                    {"name": "queens_kept_past_move_12", "discomfort_score": 0.40},
                    {"name": "queens_traded_early", "discomfort_score": 0.25},
                ],
            },
        }

    def test_selects_high_discomfort_move_within_safety_threshold(self) -> None:
        # French Advance structure: White can play e4-e5 (locking center) or exd5 (opening)
        board = chess.Board("rnbqkbnr/ppp2ppp/4p3/3p4/3PP3/8/PPP2PPP/RNBQKBNR w KQkq - 0 3")
        mock_eval = MagicMock()
        mock_eval.get_scored_moves.return_value = [
            _make_scored(board, "e4d5", cp=30),  # Best objective, opens center
            _make_scored(board, "e4e5", cp=15),  # 15cp lower, locks center (high friction)
        ]

        decision = select_friction_move(
            board,
            self.profile,
            mock_eval,
            discomfort_weight=200.0,
            max_eval_drop_cp=50,
        )
        self.assertEqual(decision.chosen.scored_move.san, "e5")
        self.assertTrue(decision.chosen.is_safe)

    def test_rejects_unsafe_blunder_even_with_high_discomfort(self) -> None:
        board = chess.Board("rnbqkbnr/ppp2ppp/4p3/3p4/3PP3/8/PPP2PPP/RNBQKBNR w KQkq - 0 3")
        mock_eval = MagicMock()
        mock_eval.get_scored_moves.return_value = [
            _make_scored(board, "e4d5", cp=30),
            _make_scored(board, "e4e5", cp=-150),  # Exceeds max_eval_drop_cp=50
        ]

        decision = select_friction_move(
            board,
            self.profile,
            mock_eval,
            discomfort_weight=500.0,
            max_eval_drop_cp=50,
        )
        self.assertEqual(decision.chosen.scored_move.san, "exd5")
        self.assertEqual([c.scored_move.san for c in decision.candidates], ["exd5"])
        self.assertEqual(decision.chosen.eval_drop_cp, 0)

    def test_strict_50cp_cap_cannot_be_bypassed(self) -> None:
        board = chess.Board("rnbqkbnr/ppp2ppp/4p3/3p4/3PP3/8/PPP2PPP/RNBQKBNR w KQkq - 0 3")
        mock_eval = MagicMock()
        mock_eval.get_scored_moves.return_value = [
            _make_scored(board, "e4d5", cp=30),   # 0 cp loss
            _make_scored(board, "e4e5", cp=-21),  # 51 cp loss -> must be discarded
        ]

        decision = select_friction_move(
            board,
            self.profile,
            mock_eval,
            discomfort_weight=500.0,
            max_eval_drop_cp=200,  # Attempt to pass >50 cp must still be capped at 50
        )
        self.assertEqual(decision.chosen.scored_move.san, "exd5")
        self.assertEqual(len(decision.candidates), 1)

    def test_loads_phase1_weakness_profile_and_computes_discomfort(self) -> None:
        profile = load_weakness_profile("weakness_profile.json")
        board = chess.Board()
        metric, breakdown = compute_discomfort_metric(board, profile, chess.BLACK)
        self.assertGreater(metric, 0.0)
        self.assertLessEqual(metric, 1.0)
        self.assertIn("pawn_structure:closed", breakdown)

    def test_simulate_game_runs_multiple_plies(self) -> None:
        mock_eval = MagicMock()

        def fake_scored(board: chess.Board, limit: int = 3, **_kwargs: object) -> list[ScoredMove]:
            moves = list(board.legal_moves)[:limit]
            return [_make_scored(board, m.uci(), cp=20 - idx * 5) for idx, m in enumerate(moves)]

        mock_eval.get_scored_moves.side_effect = fake_scored

        game = simulate_game(
            self.profile,
            mock_eval,
            max_plies=4,
            num_candidates=3,
        )
        moves_played = list(game.mainline_moves())
        self.assertEqual(len(moves_played), 4)


if __name__ == "__main__":
    unittest.main()
