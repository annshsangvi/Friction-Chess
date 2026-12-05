"""Unit tests for advisor.py and the /api/recommend route in app.py."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

import chess

import app as web_app
from advisor import format_recommendations_table, recommend_moves
from tests.test_friction_engine import _make_scored


class TestAdvisor(unittest.TestCase):
    def setUp(self) -> None:
        self.profile = {
            "player": "SyntheticOpponent",
            "overall": {"discomfort_score": 0.35},
            "weaknesses": {
                "pawn_structures": [
                    {"name": "closed", "discomfort_score": 0.85},
                    {"name": "semi_open", "discomfort_score": 0.30},
                ],
                "center_types": [
                    {"name": "locked_center", "discomfort_score": 0.85},
                    {"name": "open_center", "discomfort_score": 0.15},
                ],
                "castling_scenarios": [],
                "game_phases": [],
                "tactical_traits": [],
            },
        }

    def test_recommend_moves_ranks_safe_before_unsafe(self) -> None:
        board = chess.Board("rnbqkbnr/ppp2ppp/4p3/3p4/3PP3/8/PPP2PPP/RNBQKBNR w KQkq - 0 3")
        mock_eval = MagicMock()
        mock_eval.get_scored_moves.return_value = [
            _make_scored(board, "e4d5", cp=30),   # SAFE, lower discomfort
            _make_scored(board, "e4e5", cp=10),   # SAFE, higher discomfort -> should rank #1
            _make_scored(board, "d1h5", cp=-200), # UNSAFE blunder -> should rank last
        ]

        decision, ranked = recommend_moves(
            board,
            self.profile,
            mock_eval,
            discomfort_weight=200.0,
            max_eval_drop_cp=50,
        )
        self.assertEqual(decision.chosen.scored_move.san, "e5")
        # Qh5 (-200 cp, cpl_loss=230 > 50) must be discarded completely
        self.assertEqual([c.scored_move.san for c in ranked], ["e5", "exd5"])
        self.assertTrue(all(c.is_safe for c in ranked))

        table = format_recommendations_table(ranked, "SyntheticOpponent", board.fen())
        self.assertIn("SAFE", table)
        self.assertNotIn("Qh5", table)

    def test_app_recommend_endpoint(self) -> None:
        client = web_app.app.test_client()
        web_app.SESSION.board = chess.Board()
        web_app.SESSION.san_history = []
        web_app.SESSION.human_color = chess.WHITE
        web_app.SESSION.last_recommendations = None

        mock_eval = MagicMock()
        mock_eval.get_scored_moves.side_effect = lambda b, limit=5, **kw: [
            _make_scored(b, m.uci(), cp=25 - i * 5)
            for i, m in enumerate(list(b.legal_moves)[:limit])
        ]

        with patch.object(web_app.SESSION, "get_evaluator", return_value=mock_eval):
            res = client.post("/api/recommend", json={})
            self.assertEqual(res.status_code, 200)
            data = res.get_json()
            self.assertIsNone(data["error"])
            self.assertIsNotNone(data["recommendations"])
            self.assertGreaterEqual(len(data["recommendations"]["ranked"]), 1)

    def test_app_auto_advisor_toggle(self) -> None:
        client = web_app.app.test_client()
        web_app.SESSION.board = chess.Board()
        web_app.SESSION.san_history = []
        web_app.SESSION.human_color = chess.WHITE
        web_app.SESSION.ai_enabled = True
        web_app.SESSION.advisor_mode = False
        web_app.SESSION.last_recommendations = None

        mock_eval = MagicMock()
        mock_eval.get_scored_moves.side_effect = lambda b, limit=5, **kw: [
            _make_scored(b, m.uci(), cp=25 - i * 5)
            for i, m in enumerate(list(b.legal_moves)[:limit])
        ]

        with patch.object(web_app.SESSION, "get_evaluator", return_value=mock_eval):
            res = client.post("/api/settings", json={"advisor_mode": True})
            self.assertEqual(res.status_code, 200)
            data = res.get_json()
            self.assertTrue(data["advisor_mode"])
            self.assertIsNotNone(data["recommendations"])

            # Playing a move should auto-refresh recommendations after engine replies
            move_res = client.post("/api/move", json={"move": "e4"})
            move_data = move_res.get_json()
            self.assertTrue(move_data["advisor_mode"])
            self.assertIsNotNone(move_data["recommendations"])


if __name__ == "__main__":
    unittest.main()
