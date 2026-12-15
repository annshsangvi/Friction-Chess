"""Unit tests for the Phase 4 Flask app (app.py)."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

import chess

import app as web_app
from stockfish_wrapper import ScoredMove


def _fake_scored_moves(board: chess.Board, limit: int = 5, **_kwargs: object) -> list[ScoredMove]:
    moves = list(board.legal_moves)[:limit]
    return [
        ScoredMove(
            move=m,
            uci=m.uci(),
            san=board.san(m),
            centipawns=25 - idx * 5,
            mate_in=None,
            effective_cp=25 - idx * 5,
            score_str=f"{(25 - idx * 5) / 100:+.2f}",
            pv=[m.uci()],
            depth=12,
        )
        for idx, m in enumerate(moves)
    ]


class TestApp(unittest.TestCase):
    def setUp(self) -> None:
        self.client = web_app.app.test_client()
        web_app.SESSION.board = chess.Board()
        web_app.SESSION.san_history = []
        web_app.SESSION.human_color = chess.WHITE
        web_app.SESSION.ai_enabled = False
        web_app.SESSION.engine_version = "v1"   # these tests cover the old engine
        web_app.SESSION.advisor_mode = False
        web_app.SESSION.last_telemetry = None
        web_app.SESSION.last_recommendations = None

    def test_index_and_state_routes(self) -> None:
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"Friction Chess Controls", res.data)

        state_res = self.client.get("/api/state")
        self.assertEqual(state_res.status_code, 200)
        data = state_res.get_json()
        self.assertIn("<svg", data["svg"])
        self.assertEqual(data["turn"], "white")

    def test_move_telemetry_and_undo(self) -> None:
        mock_eval = MagicMock()
        mock_eval.get_scored_moves.side_effect = _fake_scored_moves

        with patch.object(web_app.SESSION, "get_evaluator", return_value=mock_eval):
            move_res = self.client.post("/api/move", json={"move": "e4", "ai_enabled": True})
            self.assertEqual(move_res.status_code, 200)
            data = move_res.get_json()
            self.assertIsNone(data["error"])
            self.assertTrue(data["ai_enabled"])
            self.assertEqual(len(data["history"]), 2)
            self.assertIsNotNone(data["telemetry"])
            self.assertGreaterEqual(len(data["telemetry"]["candidates"]), 1)

            undo_res = self.client.post("/api/undo", json={})
            self.assertEqual(undo_res.status_code, 200)
            undo_data = undo_res.get_json()
            self.assertEqual(undo_data["history"], [])

    def test_manual_mode_when_ai_disabled(self) -> None:
        with patch.object(web_app.SESSION, "get_evaluator") as mock_get_eval:
            r1 = self.client.post("/api/move", json={"move": "e4", "ai_enabled": False})
            d1 = r1.get_json()
            self.assertIsNone(d1["error"])
            self.assertFalse(d1["ai_enabled"])
            self.assertEqual(d1["history"], ["e4"])
            self.assertEqual(d1["turn"], "black")

            r2 = self.client.post("/api/move", json={"move": "e5", "ai_enabled": False})
            d2 = r2.get_json()
            self.assertIsNone(d2["error"])
            self.assertEqual(d2["history"], ["e4", "e5"])
            self.assertEqual(d2["turn"], "white")
            mock_get_eval.assert_not_called()

    def test_multi_profile_discovery_and_switching(self) -> None:
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            p1 = {"player": "Alpha", "overall": {"discomfort_score": 0.4}, "weaknesses": {}}
            p2 = {"player": "Beta", "overall": {"discomfort_score": 0.6}, "weaknesses": {}}
            (tmp_dir / "Alpha_profile.json").write_text(json.dumps(p1), encoding="utf-8")
            (tmp_dir / "Beta_profile.json").write_text(json.dumps(p2), encoding="utf-8")
            (tmp_dir / "unrelated.json").write_text("{}", encoding="utf-8")

            with patch.object(web_app, "WORKSPACE_DIR", tmp_dir):
                res = self.client.get("/api/profiles")
                self.assertEqual(res.status_code, 200)
                pdata = res.get_json()
                self.assertEqual(pdata["profiles"], ["Alpha_profile.json", "Beta_profile.json"])

                switch_res = self.client.post(
                    "/api/settings", json={"profile_path": "Beta_profile.json"}
                )
                sdata = switch_res.get_json()
                self.assertIsNone(sdata["error"])
                self.assertEqual(sdata["profile_player"], "Beta")
                self.assertEqual(sdata["profile_path"], "Beta_profile.json")


if __name__ == "__main__":
    unittest.main()
