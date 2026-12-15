"""The v2 engine in the web app: game list, jump to a position, friction move + risk (scripted Stockfish and model)."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import chess

import app as web_app
import v2_web

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v2" / "tests"))
from test_friction_v2 import ScriptedEvaluator, ScriptedModel  # noqa: E402

PGN = """[Event "t"]
[Date "2026.01.01"]
[White "Target"]
[Black "Someone"]
[WhiteElo "1500"]
[BlackElo "1600"]
[TimeControl "180+2"]
[Result "1-0"]

1. e4 {[%clk 0:03:00]} e5 {[%clk 0:02:59]} 2. Nf3 {[%clk 0:02:55]} Nc6 {[%clk 0:02:50]} 1-0

[Event "t"]
[Date "2026.02.01"]
[White "Other"]
[Black "target"]
[WhiteElo "1700"]
[BlackElo "1520"]
[TimeControl "600"]
[Result "0-1"]

1. d4 d5 2. c4 0-1
"""


class TestAppV2(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        folder = Path(self.tmp.name)
        (folder / "Target_combined.pgn").write_text(PGN)
        an = v2_web.V2Analyzer(folder)
        an._ev = ScriptedEvaluator()
        # e4 e5 Nf3 Nc6 -> model: after our move the target replies; make one reply a likely blunder
        an._opponent = lambda *a, **k: ScriptedModel({})
        web_app.SESSION.v2 = an
        web_app.SESSION.board = chess.Board()
        web_app.SESSION.san_history = []
        web_app.SESSION.last_v2 = None
        web_app.SESSION.engine_version = "v2"
        web_app.SESSION.ai_enabled = False
        self.client = web_app.app.test_client()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_games_list_newest_first_and_default_player(self) -> None:
        res = self.client.post("/api/v2/games", json={"pgn": "Target_combined.pgn"})
        data = res.get_json()
        self.assertEqual(res.status_code, 200, data)
        self.assertEqual(data["count"], 2)
        self.assertEqual(data["v2_cfg"]["player"], "Target")
        self.assertEqual(data["games"][0]["idx"], 1)            # newest first
        self.assertEqual(data["games"][0]["color"], "black")
        self.assertEqual(data["median_elo"], 1510)

    def test_position_sets_board_ratings_clocks(self) -> None:
        self.client.post("/api/v2/games", json={"pgn": "Target_combined.pgn"})
        res = self.client.post("/api/v2/position", json={"pgn": "Target_combined.pgn", "game": 0, "ply": 3})
        data = res.get_json()
        self.assertEqual(data["history"], ["e4", "e5", "Nf3"])
        self.assertEqual(data["turn"], "black")
        self.assertEqual(data["human_color"], "black")           # you are the side to move
        c = data["v2_cfg"]
        self.assertEqual((c["opp_elo"], c["my_elo"], c["tc"]), (1500, 1600, "180+2"))
        self.assertEqual((c["opp_clock"], c["my_clock"]), (175.0, 179.0))
        self.assertIsNone(data["notice"])
        # at ply 2 it is the target's own move: warn
        data = self.client.post("/api/v2/position", json={"pgn": "Target_combined.pgn", "game": 0, "ply": 2}).get_json()
        self.assertIn("Target's move", data["notice"])

    def test_analyze_returns_move_risk_and_arrow(self) -> None:
        res = self.client.post("/api/v2/analyze", json={"pgn": "", "depth": "fast"})
        data = res.get_json()
        self.assertIsNone(data["error"], data["error"])
        r = data["v2_result"]
        self.assertIn(r["move"], data["legal_moves"])
        self.assertIn(r["risk"], ("low", "medium", "high")); self.assertIn("risk_prob", r)
        self.assertIn("<line", data["svg"])                      # arrow drawn on the board
        self.assertTrue(any(c["uci"] == r["move"] and c["sound"] for c in r["candidates"]))

    def test_autoplay_uses_v2(self) -> None:
        res = self.client.post("/api/move", json={"move": "e4", "ai_enabled": True})
        data = res.get_json()
        self.assertIsNone(data["error"], data["error"])
        self.assertEqual(len(data["history"]), 2)
        self.assertTrue(data["v2_result"]["played"])

    def test_risk_band(self) -> None:
        self.assertEqual([v2_web.risk_band(x) for x in (0.0, 0.049, 0.05, 0.149, 0.15, 1.0)],
                         ["low", "low", "medium", "medium", "high", "high"])


if __name__ == "__main__":
    unittest.main()
