"""Unit tests for download_opponent.py and web UI integration."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import app as web_app
from download_opponent import download_and_profile_opponent

SAMPLE_LICHESS_PGN = """[Event "Rated Blitz game"]
[Site "https://lichess.org/abc123"]
[White "TestHero"]
[Black "Opp1"]
[Result "1-0"]
[ECO "C50"]
[Opening "Italian Game"]

1. e4 e5 2. Nf3 Nc6 3. Bc4 Bc5 4. O-O Nf6 5. d3 d6 1-0
"""

SAMPLE_CHESSCOM_PGN = """[Event "Live Chess"]
[Site "Chess.com"]
[White "Opp2"]
[Black "TestHero"]
[Result "0-1"]
[ECO "C02"]
[Opening "French Defense"]

1. e4 e6 2. d4 d5 3. e5 c5 4. c3 Nc6 5. Nf3 Qb6 0-1
"""


class TestDownloadOpponent(unittest.TestCase):
    def test_combines_lichess_and_chesscom_and_profiles(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            messages: list[str] = []

            with (
                patch(
                    "download_opponent.fetch_lichess_pgn",
                    return_value=(SAMPLE_LICHESS_PGN.strip(), 1, None),
                ),
                patch(
                    "download_opponent.fetch_chesscom_pgn",
                    return_value=(SAMPLE_CHESSCOM_PGN.strip(), 1, None),
                ),
            ):
                result = download_and_profile_opponent(
                    "TestHero",
                    output_dir=tmp_dir,
                    progress_cb=messages.append,
                )

            self.assertEqual(result["total_games"], 2)
            self.assertEqual(result["games_analyzed"], 2)
            self.assertTrue((tmp_dir / "TestHero_combined.pgn").is_file())
            profile_file = tmp_dir / "TestHero_profile.json"
            self.assertTrue(profile_file.is_file())
            loaded = json.loads(profile_file.read_text(encoding="utf-8"))
            self.assertEqual(loaded["player"], "TestHero")
            self.assertIn("Profile updated successfully!", messages)

    def test_continues_when_missing_on_one_platform(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            with (
                patch(
                    "download_opponent.fetch_lichess_pgn",
                    return_value=("", 0, "Lichess: user 'TestHero' not found."),
                ),
                patch(
                    "download_opponent.fetch_chesscom_pgn",
                    return_value=(SAMPLE_CHESSCOM_PGN.strip(), 1, None),
                ),
            ):
                result = download_and_profile_opponent("TestHero", output_dir=tmp_dir)

            self.assertEqual(result["lichess_games"], 0)
            self.assertEqual(result["chesscom_games"], 1)
            self.assertEqual(len(result["warnings"]), 1)

    def test_raises_when_no_games_anywhere(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch(
                    "download_opponent.fetch_lichess_pgn",
                    return_value=("", 0, "Lichess: user 'Nobody' not found."),
                ),
                patch(
                    "download_opponent.fetch_chesscom_pgn",
                    return_value=("", 0, "Chess.com: user 'Nobody' not found."),
                ),
            ):
                with self.assertRaises(ValueError):
                    download_and_profile_opponent("Nobody", output_dir=tmp)

    def test_app_download_endpoint_updates_active_session(self) -> None:
        client = web_app.app.test_client()
        fake_profile = {
            "player": "StreamUser",
            "games_analyzed": 2,
            "overall": {"discomfort_score": 0.4},
            "weaknesses": {},
        }
        fake_result = {
            "username": "StreamUser",
            "pgn_path": "/tmp/StreamUser_combined.pgn",
            "profile_path": "/tmp/weakness_profile.json",
            "profile_filename": "weakness_profile.json",
            "lichess_games": 1,
            "chesscom_games": 1,
            "total_games": 2,
            "games_analyzed": 2,
            "warnings": [],
            "profile": fake_profile,
        }

        with patch("app.download_and_profile_opponent", return_value=fake_result):
            res = client.post("/api/download_opponent", json={"username": "StreamUser"})
            self.assertEqual(res.status_code, 200)
            data = res.get_json()
            self.assertEqual(data["profile_player"], "StreamUser")
            self.assertEqual(data["download_summary"]["total_games"], 2)


if __name__ == "__main__":
    unittest.main()
