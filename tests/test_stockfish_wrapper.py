"""Unit tests for stockfish_wrapper.py (mocking UCI engine I/O)."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import chess
import chess.engine

from stockfish_wrapper import (
    MATE_SCORE_BASE,
    StockfishEvaluator,
    _coerce_board,
    _extract_scores,
    get_scored_moves,
)


class TestStockfishWrapper(unittest.TestCase):
    def test_coerce_board_accepts_board_and_fen(self) -> None:
        b1 = _coerce_board(chess.STARTING_FEN)
        self.assertEqual(b1.fen(), chess.STARTING_FEN)
        b2 = _coerce_board(b1)
        self.assertEqual(b2.fen(), chess.STARTING_FEN)

    def test_coerce_board_rejects_invalid_fen(self) -> None:
        with self.assertRaises(ValueError):
            _coerce_board("not a valid fen")

    def test_extract_scores_centipawns_and_mate(self) -> None:
        cp_score = chess.engine.PovScore(chess.engine.Cp(42), chess.WHITE)
        cp, mate_in, eff, text = _extract_scores(cp_score)
        self.assertEqual((cp, mate_in, eff, text), (42, None, 42, "+0.42"))

        mate_score = chess.engine.PovScore(chess.engine.Mate(2), chess.WHITE)
        cp, mate_in, eff, text = _extract_scores(mate_score)
        self.assertIsNone(cp)
        self.assertEqual(mate_in, 2)
        self.assertEqual(eff, MATE_SCORE_BASE - 200)
        self.assertEqual(text, "#2")

        mated_score = chess.engine.PovScore(chess.engine.Mate(-3), chess.WHITE)
        cp, mate_in, eff, text = _extract_scores(mated_score)
        self.assertIsNone(cp)
        self.assertEqual(mate_in, -3)
        self.assertEqual(eff, -(MATE_SCORE_BASE - 300))
        self.assertEqual(text, "-#3")

    @patch("stockfish_wrapper.find_stockfish_path", return_value=Path("/fake/stockfish"))
    @patch("stockfish_wrapper.chess.engine.SimpleEngine.popen_uci")
    def test_get_scored_moves_sorts_and_formats(
        self, mock_popen: MagicMock, _mock_find: MagicMock
    ) -> None:
        mock_engine = MagicMock()
        mock_popen.return_value = mock_engine
        mock_engine.analyse.return_value = [
            {
                "pv": [chess.Move.from_uci("d2d4"), chess.Move.from_uci("d7d5")],
                "score": chess.engine.PovScore(chess.engine.Cp(25), chess.WHITE),
                "depth": 15,
            },
            {
                "pv": [chess.Move.from_uci("e2e4"), chess.Move.from_uci("e7e5")],
                "score": chess.engine.PovScore(chess.engine.Cp(35), chess.WHITE),
                "depth": 15,
            },
            {
                "pv": [chess.Move.from_uci("g1f3"), chess.Move.from_uci("g8f6")],
                "score": chess.engine.PovScore(chess.engine.Cp(20), chess.WHITE),
                "depth": 15,
            },
        ]

        results = get_scored_moves(chess.STARTING_FEN, limit=3, depth=15)
        self.assertEqual([r.san for r in results], ["e4", "d4", "Nf3"])
        self.assertEqual(results[0].centipawns, 35)
        self.assertEqual(results[0].score_str, "+0.35")
        mock_engine.quit.assert_called_once()

    @patch("stockfish_wrapper.find_stockfish_path", return_value=Path("/fake/stockfish"))
    @patch("stockfish_wrapper.chess.engine.SimpleEngine.popen_uci")
    def test_game_over_returns_empty(
        self, mock_popen: MagicMock, _mock_find: MagicMock
    ) -> None:
        mock_engine = MagicMock()
        mock_popen.return_value = mock_engine
        # Fool's mate position
        board = chess.Board()
        for uci in ["f2f3", "e7e5", "g2g4", "d8h4"]:
            board.push_uci(uci)

        with StockfishEvaluator() as sf:
            results = sf.get_scored_moves(board, limit=3)
        self.assertEqual(results, [])
        mock_engine.analyse.assert_not_called()


if __name__ == "__main__":
    unittest.main()
