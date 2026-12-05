"""Phase 2: Stockfish Evaluator Wrapper for Friction Chess.

Wraps Stockfish via python-chess's UCI engine protocol to evaluate any legal
chess position (FEN or chess.Board) and return the top N legal moves with
centipawn / mate scores from the side-to-move's perspective.
"""

from __future__ import annotations

import argparse
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chess
import chess.engine

MATE_SCORE_BASE = 100_000


@dataclass(frozen=True)
class ScoredMove:
    """Represents a single candidate move evaluated by Stockfish."""

    move: chess.Move
    uci: str
    san: str
    centipawns: int | None
    mate_in: int | None
    effective_cp: int
    score_str: str
    pv: list[str]
    depth: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "uci": self.uci,
            "san": self.san,
            "centipawns": self.centipawns,
            "mate_in": self.mate_in,
            "effective_cp": self.effective_cp,
            "score_str": self.score_str,
            "pv": self.pv,
            "depth": self.depth,
        }


def find_stockfish_path(explicit_path: str | Path | None = None) -> Path:
    """Locate the Stockfish binary from explicit path, env var, workspace, or PATH."""
    candidates: list[Path] = []

    if explicit_path is not None:
        p = Path(explicit_path).expanduser()
        if p.is_file():
            return p
        raise FileNotFoundError(f"Stockfish binary not found at: {p}")

    env_path = os.environ.get("STOCKFISH_PATH")
    if env_path:
        candidates.append(Path(env_path).expanduser())

    workspace_root = Path(__file__).resolve().parent
    candidates.extend(
        [
            workspace_root / "bin" / "stockfish",
            workspace_root / "stockfish",
            Path("/opt/homebrew/bin/stockfish"),
            Path("/usr/local/bin/stockfish"),
        ]
    )

    which_path = shutil.which("stockfish")
    if which_path:
        candidates.append(Path(which_path))

    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate

    raise FileNotFoundError(
        "Stockfish binary not found. Install it with 'brew install stockfish' or "
        "place/symlink the binary at './bin/stockfish' or set STOCKFISH_PATH."
    )


def _coerce_board(board_or_fen: chess.Board | str) -> chess.Board:
    if isinstance(board_or_fen, chess.Board):
        return board_or_fen.copy(stack=False)
    if isinstance(board_or_fen, str):
        try:
            board = chess.Board(board_or_fen)
        except ValueError as exc:
            raise ValueError(f"Invalid FEN string: {board_or_fen!r}") from exc
        if not board.is_valid():
            raise ValueError(f"Illegal chess position for FEN: {board_or_fen!r}")
        return board
    raise TypeError(f"Expected chess.Board or FEN str, got {type(board_or_fen).__name__}")


def _extract_scores(pov_score: chess.engine.PovScore) -> tuple[int | None, int | None, int, str]:
    """Convert a python-chess PovScore to (cp, mate_in, effective_cp, score_str).

    All values are from the side-to-move's perspective (relative score).
    """
    rel = pov_score.relative
    if rel.is_mate():
        mate_moves = rel.mate()
        assert mate_moves is not None
        sign = 1 if mate_moves > 0 else -1
        effective_cp = sign * (MATE_SCORE_BASE - abs(mate_moves) * 100)
        score_str = f"#{mate_moves}" if mate_moves > 0 else f"-#{abs(mate_moves)}"
        return None, mate_moves, effective_cp, score_str

    cp = rel.score()
    assert cp is not None
    score_str = f"{cp / 100:+.2f}"
    return cp, None, cp, score_str


class StockfishEvaluator:
    """Reusable Stockfish UCI evaluator (recommended for multi-position loops)."""

    def __init__(
        self,
        engine_path: str | Path | None = None,
        threads: int = 1,
        hash_mb: int = 64,
    ) -> None:
        self.engine_path = find_stockfish_path(engine_path)
        self._threads = threads
        self._hash_mb = hash_mb
        self._engine: chess.engine.SimpleEngine | None = None

    def __enter__(self) -> StockfishEvaluator:
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def open(self) -> None:
        if self._engine is None:
            self._engine = chess.engine.SimpleEngine.popen_uci(str(self.engine_path))
            self._engine.configure({"Threads": self._threads, "Hash": self._hash_mb})

    def close(self) -> None:
        if self._engine is not None:
            self._engine.quit()
            self._engine = None

    def get_scored_moves(
        self,
        board_or_fen: chess.Board | str,
        limit: int = 3,
        *,
        depth: int | None = 15,
        time_limit: float | None = None,
    ) -> list[ScoredMove]:
        """Analyze `board_or_fen` and return the top `limit` legal moves."""
        if limit < 1:
            raise ValueError("limit must be >= 1")
        if self._engine is None:
            self.open()
        assert self._engine is not None

        board = _coerce_board(board_or_fen)
        legal_count = board.legal_moves.count()
        if legal_count == 0 or board.is_game_over():
            return []

        multipv = min(limit, legal_count)
        search_limit = chess.engine.Limit(depth=depth, time=time_limit)

        infos = self._engine.analyse(board, search_limit, multipv=multipv)
        if isinstance(infos, dict):
            infos = [infos]

        scored_moves: list[ScoredMove] = []
        for info in infos:
            pv_moves: list[chess.Move] = info.get("pv", [])
            if not pv_moves:
                continue
            move = pv_moves[0]
            score_obj = info.get("score")
            if score_obj is None:
                continue

            cp, mate_in, effective_cp, score_str = _extract_scores(score_obj)
            scored_moves.append(
                ScoredMove(
                    move=move,
                    uci=move.uci(),
                    san=board.san(move),
                    centipawns=cp,
                    mate_in=mate_in,
                    effective_cp=effective_cp,
                    score_str=score_str,
                    pv=[m.uci() for m in pv_moves[:5]],
                    depth=info.get("depth"),
                )
            )

        scored_moves.sort(key=lambda sm: sm.effective_cp, reverse=True)
        return scored_moves


def get_scored_moves(
    board: chess.Board | str,
    limit: int = 3,
    *,
    depth: int | None = 15,
    time_limit: float | None = None,
    engine_path: str | Path | None = None,
) -> list[ScoredMove]:
    """Convenience function to evaluate a single position and return top N moves.

    For evaluating many positions in a loop, prefer `StockfishEvaluator` as a
    context manager to avoid spawning a new Stockfish process per call.
    """
    with StockfishEvaluator(engine_path=engine_path) as evaluator:
        return evaluator.get_scored_moves(
            board,
            limit=limit,
            depth=depth,
            time_limit=time_limit,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a chess position with Stockfish and print top N moves."
    )
    parser.add_argument(
        "--fen",
        type=str,
        default=chess.STARTING_FEN,
        help="FEN string to analyze (defaults to standard starting position).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=3,
        help="Number of top legal moves to return (default: 3).",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=15,
        help="Search depth for Stockfish (default: 15).",
    )
    parser.add_argument(
        "--time",
        type=float,
        default=None,
        help="Optional search time limit in seconds.",
    )
    parser.add_argument(
        "--engine",
        type=str,
        default=None,
        help="Optional explicit path to the Stockfish binary.",
    )
    args = parser.parse_args()

    moves = get_scored_moves(
        args.fen,
        limit=args.limit,
        depth=args.depth,
        time_limit=args.time,
        engine_path=args.engine,
    )

    print(f"FEN: {args.fen}")
    print(f"Top {len(moves)} moves (side-to-move perspective):")
    for idx, sm in enumerate(moves, start=1):
        print(
            f"  {idx}. {sm.san:<6} ({sm.uci})  score={sm.score_str:<7} "
            f"depth={sm.depth}  pv={' '.join(sm.pv)}"
        )


if __name__ == "__main__":
    main()
