"""Read one player's combined PGN into training / test positions.

Games are sorted by date and split chronologically, so the test set is the
player's most recent games and nothing from it leaks into the book or the
fine-tune.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from pathlib import Path

import chess
import chess.pgn


@dataclass(frozen=True)
class Position:
    fen: str             # position before the move
    move: str            # UCI move actually played
    mover_is_player: bool
    game_idx: int
    ply: int
    player_elo: int | None
    other_elo: int | None


@dataclass
class PlayerGames:
    player: str
    games: list[chess.pgn.Game]
    colors: list[chess.Color]

    @property
    def median_elo(self) -> int | None:
        elos = [_elo(g, c) for g, c in zip(self.games, self.colors)]
        elos = [e for e in elos if e]
        return int(statistics.median(elos)) if elos else None

    def split(self, test_fraction: float = 0.2) -> tuple["PlayerGames", "PlayerGames"]:
        n_test = max(1, int(len(self.games) * test_fraction))
        cut = len(self.games) - n_test
        return (PlayerGames(self.player, self.games[:cut], self.colors[:cut]),
                PlayerGames(self.player, self.games[cut:], self.colors[cut:]))

    def positions(self, min_ply: int = 0, max_ply: int = 400) -> list[Position]:
        out = []
        for gi, (g, color) in enumerate(zip(self.games, self.colors)):
            board = g.board()
            pe, oe = _elo(g, color), _elo(g, not color)
            for ply, mv in enumerate(g.mainline_moves()):
                if min_ply <= ply <= max_ply:
                    out.append(Position(board.fen(), mv.uci(), board.turn == color,
                                        gi, ply, pe, oe))
                board.push(mv)
        return out


def _elo(g: chess.pgn.Game, color: chess.Color) -> int | None:
    try:
        return int(g.headers.get("WhiteElo" if color == chess.WHITE else "BlackElo"))
    except (TypeError, ValueError):
        return None


def _date(g: chess.pgn.Game) -> str:
    d = g.headers.get("UTCDate") or g.headers.get("Date") or "0000.00.00"
    t = g.headers.get("UTCTime") or g.headers.get("StartTime") or "00:00:00"
    return f"{d} {t}"


def load_player_games(pgn_path: str | Path, player: str) -> PlayerGames:
    games, colors = [], []
    name = player.lower()
    with open(pgn_path, encoding="utf-8", errors="replace") as f:
        while True:
            g = chess.pgn.read_game(f)
            if g is None:
                break
            if g.headers.get("Variant", "Standard") not in ("Standard", "Chess", ""):
                continue
            if g.headers.get("White", "").lower() == name:
                colors.append(chess.WHITE)
            elif g.headers.get("Black", "").lower() == name:
                colors.append(chess.BLACK)
            else:
                continue
            games.append(g)
    order = sorted(range(len(games)), key=lambda i: _date(games[i]))
    return PlayerGames(player, [games[i] for i in order], [colors[i] for i in order])
