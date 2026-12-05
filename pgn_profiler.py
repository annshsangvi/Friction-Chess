"""Phase 1: PGN Analyzer & Opponent Weakness Profiler for Friction Chess.

Parses a directory of PGN files for a target player, extracts opening,
pawn-structure/openness, and game-phase statistics, and outputs a JSON
weakness profile identifying the player's statistical discomfort zones.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import chess
import chess.pgn

PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}

CENTER_SQUARES = [chess.D4, chess.E4, chess.D5, chess.E5]


@dataclass
class BucketStats:
    """Tracks win/draw/loss counts for a single analytical category."""

    games: int = 0
    wins: int = 0
    draws: int = 0
    losses: int = 0

    def record(self, score: float) -> None:
        self.games += 1
        if score == 1.0:
            self.wins += 1
        elif score == 0.5:
            self.draws += 1
        else:
            self.losses += 1

    @property
    def score_rate(self) -> float:
        if self.games == 0:
            return 0.0
        return (self.wins + 0.5 * self.draws) / self.games

    @property
    def loss_rate(self) -> float:
        if self.games == 0:
            return 0.0
        return self.losses / self.games

    @property
    def discomfort_score(self) -> float:
        """Confidence-weighted discomfort score in [0, 1].

        Uses Laplace smoothing (prior of 2 draws) so a 1-game fluke loss
        does not outrank a consistent 10-game weakness.
        """
        smoothed_losses = self.losses + 0.5
        smoothed_games = self.games + 2.0
        return round(smoothed_losses / smoothed_games, 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "games": self.games,
            "wins": self.wins,
            "draws": self.draws,
            "losses": self.losses,
            "score_rate": round(self.score_rate, 4),
            "loss_rate": round(self.loss_rate, 4),
            "discomfort_score": self.discomfort_score,
        }


@dataclass
class GameFeatures:
    """Extracted structural and phase features from a single game."""

    player_color: chess.Color
    score: float  # 1.0 = win, 0.5 = draw, 0.0 = loss
    opening_label: str
    eco: str
    structure_type: str  # "closed", "semi_open", "open"
    center_type: str  # "locked_center", "mobile_center", "open_center"
    castling_scenario: str  # "opposite_side", "same_side", "uncastled_or_mixed"
    end_phase: str  # "opening", "middlegame", "endgame"
    total_moves: int
    queens_traded_early: bool
    has_isolated_queen_pawn: bool


def _non_pawn_material(board: chess.Board, color: chess.Color) -> int:
    total = 0
    for piece_type in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
        total += len(board.pieces(piece_type, color)) * PIECE_VALUES[piece_type]
    return total


def _classify_phase(board: chess.Board, fullmove_number: int) -> str:
    """Classify current board into opening, middlegame, or endgame."""
    if fullmove_number <= 12:
        return "opening"
    white_mat = _non_pawn_material(board, chess.WHITE)
    black_mat = _non_pawn_material(board, chess.BLACK)
    # Standard heuristic: <= 13 points of non-pawn material per side, or queenless <= 18
    if white_mat <= 13 and black_mat <= 13:
        return "endgame"
    if (
        not board.pieces(chess.QUEEN, chess.WHITE)
        and not board.pieces(chess.QUEEN, chess.BLACK)
        and white_mat <= 16
        and black_mat <= 16
    ):
        return "endgame"
    return "middlegame"


def _count_locked_pawns(board: chess.Board) -> int:
    """Count White pawns directly blocked by a Black pawn one rank ahead."""
    white_pawns = board.pieces(chess.PAWN, chess.WHITE)
    black_pawns = board.pieces(chess.PAWN, chess.BLACK)
    locked = 0
    for sq in white_pawns:
        ahead = sq + 8
        if ahead < 64 and ahead in black_pawns:
            locked += 1
    return locked


def _count_open_files(board: chess.Board) -> int:
    """Count files (a-h) with zero pawns of either color."""
    all_pawns = board.pieces(chess.PAWN, chess.WHITE) | board.pieces(chess.PAWN, chess.BLACK)
    open_files = 0
    for file_idx in range(8):
        file_mask = chess.BB_FILES[file_idx]
        if not (all_pawns & file_mask):
            open_files += 1
    return open_files


def _has_iqp(board: chess.Board, color: chess.Color) -> bool:
    """Detect whether `color` has an isolated d-pawn (IQP)."""
    pawns = board.pieces(chess.PAWN, color)
    d_pawns = pawns & chess.BB_FILE_D
    if not d_pawns:
        return False
    adjacent = pawns & (chess.BB_FILE_C | chess.BB_FILE_E)
    return not bool(adjacent)


def _detect_castling_side(king_sq: int | None) -> str | None:
    if king_sq is None:
        return None
    file_idx = chess.square_file(king_sq)
    if file_idx >= 5:  # f, g, h
        return "kingside"
    if file_idx <= 2:  # a, b, c
        return "queenside"
    return None


def _classify_structure(board: chess.Board) -> tuple[str, str]:
    """Classify pawn structure into (structure_type, center_type)."""
    total_pawns = len(board.pieces(chess.PAWN, chess.WHITE)) + len(
        board.pieces(chess.PAWN, chess.BLACK)
    )
    locked_pawns = _count_locked_pawns(board)
    open_files = _count_open_files(board)

    central_pawns = sum(
        1
        for sq in CENTER_SQUARES
        if board.piece_type_at(sq) == chess.PAWN
    )

    if locked_pawns >= 2 or (open_files == 0 and total_pawns >= 13):
        structure_type = "closed"
    elif open_files >= 3 or total_pawns <= 10:
        structure_type = "open"
    else:
        structure_type = "semi_open"

    if locked_pawns >= 2 or (central_pawns >= 3 and locked_pawns >= 1):
        center_type = "locked_center"
    elif central_pawns <= 1 and open_files >= 2:
        center_type = "open_center"
    else:
        center_type = "mobile_center"

    return structure_type, center_type


def _parse_result(result_str: str, player_color: chess.Color) -> float | None:
    if result_str == "1-0":
        return 1.0 if player_color == chess.WHITE else 0.0
    if result_str == "0-1":
        return 0.0 if player_color == chess.WHITE else 1.0
    if result_str == "1/2-1/2":
        return 0.5
    return None


def _extract_opening_label(game: chess.pgn.Game, first_moves_san: list[str]) -> tuple[str, str]:
    eco = game.headers.get("ECO", "Unknown").strip() or "Unknown"
    opening = game.headers.get("Opening", "").strip()
    variation = game.headers.get("Variation", "").strip()
    if opening:
        label = f"{eco}: {opening}" + (f" ({variation})" if variation else "")
    elif eco != "Unknown":
        label = f"{eco}: {' '.join(first_moves_san[:4])}"
    else:
        label = f"Unclassified ({' '.join(first_moves_san[:4])})"
    return eco, label


def extract_game_features(
    game: chess.pgn.Game, target_player: str
) -> GameFeatures | None:
    """Walk a single parsed PGN game and extract structural/phase features."""
    white = game.headers.get("White", "").strip()
    black = game.headers.get("Black", "").strip()
    target_lower = target_player.strip().lower()

    if white.lower() == target_lower:
        player_color = chess.WHITE
    elif black.lower() == target_lower:
        player_color = chess.BLACK
    else:
        return None

    score = _parse_result(game.headers.get("Result", "*").strip(), player_color)
    if score is None:
        return None

    board = game.board()
    first_moves_san: list[str] = []
    snapshot_board: chess.Board | None = None
    queens_traded_early = False
    ply = 0

    for move in game.mainline_moves():
        if ply < 6:
            first_moves_san.append(board.san(move))
        board.push(move)
        ply += 1

        if ply == 24:
            if (
                not board.pieces(chess.QUEEN, chess.WHITE)
                and not board.pieces(chess.QUEEN, chess.BLACK)
            ):
                queens_traded_early = True

        # Snapshot pawn structure at move 15 (ply 30), or earlier if game ends sooner
        if ply == 30:
            snapshot_board = board.copy(stack=False)

    if ply == 0:
        return None

    if snapshot_board is None:
        snapshot_board = board.copy(stack=False)

    eco, opening_label = _extract_opening_label(game, first_moves_san)
    structure_type, center_type = _classify_structure(snapshot_board)

    w_side = _detect_castling_side(snapshot_board.king(chess.WHITE))
    b_side = _detect_castling_side(snapshot_board.king(chess.BLACK))
    if w_side and b_side:
        castling_scenario = "same_side" if w_side == b_side else "opposite_side"
    else:
        castling_scenario = "uncastled_or_mixed"

    total_moves = (ply + 1) // 2
    end_phase = _classify_phase(board, total_moves)
    has_iqp = _has_iqp(snapshot_board, player_color)

    return GameFeatures(
        player_color=player_color,
        score=score,
        opening_label=opening_label,
        eco=eco,
        structure_type=structure_type,
        center_type=center_type,
        castling_scenario=castling_scenario,
        end_phase=end_phase,
        total_moves=total_moves,
        queens_traded_early=queens_traded_early,
        has_isolated_queen_pawn=has_iqp,
    )


def detect_primary_player(pgn_files: list[Path]) -> str | None:
    """Find the most frequently appearing player across a list of PGN files."""
    counts: Counter[str] = Counter()
    for pgn_path in pgn_files:
        with pgn_path.open("r", encoding="utf-8", errors="replace") as f:
            while True:
                headers = chess.pgn.read_headers(f)
                if headers is None:
                    break
                for side in ("White", "Black"):
                    name = headers.get(side, "").strip()
                    if name and name != "?":
                        counts[name] += 1
    if not counts:
        return None
    return counts.most_common(1)[0][0]


def _rank_buckets(
    buckets: dict[str, BucketStats], min_games: int = 1
) -> list[dict[str, Any]]:
    ranked = []
    for name, stats in buckets.items():
        if stats.games >= min_games:
            entry = {"name": name, **stats.to_dict()}
            ranked.append(entry)
    ranked.sort(key=lambda x: (-x["discomfort_score"], x["score_rate"], -x["games"]))
    return ranked


def analyze_pgn_files(
    pgn_files: list[Path],
    target_player: str | None = None,
    min_games: int = 1,
    source_label: str | None = None,
) -> dict[str, Any]:
    """Analyze a list of PGN files and return a weakness profile dict."""
    if not pgn_files:
        raise FileNotFoundError("No .pgn files provided for analysis.")

    if not target_player:
        target_player = detect_primary_player(pgn_files)
        if not target_player:
            raise ValueError("Could not auto-detect a player name from PGN headers.")

    overall = BucketStats()
    by_color: dict[str, BucketStats] = {
        "white": BucketStats(),
        "black": BucketStats(),
    }
    openings: dict[str, BucketStats] = defaultdict(BucketStats)
    structures: dict[str, BucketStats] = defaultdict(BucketStats)
    centers: dict[str, BucketStats] = defaultdict(BucketStats)
    castling: dict[str, BucketStats] = defaultdict(BucketStats)
    end_phases: dict[str, BucketStats] = defaultdict(BucketStats)
    tactical_traits: dict[str, BucketStats] = defaultdict(BucketStats)

    files_parsed = 0
    games_skipped = 0

    for pgn_path in pgn_files:
        files_parsed += 1
        with pgn_path.open("r", encoding="utf-8", errors="replace") as f:
            while True:
                game = chess.pgn.read_game(f)
                if game is None:
                    break
                features = extract_game_features(game, target_player)
                if features is None:
                    games_skipped += 1
                    continue

                overall.record(features.score)
                color_key = "white" if features.player_color == chess.WHITE else "black"
                by_color[color_key].record(features.score)
                openings[features.opening_label].record(features.score)
                structures[features.structure_type].record(features.score)
                centers[features.center_type].record(features.score)
                castling[features.castling_scenario].record(features.score)
                end_phases[features.end_phase].record(features.score)

                if features.queens_traded_early:
                    tactical_traits["queens_traded_early"].record(features.score)
                else:
                    tactical_traits["queens_kept_past_move_12"].record(features.score)

                if features.has_isolated_queen_pawn:
                    tactical_traits["isolated_queen_pawn"].record(features.score)

    ranked_openings = _rank_buckets(openings, min_games=min_games)
    ranked_structures = _rank_buckets(structures, min_games=min_games)
    ranked_centers = _rank_buckets(centers, min_games=min_games)
    ranked_castling = _rank_buckets(castling, min_games=min_games)
    ranked_phases = _rank_buckets(end_phases, min_games=min_games)
    ranked_traits = _rank_buckets(tactical_traits, min_games=min_games)

    recommended_targets = {
        "target_structure": ranked_structures[0]["name"] if ranked_structures else None,
        "target_center": ranked_centers[0]["name"] if ranked_centers else None,
        "target_castling": ranked_castling[0]["name"] if ranked_castling else None,
        "weakest_phase": ranked_phases[0]["name"] if ranked_phases else None,
        "top_weak_openings": [o["name"] for o in ranked_openings[:3]],
        "weaker_color": (
            "white"
            if by_color["white"].discomfort_score > by_color["black"].discomfort_score
            else "black"
        ),
    }

    return {
        "player": target_player,
        "pgn_directory": source_label or str(pgn_files[0].resolve().parent),
        "files_parsed": files_parsed,
        "games_analyzed": overall.games,
        "games_skipped": games_skipped,
        "overall": overall.to_dict(),
        "by_color": {k: v.to_dict() for k, v in by_color.items()},
        "weaknesses": {
            "openings": ranked_openings,
            "pawn_structures": ranked_structures,
            "center_types": ranked_centers,
            "castling_scenarios": ranked_castling,
            "game_phases": ranked_phases,
            "tactical_traits": ranked_traits,
        },
        "recommended_friction_targets": recommended_targets,
    }


def analyze_pgn_directory(
    pgn_dir: str | Path,
    target_player: str | None = None,
    min_games: int = 1,
) -> dict[str, Any]:
    """Analyze all PGN files in `pgn_dir` and return a weakness profile dict."""
    directory = Path(pgn_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"PGN directory not found: {directory}")

    pgn_files = sorted(directory.glob("*.pgn"))
    if not pgn_files:
        raise FileNotFoundError(f"No .pgn files found in: {directory}")

    return analyze_pgn_files(
        pgn_files=pgn_files,
        target_player=target_player,
        min_games=min_games,
        source_label=str(directory.resolve()),
    )


def sanitize_profile_name(name: str) -> str:
    """Sanitize a player name for use in `{name}_profile.json` filenames."""
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip())
    return cleaned or "opponent"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze a directory of PGN files to build an opponent weakness profile."
    )
    parser.add_argument(
        "pgn_dir",
        type=str,
        help="Path to the directory containing .pgn files.",
    )
    parser.add_argument(
        "--player",
        type=str,
        default=None,
        help="Target player name as it appears in PGN White/Black headers. Auto-detected if omitted.",
    )
    parser.add_argument(
        "--min-games",
        type=int,
        default=1,
        help="Minimum games required to include a category in ranked weaknesses (default: 1).",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Output JSON file path (default: <player>_profile.json in project root).",
    )
    args = parser.parse_args()

    profile = analyze_pgn_directory(
        pgn_dir=args.pgn_dir,
        target_player=args.player,
        min_games=args.min_games,
    )

    if args.output:
        output_path = Path(args.output)
    else:
        project_root = Path(__file__).resolve().parent
        safe_player = sanitize_profile_name(profile["player"])
        output_path = project_root / f"{safe_player}_profile.json"
    output_path.write_text(json.dumps(profile, indent=2), encoding="utf-8")

    print(f"Analyzed {profile['games_analyzed']} games for '{profile['player']}'.")
    print(f"Overall score: {profile['overall']['score_rate']:.1%} "
          f"(W:{profile['overall']['wins']} D:{profile['overall']['draws']} L:{profile['overall']['losses']})")
    print(f"Recommended friction targets: {json.dumps(profile['recommended_friction_targets'], indent=2)}")
    print(f"Saved full weakness profile to: {output_path.resolve()}")


if __name__ == "__main__":
    main()
