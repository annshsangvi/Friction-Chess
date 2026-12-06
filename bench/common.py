"""Shared helpers: which positions of a game are scored, and reading the test set."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import chess

BANDS = [(2400, 2499), (2500, 2599), (2600, 2699), (2700, 9999)]


def band(elo: int) -> str:
    for lo, hi in BANDS:
        if lo <= elo <= hi:
            return f"{lo}+" if hi == 9999 else f"{lo}-{hi}"
    return "<2400"


def load_testset(path, max_games=None):
    games = [json.loads(l) for l in open(path)]
    return games[:max_games] if max_games else games


def chosen_plies(game, min_ply=10, per_game=20, seed=0):
    """Same plies for every model: skip the first min_ply plies (opening book), then a seeded sample
    of per_game plies (0 = all). The seed depends on the game's moves, not its order in the file."""
    n = len(game["m"].split())
    plies = list(range(min_ply, n))
    if per_game and len(plies) > per_game:
        h = int(hashlib.sha1(f"{seed}|{game['m']}".encode()).hexdigest()[:12], 16)
        plies = sorted(random.Random(h).sample(plies, per_game))
    return plies


def position_facts(game, plies):
    """Model-free facts about each chosen position, used by the report."""
    want, out, board = set(plies), {}, chess.Board()
    prev = None
    for ply, u in enumerate(game["m"].split()):
        mv = chess.Move.from_uci(u)
        if ply in want:
            legal = board.legal_moves.count()
            recapture = bool(prev is not None and board.is_capture(mv) and mv.to_square == prev.to_square
                             and board.move_stack and _was_capture(board))
            out[ply] = {"n_legal": legal, "in_check": board.is_check(), "recapture": recapture,
                        "mover_elo": game["w"] if board.turn == chess.WHITE else game["b"],
                        "opp_elo": game["b"] if board.turn == chess.WHITE else game["w"],
                        "move": u, "fen": board.fen()}
        board.push(mv)
        prev = mv
    return out


def _was_capture(board: chess.Board) -> bool:
    last = board.pop()
    try:
        return board.is_capture(last)
    finally:
        board.push(last)


def read_jsonl(path: Path):
    if not path.exists():
        return []
    return [json.loads(l) for l in open(path) if l.strip()]
