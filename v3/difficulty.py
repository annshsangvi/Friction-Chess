"""How hard is a position for the side to move? (Friction Chess v3, piece 3)

Measured for the position AFTER one of our candidate moves (the opponent is to move), from a
small Stockfish multipv search at the reply depth. Four ingredients, all in [0, 1]:

  narrow  how few replies are near-best: moves within `window_wp` win% of the best reply.
          1 near-best move -> 1.0, all `multipv` moves near-best -> 0.0
  sharp   gap in win% between the best and second-best reply, / `sharp_full_wp`, capped at 1
  streak  consecutive "only-move" positions along the principal line (best reply, our best
          answer, their next decision, ...), / `streak_max`. A position is only-move when the
          gap to the second-best move is >= `only_move_wp`. Forced (single legal move)
          positions are NOT counted as hard.
  err     the opponent MODEL's probability mass on replies that lose >= `window_wp`
          (supplied by the engine from its reply evaluations)

  structural = mean(narrow, sharp, streak)          # properties of the position alone
  combined   = 0.5 * structural + 0.5 * err         # position hardness x model's error odds

Weights and the 0.5/0.5 mix are heuristics, not fitted. The engine adds
`difficulty_weight * combined` to a sound candidate's score (default weight 0 = no effect).
Costs extra Stockfish calls (multipv + up to `streak_max` multipv-2 searches per candidate,
all cached).
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import chess

import _v2path  # noqa: F401
from sf_eval import win_prob


@dataclass
class DifficultyConfig:
    window_wp: float = 0.05       # "near-best" and "error" window, win prob
    only_move_wp: float = 0.10    # best-vs-second gap that makes a position only-move
    sharp_full_wp: float = 0.25   # gap at which sharpness saturates
    multipv: int = 6
    streak_max: int = 3


@dataclass
class Difficulty:
    n_near: int
    gap_wp: float
    streak: int
    err_mass: float
    narrow: float
    sharp: float
    streak_norm: float
    structural: float
    combined: float

    def to_dict(self) -> dict:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in asdict(self).items()}


def structural_parts(lines, cfg: DifficultyConfig):
    """(n_near, gap_wp, narrow, sharp) from multipv lines (best first, side-to-move POV)."""
    if len(lines) <= 1:                         # forced move or nothing to choose from
        return 1, 0.0, 0.0, 0.0
    wps = [win_prob(l.cp) for l in lines]
    best = wps[0]
    n_near = sum(w >= best - cfg.window_wp for w in wps)
    k = max(2, cfg.multipv)
    narrow = max(0.0, min(1.0, (k - n_near) / (k - 1)))
    gap = best - wps[1]
    return n_near, gap, narrow, min(1.0, gap / cfg.sharp_full_wp)


def only_move_streak(ev, board: chess.Board, lines, cfg: DifficultyConfig, depth: int) -> int:
    """Consecutive only-move decisions for the side to move along the principal line."""
    streak, cur, cur_lines = 0, board, lines
    while streak < cfg.streak_max:
        if len(cur_lines) < 2:
            break                                # forced or unknown: the streak ends
        if win_prob(cur_lines[0].cp) - win_prob(cur_lines[1].cp) < cfg.only_move_wp:
            break
        streak += 1
        pv = cur_lines[0].pv
        if len(pv) < 2:
            break
        nxt = cur.copy()
        try:
            for u in pv[:2]:                     # their best move, our best answer
                nxt.push_uci(u)
        except ValueError:
            break
        if nxt.is_game_over():
            break
        cur = nxt
        cur_lines = ev.analyse(cur, 2, depth)
    return streak


def position_difficulty(ev, board: chess.Board, err_mass: float, cfg: DifficultyConfig, depth: int) -> Difficulty:
    """`board`: opponent to move (the position after our candidate move)."""
    lines = ev.analyse(board, cfg.multipv, depth) if not board.is_game_over() else []
    n_near, gap, narrow, sharp = structural_parts(lines, cfg)
    streak = only_move_streak(ev, board, lines, cfg, depth)
    snorm = streak / cfg.streak_max if cfg.streak_max else 0.0
    structural = (narrow + sharp + snorm) / 3.0
    err = max(0.0, min(1.0, err_mass))
    return Difficulty(n_near, gap, streak, err, narrow, sharp, snorm, structural, 0.5 * structural + 0.5 * err)


def err_mass_from_replies(replies, base_wp: float, window_wp: float) -> float:
    """Model probability on examined replies that give away >= window_wp (our wp rose by that much)."""
    return sum(r.prob for r in replies if r.wp_us - base_wp >= window_wp)
