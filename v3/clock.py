"""Clock awareness for Friction Chess v3 (piece 5 of the plan).

WHAT IS REAL
  * Per-move clocks are read from PGN `[%clk h:mm:ss]` comments (chess.com games have them;
    many Lichess exports do not) -> time the mover had BEFORE each move.
  * Calibration: from the player's own games + Stockfish evals, how often they lose >= ERR_WP
    win% in a move, by time-left bucket (<10s, 10-30s, >=30s). Each bucket gets an
    ERROR MULTIPLIER = (bucket error rate / overall error rate), shrunk towards 1 when a bucket
    has few moves.
  * ClockAdjustedOpponent: wraps any opponent model. For an assumed opponent clock it multiplies
    the probability of every reply that is NOT near-best (by a shallow Stockfish search) by the
    bucket's multiplier, then renormalises.

WHAT IS APPROXIMATED / NOT POSSIBLE
  * Maia-2 takes NO clock input, so the underlying move probabilities do not know about time.
    Only the total mass on "error" moves is rescaled; which error they play still comes from
    Maia/the personal book.
  * One multiplier per bucket, the same for every position, and the clock is held constant over
    the whole lookahead (it does not tick down inside the search).
  * "Error" = a move whose shallow-search win% is >= ERR_WP below the best move (moves outside the
    shallow multipv list count as errors). Calibration uses the same ERR_WP on played moves.
  * Time-left is the mover's last clock reading plus the increment, so think-time on the
    current move is not subtracted.
"""

from __future__ import annotations

import json
from pathlib import Path

import chess
import chess.pgn

import _v2path  # noqa: F401
from sf_eval import win_prob

ERR_WP = 0.05
BUCKETS = ("<10s", "10-30s", ">=30s")


def bucket(seconds: float | None) -> str | None:
    if seconds is None:
        return None
    return BUCKETS[0] if seconds < 10 else BUCKETS[1] if seconds < 30 else BUCKETS[2]


def parse_time_control(tc: str | None) -> tuple[float | None, float]:
    """'60+0' -> (60, 0); '600+5' -> (600, 5); unknown/'-' -> (None, 0)."""
    try:
        base, _, inc = (tc or "").partition("+")
        return float(base), float(inc or 0)
    except ValueError:
        return None, 0.0


def ply_clocks(game: chess.pgn.Game) -> list[float | None]:
    """For every ply (0-based), seconds the mover had before moving; None where unknown."""
    base, inc = parse_time_control(game.headers.get("TimeControl"))
    last: dict[bool, float | None] = {chess.WHITE: base, chess.BLACK: base}
    out = []
    for ply, node in enumerate(game.mainline()):
        mover = chess.WHITE if ply % 2 == 0 else chess.BLACK
        before = last[mover]
        out.append(None if before is None else before + (inc if ply >= 2 else 0.0))
        last[mover] = node.clock()           # None if this move carries no %clk
    return out


def has_clocks(game: chess.pgn.Game) -> bool:
    return any(n.clock() is not None for n in game.mainline())


# --- calibration ---------------------------------------------------------------------------
def calibrate(rows: list[dict], prior_n: float = 20.0, min_n: int = 30) -> dict:
    """rows: dicts with 'bucket' (or None) and 'loss' (win-prob lost, 0..1).
    Returns {"err_wp", "overall_error_rate", "buckets": {name: {n, error_rate, avg_loss_wp,
    multiplier, reliable}}}. Multipliers shrink to 1.0 with few moves; buckets with fewer than
    min_n moves are marked unreliable (and multiplier 1.0)."""
    timed = [r for r in rows if r.get("bucket")]
    out = {"err_wp": ERR_WP, "moves_with_clock": len(timed), "moves_total": len(rows),
           "overall_error_rate": None, "buckets": {}}
    if not timed:
        return out
    overall = sum(r["loss"] >= ERR_WP for r in timed) / len(timed)
    out["overall_error_rate"] = round(overall, 4)
    for b in BUCKETS:
        rs = [r for r in timed if r["bucket"] == b]
        n = len(rs)
        if n == 0:
            out["buckets"][b] = {"n": 0, "error_rate": None, "avg_loss_wp": None, "multiplier": 1.0, "reliable": False}
            continue
        rate = sum(r["loss"] >= ERR_WP for r in rs) / n
        shrunk = (rate * n + overall * prior_n) / (n + prior_n)
        mult = shrunk / overall if overall > 0 else 1.0
        reliable = n >= min_n
        out["buckets"][b] = {"n": n, "error_rate": round(rate, 4),
                             "avg_loss_wp": round(sum(r["loss"] for r in rs) / n, 4),
                             "multiplier": round(mult if reliable else 1.0, 3), "reliable": reliable}
    return out


def load_multipliers(path: str | Path) -> dict[str, float]:
    """Read multipliers from a weakness_report JSON (key 'clock_calibration') or a bare calibration dict."""
    data = json.loads(Path(path).read_text())
    cal = data.get("clock_calibration", data)
    buckets = cal.get("buckets")
    if not buckets:
        raise ValueError(f"{path}: no clock calibration found (PGN had no %clk comments?)")
    return {b: float(v.get("multiplier", 1.0)) for b, v in buckets.items()}


# --- opponent wrapper ----------------------------------------------------------------------
class ClockAdjustedOpponent:
    """Opponent model whose error mass is scaled for an assumed time left on THEIR clock."""

    def __init__(self, base, evaluator, multipliers: dict[str, float], seconds_left: float,
                 depth: int = 8, multipv: int = 12):
        self.base, self.ev = base, evaluator
        self.seconds_left, self.depth, self.multipv = seconds_left, depth, multipv
        self.bucket = bucket(seconds_left)
        self.multiplier = float(multipliers.get(self.bucket, 1.0))

    def predict(self, board: chess.Board):
        dist = self.base.predict(board)
        if not dist or self.multiplier == 1.0:
            return dist
        lines = self.ev.analyse(board, self.multipv, self.depth)
        if not lines:
            return dist
        best = win_prob(lines[0].cp)
        near = {l.move for l in lines if win_prob(l.cp) >= best - ERR_WP}
        adj = {m: (p if m in near else p * self.multiplier) for m, p in dist.items()}
        total = sum(adj.values())
        return {m: p / total for m, p in adj.items()} if total > 0 else dist
