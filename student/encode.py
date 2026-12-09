"""Board/move encoding for the student model, shared by the Allie labeller and the dataset builder.

Move vocabulary: the same 1,970 moves, in the same order, as Allie's (queen-like and knight-like moves
between any two squares, plus every promotion), so vocabulary index i is Allie token MOVE_START + i.

Orientation: the student always sees the board from the side to move ("mover is white"): for Black to move the
board is mirrored top-to-bottom and the colours swapped, and moves are mirrored the same way.

A position is encoded as
  boards [8, 64] uint8  the last 8 positions (newest first, zeros before the game start), piece code 0 empty,
                        1-6 mover's P N B R Q K, 7-12 opponent's, squares a1..h8 in the mover's frame
  glob   [20] float32   mover/opponent rating, time control, clocks, castling rights, en passant file, ply
"""
from __future__ import annotations

import math

import chess
import numpy as np

MAXL = 256          # padded length of a legal-move list (a position has at most 218 legal moves)
HIST = 8
GLOB = 20
GLOBX = 3           # recipe v2 extras: mover's previous think time (log scale), known flag, source (1 = over-the-board)
TT_BINS = 63        # think-time classes (same bins as Allie's think-time head)
OPENING_PLIES = 8   # positions before this ply are not used (opening book)


def _moves():
    """Every queen or knight move between squares, and every promotion, as sorted UCI (as Allie)."""
    name = lambda s: "abcdefgh"[s % 8] + str(s // 8 + 1)
    out = set()
    for a in range(64):
        for b in range(64):
            df, dr = abs(a % 8 - b % 8), abs(a // 8 - b // 8)
            if a != b and (not df or not dr or df == dr or {df, dr} == {1, 2}):
                out.add(name(a) + name(b))
        if a // 8 in (1, 6):
            last = 0 if a // 8 == 1 else 56
            for f in range(max(a % 8 - 1, 0), min(a % 8 + 2, 8)):
                out |= {name(a) + name(last + f) + p for p in "bnqr"}
    return sorted(out)


MOVES = _moves()
N_MOVES = len(MOVES)
MOVE_IDX = {m: i for i, m in enumerate(MOVES)}
_sq = lambda f, r: ord(f) - 97 + (int(r) - 1) * 8
FROM = np.array([_sq(m[0], m[1]) for m in MOVES], dtype=np.int64)
TO = np.array([_sq(m[2], m[3]) for m in MOVES], dtype=np.int64)
PROMO = np.array([" nbrq".index(m[4]) if len(m) == 5 else 0 for m in MOVES], dtype=np.int64)


def mirror_uci(u: str) -> str:
    """Flip ranks (a2a4 -> a7a5), keeping a promotion letter."""
    return u[0] + str(9 - int(u[1])) + u[2] + str(9 - int(u[3])) + u[4:]


MIRROR_IDX = np.array([MOVE_IDX[mirror_uci(m)] for m in MOVES], dtype=np.int64)


def parse_tc(tc):
    """'180+2' -> (180, 2); None or '-' -> (None, None)."""
    if tc is None or tc == "-":
        return None, None
    base, _, inc = str(tc).partition("+")
    try:
        return int(base), int(inc or 0)
    except ValueError:      # correspondence ("1/259200", "1 day per move") or anything else unreadable
        return None, None


def raw_board(board: chess.Board) -> np.ndarray:
    """Absolute frame: 1-6 white PNBRQK, 7-12 black, index = square."""
    a = np.zeros(64, dtype=np.uint8)
    for sq, p in board.piece_map().items():
        a[sq] = p.piece_type + (0 if p.color == chess.WHITE else 6)
    return a


_SWAP = np.array([0] + list(range(7, 13)) + list(range(1, 7)), dtype=np.uint8)
_FLIP = np.arange(64) ^ 56


def orient(raw: np.ndarray, white_to_move: bool) -> np.ndarray:
    """raw [..., 64] -> the mover's frame."""
    return raw if white_to_move else _SWAP[raw[..., _FLIP]]


def legal_abs(board: chess.Board) -> np.ndarray:
    """Legal moves as sorted vocabulary indices (absolute frame). Both the labeller and the dataset builder
    use this one function, so teacher probabilities line up with it by position in the list."""
    return np.array(sorted(MOVE_IDX[m.uci()] for m in board.legal_moves), dtype=np.int64)


def _lg(x, scale):
    return math.log1p(max(x, 0)) / scale


def think_bin(seconds: float) -> int:
    """Think-time class 0..62: whole seconds below 16 s (where bullet scrambles live), then log-spaced bins about 15%
    wide up to 3 h and beyond. The same bins as Allie's think-time head (Allie is MIT; formula re-derived here)."""
    s = max(float(seconds), 0.0)
    if s < 16:
        return int(s)
    return int(min(62, 15 + round(7.06 * math.log(s / 16)) + 1))


def think_features(base, inc, clocks, k):
    """(glob_x [GLOBX], think-time target) for the position before ply k.
    glob_x: the mover's think time on their previous move, log scale, and a known flag (from ply 4 on: on Lichess
    a side's first move does not tick its clock). Target: the class of the think time spent on ply k (from ply 2 on),
    -1 when unknown."""
    gx = np.zeros(GLOBX, dtype=np.float32)
    tt = -1
    if base is None or clocks is None:
        return gx, tt
    c = lambda j: base if j < 0 else clocks[j]
    inc = inc or 0
    if k >= 4 and c(k - 4) is not None and c(k - 2) is not None:
        prev = c(k - 4) - c(k - 2) + inc
        if prev >= 0:
            gx[0], gx[1] = _lg(prev, 8), 1.0
    if k >= 2 and c(k - 2) is not None and k < len(clocks) and clocks[k] is not None:
        spent = c(k - 2) - clocks[k] + inc
        if spent >= 0:
            tt = think_bin(spent)
    return gx, tt


def glob_features(w_elo, b_elo, base, inc, clocks, k, board, mover_white) -> np.ndarray:
    """clocks: seconds left after each ply (None unknown). Position k is the one before ply k."""
    g = np.zeros(GLOB, dtype=np.float32)
    me, opp = (w_elo, b_elo) if mover_white else (b_elo, w_elo)
    g[0], g[1] = (me - 1500) / 500, (opp - 1500) / 500
    if base is not None:
        g[2], g[3] = _lg(base, 8), _lg(inc or 0, 5)
        c = lambda j: base if j < 0 else clocks[j]
        cm, co = c(k - 2), c(k - 1)
        if cm is not None and co is not None:
            g[4] = 1.0
            g[5], g[6] = _lg(cm, 8), _lg(co, 8)
    me_c, op_c = (chess.WHITE, chess.BLACK) if mover_white else (chess.BLACK, chess.WHITE)
    g[7] = board.has_kingside_castling_rights(me_c)
    g[8] = board.has_queenside_castling_rights(me_c)
    g[9] = board.has_kingside_castling_rights(op_c)
    g[10] = board.has_queenside_castling_rights(op_c)
    if board.ep_square is not None:
        g[11 + chess.square_file(board.ep_square)] = 1.0
    g[19] = k / 100
    return g


def game_arrays(game: dict, ply_min: int = OPENING_PLIES):
    """All positions of one game from ply_min on. game: {"m": "e2e4 e7e5 ...", "w", "b", "tc", "clk": [secs|None]*N}.
    Returns dict of arrays, or None if the game has no usable ply."""
    ucis = game["m"].split()
    n_moves = len(ucis)
    if n_moves <= ply_min:
        return None
    base, inc = parse_tc(game.get("tc"))
    clocks = game.get("clk") or [None] * n_moves
    board = chess.Board()
    raws = [raw_board(board)]
    rows = {k: [] for k in ("boards", "glob", "glob_x", "tt", "legal", "nlegal", "target_pos", "target_abs", "ply",
                            "mover_white")}
    for k, u in enumerate(ucis):
        if k >= ply_min:
            white = board.turn == chess.WHITE
            hist = np.zeros((HIST, 64), dtype=np.uint8)
            for j in range(HIST):
                if k - j >= 0:
                    hist[j] = orient(raws[k - j], white)
            leg = legal_abs(board)
            t = MOVE_IDX[u]
            pos = int(np.searchsorted(leg, t))
            assert pos < len(leg) and leg[pos] == t, (u, k)
            padded = np.full(MAXL, -1, dtype=np.int16)
            padded[: len(leg)] = leg
            rows["boards"].append(hist)
            rows["glob"].append(glob_features(game["w"], game["b"], base, inc, clocks, k, board, white))
            gx, tt = think_features(base, inc, game.get("clk"), k)
            gx[2] = float(game.get("src") == "otb")
            rows["glob_x"].append(gx)
            rows["tt"].append(tt)
            rows["legal"].append(padded)
            rows["nlegal"].append(len(leg))
            rows["target_pos"].append(pos)
            rows["target_abs"].append(t)
            rows["ply"].append(k)
            rows["mover_white"].append(white)
        board.push_uci(u)
        raws.append(raw_board(board))
    return {k: np.array(v) for k, v in rows.items()}


def orient_legal(legal_abs_padded: np.ndarray, mover_white: np.ndarray) -> np.ndarray:
    """[n, MAXL] absolute vocabulary indices (-1 pad) -> the mover's frame (same order, so aligned with teacher p)."""
    out = legal_abs_padded.astype(np.int64).copy()
    valid = out >= 0
    mir = np.where(valid, MIRROR_IDX[np.clip(out, 0, None)], -1)
    out = np.where(mover_white[:, None], out, mir)
    return out.astype(np.int16)
