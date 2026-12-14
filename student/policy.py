"""The trained student as the friction engine's opponent model (drop-in for Maia2Policy).

    from student.policy import StudentPolicy
    opp = StudentPolicy("models/student_big_s6v2.pt", opp_elo=2100, my_elo=2000, tc="180+2")
    opp.set_clocks(opp_clock=95, my_clock=120, opp_last_think=4)     # optional, seconds, at the current position
    dist = opp.predict(board)                                         # {chess.Move: prob}, opponent to move

What the model sees, like in training: the last 8 positions (taken from board.move_stack, so build the board by
pushing the game's moves when you have them; a bare FEN gives it the current position only), both ratings (Lichess
scale), time control, both clocks, the opponent's think time on their previous move, and whether the game is
over-the-board (src="otb") or online. Missing facts are simply marked unknown, as in training.

The engine only asks it about positions where the OPPONENT is to move, so the mover is always rated opp_elo.
Inside the search, hypothetical moves keep the clocks given at the root (a small approximation).
"""
from __future__ import annotations

import math
from pathlib import Path

import chess
import numpy as np
import torch

from .encode import GLOBX, HIST, MOVE_IDX, glob_features, mirror_uci, orient, parse_tc, raw_board

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "student_big_s6v2.pt"


def pick_device(device="auto"):
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class StudentPolicy:
    def __init__(self, path=DEFAULT_MODEL, opp_elo=1500, my_elo=None, tc=None, src="online", device="auto",
                 temperature=1.0):
        from .model import make
        path = Path(path).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"student model not found at {path}: run  python -m student.fetch_model")
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.preset = ck.get("preset", "s6")
        self.net = make(self.preset, **ck.get("kw", {}))
        self.net.load_state_dict(ck["model"])
        self.v2 = self.preset.endswith("v2")
        self.dev = pick_device(device)
        self.net.to(self.dev).eval()
        self.opp_elo, self.my_elo = opp_elo, (my_elo if my_elo is not None else opp_elo)
        self.base, self.inc = parse_tc(tc)
        self.src = 1.0 if src == "otb" else 0.0
        self.temperature = temperature
        self.opp_clock = self.my_clock = self.opp_last_think = None
        self._cache, self._wdl = {}, {}
        self.calls = 0

    def set_clocks(self, opp_clock=None, my_clock=None, opp_last_think=None):
        """Seconds left for each side at the current position, and the opponent's think time on their last move."""
        self.opp_clock, self.my_clock, self.opp_last_think = opp_clock, my_clock, opp_last_think
        self._cache.clear(); self._wdl.clear()

    # ---------------------------------------------------------------- inputs
    def _inputs(self, board: chess.Board):
        white = board.turn == chess.WHITE
        hist = np.zeros((HIST, 64), dtype=np.uint8)
        b = board.copy()
        for j in range(HIST):
            hist[j] = orient(raw_board(b), white)
            if not b.move_stack:
                break
            b.pop()
        k = board.ply()
        clocks = [None] * max(k, 2)
        if self.base is not None and self.opp_clock is not None and self.my_clock is not None and k >= 2:
            clocks[k - 2], clocks[k - 1] = self.opp_clock, self.my_clock    # mover = opponent
        w, bl = (self.opp_elo, self.my_elo) if white else (self.my_elo, self.opp_elo)
        g = glob_features(w, bl, self.base, self.inc, clocks, k, board, white)
        gx = np.zeros(GLOBX, dtype=np.float32)
        if self.base is not None and self.opp_last_think is not None:
            gx[0], gx[1] = math.log1p(max(self.opp_last_think, 0)) / 8, 1.0
        gx[2] = self.src
        return hist, g, gx

    # ---------------------------------------------------------------- prediction
    def predict(self, board: chess.Board):
        return self.predict_many([board])[0]

    def predict_many(self, boards):
        keys = [(b.fen(), tuple(m.uci() for m in b.move_stack[-HIST:])) for b in boards]
        todo = [(key, b) for key, b in zip(keys, boards) if key not in self._cache and any(b.legal_moves)]
        if todo:
            ins = [self._inputs(b) for _, b in todo]
            hist = torch.from_numpy(np.stack([i[0] for i in ins])).to(self.dev)
            glob = torch.from_numpy(np.stack([i[1] for i in ins])).to(self.dev)
            with torch.no_grad():
                if self.v2:
                    gx = torch.from_numpy(np.stack([i[2] for i in ins])).to(self.dev)
                    out = self.net(hist, glob, gx)
                else:
                    out = self.net(hist, glob)
            pol = out[0].float().cpu()
            wdl = torch.softmax(out[1].float(), 1).cpu().numpy()
            self.calls += len(todo)
            for r, (key, b) in enumerate(todo):
                legal = list(b.legal_moves)
                white = b.turn == chess.WHITE
                idx = [MOVE_IDX[m.uci() if white else mirror_uci(m.uci())] for m in legal]
                p = torch.softmax(pol[r, idx] / self.temperature, 0).tolist()
                self._cache[key] = dict(zip(legal, p))
                self._wdl[key] = tuple(float(x) for x in wdl[r])
        return [self._cache.get(key, {}) for key in keys]

    def wdl(self, board: chess.Board):
        """(win, draw, loss) for the side to move, as people of these ratings would score from here (Allie's view,
        distilled). None when the game is over."""
        key = (board.fen(), tuple(m.uci() for m in board.move_stack[-HIST:]))
        if key not in self._wdl:
            self.predict_many([board])
        return self._wdl.get(key)
