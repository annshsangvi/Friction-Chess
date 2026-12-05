"""Opponent move-prediction models for Friction Chess v2.

Every model answers one question: "in this position, with the opponent to
move, how likely is each legal move?"  predict() returns {chess.Move: prob}
summing to 1 over legal moves.

Models:
  Maia2Policy      Maia-2 (MIT licence, pip install maia2), optionally loaded
                   from a checkpoint fine-tuned on one player (finetune_maia2.py).
  PersonalBook     what this player actually played in this exact position in
                   their own games, blended on top of a base model.
  StockfishSoftmax crude stand-in when Maia-2 isn't installed (GUESS: a
                   temperature over engine scores is a poor model of humans).
  UniformPolicy    for tests.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Iterable, Protocol

import chess

Dist = dict[chess.Move, float]


class OpponentModel(Protocol):
    def predict(self, board: chess.Board) -> Dist: ...


def _normalise(d: dict[chess.Move, float]) -> Dist:
    s = sum(d.values())
    if s <= 0:
        return {m: 1.0 / len(d) for m in d} if d else {}
    return {m: v / s for m, v in d.items()}


class UniformPolicy:
    def predict(self, board: chess.Board) -> Dist:
        return _normalise({m: 1.0 for m in board.legal_moves})


class Maia2Policy:
    """Maia-2 move probabilities, batched and cached.

    elo_self  = the opponent's rating (the player being modelled)
    elo_oppo  = the rating of the person they're facing (you)
    Maia-2's rating buckets are <1100, 1100-1199 ... 1900-1999, >=2000 on the
    Lichess scale; everything below 1100 shares one bucket, which is why a
    personal fine-tune matters for low-rated opponents.
    """

    def __init__(self, elo_self: int, elo_oppo: int, model_type: str = "blitz",
                 device: str = "auto", checkpoint: str | None = None,
                 save_root: str = "./maia2_models"):
        import torch
        from maia2 import inference, model as maia_model

        self.torch = torch
        self.net = maia_model.from_pretrained(type=model_type, device=device, save_root=save_root)
        if checkpoint:
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.net.load_state_dict(state["model_state_dict"])
        self.net.eval()
        self.device = next(self.net.parameters()).device
        self.all_moves_dict, self.elo_dict, self.idx_to_move = inference.prepare()
        self._preprocess = inference.preprocessing
        self.elo_self, self.elo_oppo = elo_self, elo_oppo
        self._cache: dict[str, Dist] = {}

    def predict(self, board: chess.Board) -> Dist:
        return self.predict_many([board])[0]

    def predict_many(self, boards: list[chess.Board]) -> list[Dist]:
        from maia2.utils import mirror_move
        torch = self.torch
        todo = [b for b in boards if b.epd() not in self._cache and any(b.legal_moves)]
        if todo:
            xs, es, eo, legal = [], [], [], []
            for b in todo:
                x, s, o, l = self._preprocess(b.fen(), self.elo_self, self.elo_oppo,
                                              self.elo_dict, self.all_moves_dict)
                xs.append(x); es.append(s); eo.append(o); legal.append(l)
            with torch.no_grad():
                logits, _, _ = self.net(torch.stack(xs).to(self.device),
                                        torch.tensor(es).to(self.device),
                                        torch.tensor(eo).to(self.device))
                legal_t = torch.stack(legal).to(self.device).bool()
                probs = logits.masked_fill(~legal_t, float("-inf")).softmax(-1).cpu()
            for i, b in enumerate(todo):
                d = {}
                for idx in legal_t[i].nonzero().flatten().tolist():
                    uci = self.idx_to_move[idx]
                    if b.turn == chess.BLACK:
                        uci = mirror_move(uci)
                    d[chess.Move.from_uci(uci)] = float(probs[i, idx])
                # Maia encodes castling as king-two-squares, same as python-chess.
                self._cache[b.epd()] = _normalise({m: p for m, p in d.items() if m in b.legal_moves})
        return [self._cache.get(b.epd(), {}) for b in boards]


class PersonalBook:
    """Moves the player actually chose, per exact position, blended over a base model.

    p(move) = (count(move) + k * base(move)) / (n + k)
    With n = 0 this is just the base model; as n grows their own habits dominate.
    k (prior_strength) is a GUESS: 4 means "4 games' worth of trust in the base".
    """

    def __init__(self, base: OpponentModel, prior_strength: float = 4.0):
        self.base = base
        self.k = prior_strength
        self.table: dict[str, Counter] = defaultdict(Counter)

    def add(self, fen: str, move_uci: str) -> None:
        b = chess.Board(fen)
        self.table[b.epd()][move_uci] += 1

    def add_many(self, rows: Iterable[tuple[str, str]]) -> "PersonalBook":
        for fen, mv in rows:
            self.add(fen, mv)
        return self

    def predict(self, board: chess.Board) -> Dist:
        base = self.base.predict(board)
        counts = self.table.get(board.epd())
        if not counts:
            return base
        n = sum(counts.values())
        out = {m: self.k * base.get(m, 0.0) for m in board.legal_moves}
        for uci, c in counts.items():
            m = chess.Move.from_uci(uci)
            if m in out:
                out[m] += c
        return _normalise({m: v / (n + self.k) for m, v in out.items()})

    def predict_many(self, boards: list[chess.Board]) -> list[Dist]:
        if hasattr(self.base, "predict_many"):
            self.base.predict_many(boards)  # warm the base cache in one batch
        return [self.predict(b) for b in boards]


class StockfishSoftmax:
    """Fallback human model: p ~ exp(cp / T) over Stockfish's top moves.

    GUESS: T=120cp roughly mimics a club player who usually finds one of the
    better moves. Use only for plumbing tests; Maia-2 is the real model.
    """

    def __init__(self, evaluator, depth: int = 8, multipv: int = 8, temperature_cp: float = 120.0):
        self.ev, self.depth, self.multipv, self.t = evaluator, depth, multipv, temperature_cp

    def predict(self, board: chess.Board) -> Dist:
        lines = self.ev.analyse(board, self.multipv, self.depth)
        if not lines:
            return {}
        top = lines[0].cp
        return _normalise({l.move: math.exp((l.cp - top) / self.t) for l in lines})
