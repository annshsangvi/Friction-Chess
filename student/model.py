"""The student: a small transformer over the 64 squares (Chessformer-style idea, own implementation).

Tokens: 64 squares (the last 8 positions' pieces, mover's frame) + 1 global token (ratings, time control, clocks,
castling, en passant). Heads: policy as a from-square x to-square score matrix (+ a promotion-piece bias),
win/draw/loss from the global token. Presets: toy (tests), s6 (~6.5M), m23 (~25M).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encode import FROM, GLOB, HIST, N_MOVES, PROMO, TO

PRESETS = {"toy": dict(d=64, layers=2, heads=4), "s6": dict(d=256, layers=8, heads=8), "m23": dict(d=512, layers=8, heads=8)}


class Block(nn.Module):
    def __init__(self, d, heads, drop):
        super().__init__()
        self.heads, self.drop = heads, drop
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.dropout = nn.Dropout(drop)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.drop if self.training else 0.0)
        x = x + self.dropout(self.proj(y.transpose(1, 2).reshape(b, t, d)))
        return x + self.dropout(self.mlp(self.n2(x)))


class Student(nn.Module):
    def __init__(self, d=256, layers=8, heads=8, drop=0.1):
        super().__init__()
        self.sq_in = nn.Linear(HIST * 12, d)
        self.sq_pos = nn.Parameter(torch.randn(64, d) * 0.02)
        self.glob_in = nn.Sequential(nn.Linear(GLOB, d), nn.GELU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList(Block(d, heads, drop) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.q, self.k = nn.Linear(d, d), nn.Linear(d, d)
        self.promo = nn.Parameter(torch.zeros(5))
        self.wdl = nn.Linear(d, 3)
        self.d = d
        self.register_buffer("from_idx", torch.as_tensor(FROM), persistent=False)
        self.register_buffer("to_idx", torch.as_tensor(TO), persistent=False)
        self.register_buffer("promo_idx", torch.as_tensor(PROMO), persistent=False)

    def forward(self, boards, glob):
        """boards [B,8,64] uint8, glob [B,20] -> (policy logits [B,1970] over the whole vocabulary, wdl logits [B,3])."""
        x = F.one_hot(boards.long(), 13)[..., 1:].to(glob.dtype)            # [B,8,64,12]
        x = x.permute(0, 2, 1, 3).reshape(x.shape[0], 64, HIST * 12)
        h = torch.cat([self.sq_in(x) + self.sq_pos, self.glob_in(glob)[:, None]], 1)
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)
        sq = h[:, :64]
        s = torch.einsum("bid,bjd->bij", self.q(sq), self.k(sq)) / self.d ** 0.5     # from x to
        policy = s[:, self.from_idx, self.to_idx] + self.promo[self.promo_idx]
        return policy, self.wdl(h[:, 64])


def make(preset="s6", **kw):
    return Student(**{**PRESETS[preset], **kw})


def n_params(m):
    return sum(p.numel() for p in m.parameters())
