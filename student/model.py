"""The student: a small transformer over the 64 squares (Chessformer-style idea, own implementation).

Tokens: 64 squares (the last 8 positions' pieces, mover's frame) + 1 global token (ratings, time control, clocks,
castling, en passant). Heads: policy as a from-square x to-square score matrix (+ a promotion-piece bias),
win/draw/loss from the global token. Presets: toy (tests), s6 (~6.5M), m23 (~25M).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encode import FROM, GLOB, GLOBX, HIST, N_MOVES, PROMO, TO, TT_BINS

PRESETS = {"toy": dict(d=64, layers=2, heads=4), "s6": dict(d=256, layers=8, heads=8), "m23": dict(d=512, layers=8, heads=8)}
# Recipe v2 (see the architecture report): same sizes, new parts. "nogab" = v2 without the attention bias (Run B).
PRESETS_V2 = {"toyv2": dict(d=64, layers=2, heads=4, gab_dim=16), "toyv2b": dict(d=48, layers=2, heads=4, gab_dim=8),
              "s6v2": dict(d=256, layers=8, heads=8, gab_dim=64),
              "s6v2_nogab": dict(d=256, layers=8, heads=8, gab_dim=0),
              "m23v2": dict(d=512, layers=8, heads=16, gab_dim=128)}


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


# ----------------------------------------------------------------------------------------------- recipe v2
# Our own code. Ideas, all re-implemented from published descriptions (no code copied):
#   board-dependent attention bias: the Chessformer / Maia-3 paper's "Geometric Attention Bias" (arXiv 2605.19091);
#   Fourier clock features, previous think time, think-time head, QK-norm, SwiGLU, zero-init outputs: Allie (MIT).

def fourier(v, n=6):
    """[..., k] values (already log-scaled, roughly 0..1.5) -> [..., k * (2n + 1)] sin/cos features plus the value."""
    w = torch.pi * 2.0 ** torch.arange(n, device=v.device, dtype=v.dtype)
    x = v[..., None] * w
    return torch.cat([x.sin(), x.cos(), v[..., None]], -1).flatten(-2)


class BoardBias(nn.Module):
    """Per layer: read the whole board (mean of the square tokens), write one 64x64 bias per head for the attention
    scores, so how strongly two squares attend to each other depends on the position, not only on their distance.
    The last step (code -> 64x64) uses one matrix shared by all layers (passed in)."""

    def __init__(self, d, heads, g):
        super().__init__()
        self.heads, self.g = heads, g
        self.a = nn.Linear(d, g)
        self.n1 = nn.LayerNorm(g)
        self.b = nn.Linear(g, heads * g)
        self.n2 = nn.LayerNorm(heads * g)

    def forward(self, sq, shared):                     # sq [B,64,d] (normed), shared [64*64, g]
        z = self.n1(F.gelu(self.a(sq.mean(1))))
        z = self.n2(F.gelu(self.b(z))).view(-1, self.heads, self.g)
        return (z @ shared.t().to(z.dtype)).view(-1, self.heads, 64, 64)


class BlockV2(nn.Module):
    """Pre-RMSNorm block: attention without biases, QK-norm, optional board bias; SwiGLU MLP with the parameter count of
    a 4x GELU MLP; output projections start at zero so every block starts as the identity."""

    def __init__(self, d, heads, gab_dim):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        h = round(8 * d / 3 / 16) * 16
        self.up, self.down = nn.Linear(d, 2 * h, bias=False), nn.Linear(h, d, bias=False)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.down.weight)
        self.bias = BoardBias(d, heads, gab_dim) if gab_dim else None

    def forward(self, x, shared=None):
        b, t, d = x.shape
        y = self.n1(x)
        q, k, v = self.qkv(y).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        q = F.rms_norm(q, (q.shape[-1],)).to(v.dtype)      # under autocast rms_norm runs in fp32: cast back
        k = F.rms_norm(k, (k.shape[-1],)).to(v.dtype)
        mask = None
        if self.bias is not None:                       # 64x64 bias on the squares, zero to/from the global token
            mask = F.pad(self.bias(y[:, :64], shared), (0, t - 64, 0, t - 64)).to(v.dtype)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, d))
        g, u = self.up(self.n2(x)).chunk(2, -1)
        return x + self.down(F.silu(g) * u)


class StudentV2(nn.Module):
    """Recipe v2. Inputs as v1 plus glob_x (previous think time). Differences from v1:
    - empty history slots (before the game started) repeat the oldest real board instead of zeros;
    - clocks (own, opponent, previous think) enter as Fourier features of log seconds; 10% of training positions
      see no clock at all (clock_drop), so the model still works without clocks;
    - ratings also go into every square token (small MLP), not only the global token;
    - optional board-dependent attention bias (gab_dim > 0), learned position vectors kept (cheap, harmless);
    - RMSNorm + QK-norm + SwiGLU blocks, no dropout;
    - a third head: think-time class (63 bins) from the global token."""
    v2 = True

    def __init__(self, d=256, layers=8, heads=8, gab_dim=64, clock_drop=0.1, src=False):
        super().__init__()
        self.clock_drop, self.src = clock_drop, src
        self.sq_in = nn.Linear(HIST * 12, d)
        self.sq_pos = nn.Parameter(torch.randn(64, d) * 0.02)
        self.rating_sq = nn.Sequential(nn.Linear(2, 64), nn.GELU(), nn.Linear(64, d))
        n_clock = 3 * 13 + 3                            # 3 Fourier-coded clocks + 3 known flags
        # src=True (big run): one more input, the game's source (0 online, 1 over-the-board), glob_x[:, 2]
        self.glob_in = nn.Sequential(nn.Linear(GLOB + n_clock + int(src), d), nn.GELU(), nn.Linear(d, d))
        self.shared = nn.Parameter(torch.randn(64 * 64, gab_dim) * 0.02) if gab_dim else None
        self.blocks = nn.ModuleList(BlockV2(d, heads, gab_dim) for _ in range(layers))
        self.norm = nn.RMSNorm(d)
        self.q, self.k = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        self.promo = nn.Parameter(torch.zeros(5))
        self.wdl = nn.Linear(d, 3)
        self.tt = nn.Linear(d, TT_BINS)
        self.d = d
        self.register_buffer("from_idx", torch.as_tensor(FROM), persistent=False)
        self.register_buffer("to_idx", torch.as_tensor(TO), persistent=False)
        self.register_buffer("promo_idx", torch.as_tensor(PROMO), persistent=False)

    @staticmethod
    def fill_history(boards):
        """[B,8,64]: slots that are all empty (before the first position) get the oldest real board."""
        empty = (boards == 0).all(-1)                                   # [B,8]
        oldest = (~empty).long().cumsum(1).argmax(1)                    # index of the last non-empty slot
        old = boards[torch.arange(len(boards), device=boards.device), oldest]
        return torch.where(empty[..., None], old[:, None], boards)

    def clock_features(self, glob, glob_x):
        known = glob[:, 4:5]
        prev_known = glob_x[:, 1:2]
        if self.training and self.clock_drop:
            keep = (torch.rand(len(glob), 1, device=glob.device) >= self.clock_drop).to(glob.dtype)
            known, prev_known = known * keep, prev_known * keep
            glob = torch.cat([glob[:, :4], glob[:, 4:7] * keep, glob[:, 7:]], 1)
        own, opp, prev = glob[:, 5:6], glob[:, 6:7], glob_x[:, 0:1]
        f = torch.cat([fourier(own) * known, fourier(opp) * known, fourier(prev) * prev_known,
                       known, known, prev_known], 1)
        return glob, f

    def forward(self, boards, glob, glob_x=None):
        """boards [B,8,64] uint8, glob [B,20], glob_x [B,2] -> (policy [B,1970], wdl [B,3], think-time [B,63])."""
        if glob_x is None:
            glob_x = glob.new_zeros(len(glob), GLOBX)
        boards = self.fill_history(boards)
        glob, clk = self.clock_features(glob, glob_x)
        x = F.one_hot(boards.long(), 13)[..., 1:].to(glob.dtype)
        x = x.permute(0, 2, 1, 3).reshape(x.shape[0], 64, HIST * 12)
        sq = self.sq_in(x) + self.sq_pos + self.rating_sq(glob[:, :2])[:, None]
        gin = [glob, clk] + ([glob_x[:, 2:3]] if self.src else [])
        h = torch.cat([sq, self.glob_in(torch.cat(gin, 1))[:, None]], 1)
        for blk in self.blocks:
            h = blk(h, self.shared)
        h = self.norm(h)
        s = torch.einsum("bid,bjd->bij", self.q(h[:, :64]), self.k(h[:, :64])) / self.d ** 0.5
        policy = s[:, self.from_idx, self.to_idx] + self.promo[self.promo_idx]
        return policy, self.wdl(h[:, 64]), self.tt(h[:, 64])


def make(preset="s6", **kw):
    if preset in PRESETS_V2:
        return StudentV2(**{**PRESETS_V2[preset], **kw})
    return Student(**{**PRESETS[preset], **kw})


def n_params(m):
    return sum(p.numel() for p in m.parameters())
