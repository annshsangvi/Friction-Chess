"""Compact training data for the big run: read from disk in batches, never copied whole onto the GPU.

Per position about 0.5 KB instead of ~1.65 KB (15M positions: ~7.5 GB instead of ~25 GB):
  boards.npy    [n_boards, 64] uint8   every position of every game in the absolute frame (history is rebuilt
                                       from the rows before it, so 8 boards are not stored per position)
  board_row     int32   this position's row in boards.npy           ply        int16
  white         uint8   1 if White is to move                        glob       [20] fp16   glob_x [3] fp16
  tt            int8    think-time class (-1 unknown)                target     int16  vocabulary index (absolute)
  legal_bits    [247] uint8  the legal moves as a bit mask over the 1,970-move vocabulary (absolute frame)
  top_idx       [32] int16   Allie's 32 most likely moves (absolute vocabulary, -1 pad)   top_p [32] fp16
  wdl           [3] fp16
The probability Allie puts outside its top 32 is spread evenly over the other legal moves when a batch is made.
BigData.fetch(rows) returns a batch in exactly the format train.py already uses (mover's frame, legal-move lists),
so the model and the loss are unchanged.
"""
from __future__ import annotations

import json, zlib
from pathlib import Path

import chess
import numpy as np

from .encode import (HIST, MAXL, MIRROR_IDX, MOVE_IDX, N_MOVES, OPENING_PLIES, _FLIP, _SWAP, glob_features,
                     legal_abs, parse_tc, raw_board, think_features)

TOPK = 32
NBITS = (N_MOVES + 7) // 8
ROW_FIELDS = {"board_row": ((), np.int32), "ply": ((), np.int16), "white": ((), np.uint8), "glob": ((20,), np.float16),
              "glob_x": ((3,), np.float16), "tt": ((), np.int8), "target": ((), np.int16),
              "legal_bits": ((NBITS,), np.uint8), "top_idx": ((TOPK,), np.int16), "top_p": ((TOPK,), np.float16),
              "wdl": ((3,), np.float16)}


# ------------------------------------------------------------------ labels: Allie's distribution -> top 32
def topk_from_legal(p, legal_abs_padded, k=TOPK):
    """p [n,256] over each position's legal list, legal [n,256] absolute vocabulary (-1 pad) -> (idx [n,k] int16
    absolute vocabulary, -1 pad; prob [n,k] fp16)."""
    p = np.asarray(p, dtype=np.float32)
    order = np.argsort(-p, axis=1, kind="stable")[:, :k]
    prob = np.take_along_axis(p, order, 1)
    idx = np.take_along_axis(np.asarray(legal_abs_padded, dtype=np.int64), order, 1)
    idx = np.where((prob > 0) & (idx >= 0), idx, -1)
    return idx.astype(np.int16), np.where(idx >= 0, prob, 0).astype(np.float16)


def is_val(gid, frac=0.02):
    return (zlib.crc32(str(gid).encode()) % 10_000) < frac * 10_000


# ------------------------------------------------------------------ build
def compact_game(g, top_idx, top_p, wdl, ply_min=OPENING_PLIES):
    """(boards [N,64] uint8, rows dict) for one game; rows are plies ply_min..N-1 and must match the label rows."""
    ucis = g["m"].split()
    n = len(ucis)
    base, inc = parse_tc(g.get("tc"))
    clocks = g.get("clk") or [None] * n
    board = chess.Board()
    boards = np.zeros((n, 64), dtype=np.uint8)
    m = n - ply_min
    assert len(top_idx) == m, f"label rows {len(top_idx)} != positions {m} in game {g['id']}"
    rows = {k: np.zeros((m,) + s, dtype=d) for k, (s, d) in ROW_FIELDS.items()}
    for k, u in enumerate(ucis):
        boards[k] = raw_board(board)
        if k >= ply_min:
            r = k - ply_min
            white = board.turn == chess.WHITE
            rows["ply"][r], rows["white"][r] = k, white
            rows["glob"][r] = glob_features(g["w"], g["b"], base, inc, clocks, k, board, white)
            gx, tt = think_features(base, inc, g.get("clk"), k)
            gx[2] = float(g.get("src") == "otb")
            rows["glob_x"][r], rows["tt"][r] = gx, tt
            rows["target"][r] = MOVE_IDX[u]
            bits = np.zeros(NBITS * 8, dtype=np.uint8)
            bits[legal_abs(board)] = 1
            rows["legal_bits"][r] = np.packbits(bits)
        board.push_uci(u)
    rows["top_idx"], rows["top_p"], rows["wdl"] = top_idx, top_p, wdl
    return boards, rows


def _build_chunk(args):
    games_file, label_file, ply_min, val = args
    games = [json.loads(l) for l in open(games_file) if l.strip()]
    z = np.load(label_file)
    lab, lo = {}, 0
    for gid, c in zip(z["gid"], z["count"]):
        lab[str(gid)] = (lo, lo + int(c))
        lo += int(c)
    I, P, W = z["top_idx"], z["top_p"], z["wdl"]
    out = {"train": [], "val": []}
    for g in games:
        if g["id"] not in lab or len(g["m"].split()) <= ply_min:
            continue
        a, b = lab[g["id"]]
        part = "val" if (val and is_val(g["id"])) else "train"
        out[part].append(compact_game(g, I[a:b], P[a:b], W[a:b], ply_min))
    return out


def build(pairs, out_dirs, ply_min=OPENING_PLIES, workers=4, val=True, log=print):
    """pairs: [(games.jsonl, labels.npz)]. out_dirs: {"train": dir, "val": dir} (val optional). Writes each set as
    a folder of .npy files; returns counts. Two passes: sizes first, then filled memory-mapped files."""
    import multiprocessing as mp
    jobs = [(str(gf), str(lf), ply_min, val and "val" in out_dirs) for gf, lf in pairs]
    pool = mp.Pool(workers) if workers > 1 else None
    it = pool.imap(_build_chunk, jobs) if pool else map(_build_chunk, jobs)
    parts = {s: [] for s in out_dirs}
    tmp = {s: Path(d) / "_parts" for s, d in out_dirs.items()}
    for t in tmp.values():
        t.mkdir(parents=True, exist_ok=True)
    for j, res in enumerate(it):                      # pass 1: each chunk to its own temporary npz (low RAM)
        for s, games in res.items():
            if s not in out_dirs or not games:
                continue
            f = tmp[s] / f"part_{j:05d}.npz"
            np.savez(f, boards=np.concatenate([b for b, _ in games]),
                     glen=np.array([len(b) for b, _ in games]),
                     **{k: np.concatenate([r[k] for _, r in games]) for k in ROW_FIELDS})
            parts[s].append(f)
        if (j + 1) % 20 == 0:
            log(f"  built {j + 1}/{len(jobs)} chunks")
    if pool:
        pool.close()
    counts = {}
    for s, d in out_dirs.items():                     # pass 2: concatenate into the final memory-mapped files
        d = Path(d)
        nb = sum(int(np.load(f)["glen"].sum()) for f in parts[s])
        nr = sum(len(np.load(f)["ply"]) for f in parts[s])
        mm = {"boards": np.lib.format.open_memmap(d / "boards.npy", "w+", np.uint8, (nb, 64))}
        z0 = np.load(parts[s][0]) if parts[s] else None
        for k, (shape, dt) in ROW_FIELDS.items():
            shape = z0[k].shape[1:] if z0 is not None else shape      # top-k width comes from the labels
            mm[k] = np.lib.format.open_memmap(d / f"{k}.npy", "w+", dt, (nr,) + shape)
        ob = orow = 0
        for f in parts[s]:
            z = np.load(f)
            b, m = len(z["boards"]), len(z["ply"])
            mm["boards"][ob: ob + b] = z["boards"]
            # board_row inside the part counts from the part's first board: make it global
            starts = np.repeat(np.concatenate([[0], np.cumsum(z["glen"])[:-1]]), z["glen"] - ply_min)
            mm["board_row"][orow: orow + m] = ob + starts + z["ply"].astype(np.int64)
            for k in ROW_FIELDS:
                if k != "board_row":
                    mm[k][orow: orow + m] = z[k]
            ob, orow = ob + b, orow + m
            f.unlink()
        for v in mm.values():
            v.flush()
        tmp[s].rmdir()
        (d / "meta.json").write_text(json.dumps({"positions": nr, "boards": nb}))
        counts[s] = nr
        log(f"  {s}: {nr:,} positions -> {d}")
    return counts


# ------------------------------------------------------------------ load
class BigData:
    """Memory-mapped compact set; fetch(rows) -> a batch dict of numpy arrays in train.py's format."""

    def __init__(self, folder):
        d = Path(folder)
        self.boards = np.load(d / "boards.npy", mmap_mode="r")
        self.f = {k: np.load(d / f"{k}.npy", mmap_mode="r") for k in ROW_FIELDS}
        self.n = len(self.f["ply"])

    def __len__(self):
        return self.n

    def fetch(self, rows):
        rows = np.sort(np.asarray(rows, dtype=np.int64))        # sorted = sequential disk reads
        f = {k: np.asarray(v[rows]) for k, v in self.f.items()}
        B = len(rows)
        white = f["white"].astype(bool)
        # history: the boards before this one in the same game (rows of a game are contiguous from ply 0)
        j = np.arange(HIST)
        idx = f["board_row"][:, None] - j[None]
        ok = f["ply"][:, None].astype(np.int64) - j[None] >= 0
        hist = np.asarray(self.boards[np.where(ok, idx, 0).reshape(-1)]).reshape(B, HIST, 64)
        hist[~ok] = 0
        blk = ~white
        if blk.any():                                              # mover's frame: mirror and swap colours
            hist[blk] = _SWAP[hist[blk][..., _FLIP]]
        # legal moves in the mover's frame
        mask = np.unpackbits(f["legal_bits"], axis=1)[:, :N_MOVES].astype(bool)
        mask[blk] = mask[blk][:, MIRROR_IDX]
        order = np.argsort(~mask, axis=1, kind="stable")[:, :MAXL]
        valid = np.take_along_axis(mask, order, 1)
        legal = np.where(valid, order, -1).astype(np.int16)
        nleg = mask.sum(1)
        # teacher: top 32 + the rest spread over the other legal moves
        ti = f["top_idx"].astype(np.int64)
        tv = ti >= 0
        ti_m = np.where(tv, np.where(blk[:, None], MIRROR_IDX[np.clip(ti, 0, None)], ti), N_MOVES)  # pad -> spare column
        tp = np.where(tv, f["top_p"].astype(np.float32), 0.0)
        dense = np.zeros((B, N_MOVES + 1), dtype=np.float32)
        np.put_along_axis(dense, ti_m, tp, 1)
        inside = np.zeros((B, N_MOVES + 1), dtype=bool)
        np.put_along_axis(inside, ti_m, tv, 1)
        dense, inside = dense[:, :N_MOVES], inside[:, :N_MOVES]
        rest = mask & ~inside
        left = np.clip(1.0 - tp.sum(1), 0.0, None)
        cnt = np.maximum(rest.sum(1), 1)
        dense += rest * (left / cnt)[:, None]
        p = np.take_along_axis(dense, np.clip(legal, 0, None).astype(np.int64), 1) * valid
        p = p / np.maximum(p.sum(1, keepdims=True), 1e-9)
        tgt = f["target"].astype(np.int64)
        tgt = np.where(blk, MIRROR_IDX[tgt], tgt)
        target_pos = (legal == tgt[:, None]).argmax(1)
        assert (np.take_along_axis(legal, target_pos[:, None], 1)[:, 0] == tgt).all(), "real move not legal?"
        assert (nleg <= MAXL).all()
        return {"boards": hist, "glob": f["glob"].astype(np.float32), "glob_x": f["glob_x"].astype(np.float32),
                "tt": f["tt"].astype(np.int16), "legal": legal, "target_pos": target_pos.astype(np.int16),
                "ply": f["ply"], "p": p.astype(np.float16), "wdl": f["wdl"]}


def to_torch(batch, device):
    import torch
    return {k: torch.from_numpy(np.ascontiguousarray(v)).to(device, non_blocking=True) for k, v in batch.items()}


def batches(data, order, bs, device, start=0, prefetch=2):
    """Yield device batches for order[start*bs:], loading the next ones in a background thread."""
    import queue, threading
    q = queue.Queue(prefetch)
    steps = len(order) // bs

    def work():
        for i in range(start, steps):
            q.put((i, data.fetch(order[i * bs: (i + 1) * bs])))
        q.put(None)
    threading.Thread(target=work, daemon=True).start()
    while (item := q.get()) is not None:
        i, b = item
        yield i, to_torch(b, device)


def teacher_scores(data, bs=4096):
    """Allie's own top-1 / log-loss of the real move on a compact set (with the top-32 + spread rule)."""
    hit = nll = 0.0
    for i in range(0, len(data), bs):
        b = data.fetch(np.arange(i, min(len(data), i + bs)))
        p = b["p"].astype(np.float64)
        t = b["target_pos"].astype(np.int64)
        hit += (p.argmax(1) == t).sum()
        nll += -np.log(np.clip(p[np.arange(len(t)), t], 1e-9, None)).sum()
    n = max(len(data), 1)
    return {"top1": 100 * hit / n, "logloss": nll / n, "n": len(data)}
