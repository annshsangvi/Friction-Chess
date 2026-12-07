"""Turn games.jsonl (+ Allie labels) into training arrays, split by game in time order.

Split (games are in the order Lichess finished them, so test games are LATER than training games):
first 80% train, next 5% validation (picks the best epoch), last 15% test.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .encode import MAXL, OPENING_PLIES, game_arrays, orient_legal

SPLITS = (("train", 0.0, 0.80), ("val", 0.80, 0.85), ("test", 0.85, 1.0))


def load_labels(label_dir):
    """gid -> (p [n,256] fp16, wdl [n,3] fp16)."""
    out = {}
    for f in sorted(Path(label_dir).glob("shard_*.npz")):
        z = np.load(f)
        # read each array ONCE per shard: z["p"] re-reads the file on every access, and a slice of a fresh array keeps
        # that whole array alive (250 games x 30 shards of full copies filled 30 GB of RAM in the first pilot run)
        P, W = z["p"], z["wdl"]
        lo = 0
        for gid, c in zip(z["gid"], z["count"]):
            out[str(gid)] = (P[lo: lo + c], W[lo: lo + c])
            lo += c
    return out


def build(games, labels=None, ply_min=OPENING_PLIES):
    """Dict split -> dict of arrays. Games without a label are dropped when labels are given."""
    n = len(games)
    out = {}
    for name, a, b in SPLITS:
        parts = {k: [] for k in ("boards", "glob", "legal", "target_pos", "ply", "p", "wdl", "gid")}
        for g in games[int(a * n): int(b * n)]:
            if labels is not None and g["id"] not in labels:
                continue
            arr = game_arrays(g, ply_min)
            if arr is None:
                continue
            m = len(arr["ply"])
            parts["boards"].append(arr["boards"])
            parts["glob"].append(arr["glob"])
            parts["legal"].append(orient_legal(arr["legal"], arr["mover_white"]))
            parts["target_pos"].append(arr["target_pos"])
            parts["ply"].append(arr["ply"])
            parts["gid"] += [g["id"]] * m
            if labels is not None:
                p, w = labels[g["id"]]
                assert len(p) == m, f"label rows {len(p)} != positions {m} in game {g['id']}"
                parts["p"].append(p)
                parts["wdl"].append(w)
        d = {k: np.concatenate(v) for k, v in parts.items() if v and k != "gid"}
        d["gid"] = np.array(parts["gid"])
        out[name] = d
    return out


def save(splits, path):
    flat = {f"{s}__{k}": v for s, d in splits.items() for k, v in d.items()}
    np.savez(path, **flat)


def load(path):
    z = np.load(path)
    out = {}
    for key in z.files:
        s, k = key.split("__", 1)
        out.setdefault(s, {})[k] = z[key]
    return out


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("pilot_data.npz"))
    a = ap.parse_args(argv)
    games = [json.loads(l) for l in open(a.games) if l.strip()]
    s = build(games, load_labels(a.labels))
    for k, d in s.items():
        print(k, len(d.get("ply", [])), "positions")
    save(s, a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
