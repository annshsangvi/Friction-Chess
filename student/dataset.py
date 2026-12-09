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
        parts = {k: [] for k in ("boards", "glob", "glob_x", "tt", "legal", "target_pos", "ply", "p", "wdl", "gid")}
        for g in games[int(a * n): int(b * n)]:
            if labels is not None and g["id"] not in labels:
                continue
            arr = game_arrays(g, ply_min)
            if arr is None:
                continue
            m = len(arr["ply"])
            parts["boards"].append(arr["boards"])
            parts["glob"].append(arr["glob"])
            parts["glob_x"].append(arr["glob_x"])
            parts["tt"].append(arr["tt"])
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
    if Path(path).is_dir():
        return load_dir(path)
    z = np.load(path)
    out = {}
    for key in z.files:
        s, k = key.split("__", 1)
        out.setdefault(s, {})[k] = z[key]
    return out


# ------------------------------------------------------------------ scale build: straight to disk, no big lists
FIELDS = {"boards": ((8, 64), np.uint8), "glob": ((20,), np.float32), "glob_x": ((3,), np.float32), "tt": ((), np.int16),
          "legal": ((256,), np.int16),
          "target_pos": ((), np.int16), "ply": ((), np.int16), "p": ((256,), np.float16), "wdl": ((3,), np.float16)}


def split_of(i, n, mode="frac"):
    """Split name of game number i of n. 'frac' = the pilot's 80/5/15 by time. 'pilot8k' = the SAME validation and test
    games as the 8,000-game pilot (games 6400-6800 and 6800-8000, so results are comparable), everything else train."""
    if mode == "pilot8k":
        return "val" if 6400 <= i < 6800 else "test" if 6800 <= i < 8000 else "train"
    for name, a, b in SPLITS:
        if int(a * n) <= i < int(b * n):
            return name
    return "train"


def _work(args):
    g, ply_min = args
    a = game_arrays(g, ply_min)
    if a is None:
        return None
    a["legal"] = orient_legal(a["legal"], a["mover_white"])
    return a


def build_to_dir(games, labels, out_dir, ply_min=OPENING_PLIES, mode="frac", workers=4, log=print):
    """Write out_dir/{train,val,test}/{field}.npy, filling pre-sized memory-mapped files game by game (peak RAM is the
    labels plus a few games, not several copies of the data). Games without labels are skipped."""
    import multiprocessing as mp
    out_dir = Path(out_dir)
    n = len(games)
    keep = [(i, g) for i, g in enumerate(games) if g["id"] in labels and len(g["m"].split()) > ply_min]
    counts = {s: 0 for s, _, _ in SPLITS}
    for i, g in keep:
        counts[split_of(i, n, mode)] += len(g["m"].split()) - ply_min
    mm = {}
    for s, c in counts.items():
        (out_dir / s).mkdir(parents=True, exist_ok=True)
        for k, (shape, dt) in FIELDS.items():
            mm[s, k] = np.lib.format.open_memmap(out_dir / s / f"{k}.npy", mode="w+", dtype=dt, shape=(c,) + shape)
    log(f"positions: {counts}")
    fill = {s: 0 for s in counts}
    jobs = ((g, ply_min) for _, g in keep)
    pool = mp.Pool(workers) if workers > 1 else None
    it = pool.imap(_work, jobs, chunksize=16) if pool else map(_work, jobs)
    for done, ((i, g), a) in enumerate(zip(keep, it), 1):
        s = split_of(i, n, mode)
        m, lo = len(a["ply"]), fill[s]
        p, w = labels[g["id"]]
        assert len(p) == m, f"label rows {len(p)} != positions {m} in game {g['id']}"
        for k in ("boards", "glob", "glob_x", "tt", "legal", "target_pos", "ply"):
            mm[s, k][lo: lo + m] = a[k]
        mm[s, "p"][lo: lo + m], mm[s, "wdl"][lo: lo + m] = p, w
        fill[s] += m
        if done % 5000 == 0:
            log(f"  built {done}/{len(keep)} games")
    if pool:
        pool.close()
    assert fill == counts, (fill, counts)
    for v in mm.values():
        v.flush()
    (out_dir / "counts.json").write_text(json.dumps(counts))
    log(f"wrote {out_dir}: {counts}")
    return counts


def load_dir(out_dir):
    """Memory-mapped splits (nothing is read until used)."""
    out_dir = Path(out_dir)
    return {s: {k: np.load(out_dir / s / f"{k}.npy", mmap_mode="r") for k in FIELDS if (out_dir / s / f"{k}.npy").exists()}
            for s in ("train", "val", "test")}       # folders built before glob_x / tt existed load without them


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("pilot_data.npz"))
    ap.add_argument("--to-dir", action="store_true", help="scale build: --out is a folder of memory-mapped arrays")
    ap.add_argument("--split", default="frac", choices=["frac", "pilot8k"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--hf-repo", help="first download any label shards that exist only in this private repo (fresh session)")
    ap.add_argument("--hf-prefix", default="labels")
    a = ap.parse_args(argv)
    if a.hf_repo:
        from .checkpoint import Store
        st = Store(a.labels, repo=a.hf_repo, prefix=a.hf_prefix)
        got = [st.fetch(n) for n in st.remote_names() if n.startswith("shard_") and n.endswith(".npz")]
        print(f"label shards available locally: {len(list(Path(a.labels).glob('shard_*.npz')))} ({len(got)} in the repo)")
    games = [json.loads(l) for l in open(a.games) if l.strip()]
    if a.to_dir:
        build_to_dir(games, load_labels(a.labels), a.out, mode=a.split, workers=a.workers)
        return
    s = build(games, load_labels(a.labels))
    for k, d in s.items():
        print(k, len(d.get("ply", [])), "positions")
    save(s, a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
