"""Label every position of every game with Allie 2.0's move probabilities, win/draw/loss, in whole-game passes.

Allie is a causal transformer over [header, move 1, move 2, ...], so ONE forward over a whole game gives its
prediction at every ply (model.step(..., every=True), PyTorch backend only). That replaces one call per
position (the 9-50 ms/position we measured in Phase 1) by one call per game; --probe prints the real speed.

  python -m student.allie_label --games games.jsonl --out labels/ --probe      # self-check + timing, labels nothing
  python -m student.allie_label --games games.jsonl --out labels/              # label all, resumable by shard

Output shards labels/shard_00000.npz: gid (str), count (positions per game), p [n, 256] fp16 (probabilities over the
legal moves in encode.legal_abs order, 0 pad), wdl [n, 3] fp16 (mover's win/draw/loss).
"""
from __future__ import annotations

import argparse, json, os, sys, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .encode import MAXL, OPENING_PLIES, game_arrays, parse_tc

HEADER_LEN = 11  # tokens before the first move (BOS, base, increment, 4+4 rating digits)
MOVE_START = 378  # Allie token of vocabulary move 0
WDL = slice(2413, 2416)


def ops_from_allie(m):
    """Pull the pieces we need out of a loaded Allie (the Hugging Face wrapper or allie.lichess.api.Allie)."""
    api = m.allie if hasattr(m, "allie") else m
    net = api.model
    if getattr(net, "fast", None) is not None or getattr(net, "graphs", None) is not None:
        raise SystemExit("Allie was loaded with a fast backend; whole-game labelling needs backend='torch'. Send me this line.")
    mod = sys.modules[type(net).__module__]
    apimod = sys.modules[type(api).__module__]
    return SimpleNamespace(step=mod.step, Cache=mod.Cache, net=net, header=apimod.header, features=apimod.features,
                           fill=apimod.fill, advance=apimod.advance, START=apimod.START, MOVE_ID=apimod.MOVE_ID,
                           device=net.device, api=api)


def load_allie(repo="yimingzhang/allie-2.0"):
    """BF16 on the GPU, PyTorch backend: the only backend whose step() can return logits at every token."""
    import torch
    from transformers import AutoModel
    try:
        from allie.lichess.api import Allie
        return Allie.from_pretrained(repo, device="cuda", dtype=torch.bfloat16, backend="torch")
    except ImportError:
        return AutoModel.from_pretrained(repo, trust_remote_code=True, device="cuda", dtype=torch.bfloat16,
                                         backend="torch")


def game_inputs(game, ops):
    """(token ids, features [T,3], boards [T,68] uint8) of a whole game, built exactly as Allie.analyze builds them."""
    ucis = game["m"].split()
    base, inc = parse_tc(game.get("tc"))
    clocks = game.get("clk") or [None] * len(ucis)
    known = base if any(c is not None for c in clocks) or not ucis else None
    clocks = ops.fill([None if c is None else int(c) for c in clocks], known)
    tokens = ops.header(base, inc, game["w"], game["b"]) + [ops.MOVE_ID[m] for m in ucis]
    assert len(tokens) - len(ucis) == HEADER_LEN
    feats = [ops.features(p - HEADER_LEN + 1, known, inc, clocks) if p >= HEADER_LEN - 1 else [-1] * 3
             for p in range(len(tokens))]
    boards = [ops.START]
    while len(boards) < len(tokens):
        p = len(boards)
        boards.append(ops.advance(boards[-1], tokens[p]) if p >= HEADER_LEN else ops.START)
    import torch
    return (torch.tensor(tokens), torch.tensor(feats, dtype=torch.float32),
            torch.tensor(np.frombuffer(b"".join(boards), np.uint8).reshape(-1, 68).copy()))


def label_batch(games, ops, ply_min=OPENING_PLIES, topk=None):
    """One forward over several whole games. Returns [(p [n,256] fp16, wdl [n,3] fp16)] per game, rows = plies
    ply_min..N-1 (row r of a game's logits predicts move r - 10).
    topk=k (big run): [(idx [n,k] int16 absolute vocabulary, -1 pad; prob [n,k] fp16, wdl [n,3] fp16)] instead."""
    import torch
    items, arrs = [], []
    for g in games:
        ids, feats, boards = game_inputs(g, ops)
        items.append((ops.Cache(ops.net), ids, feats, boards))
        arrs.append(game_arrays(g, ply_min))
    z_all = ops.step(ops.net, items, every=True)           # [sum tokens, 2432] fp32
    out, lo = [], 0
    dev = z_all.device
    for (cache, ids, _, _), g, a in zip(items, games, arrs):
        z = z_all[lo: lo + len(ids)]
        lo += len(ids)
        rows = torch.as_tensor(a["ply"] + HEADER_LEN - 1, device=dev)               # logits after token p predict move p-10
        legal = torch.as_tensor(a["legal"].astype(np.int64), device=dev)
        valid = legal >= 0
        zz = z[rows].gather(1, MOVE_START + legal.clamp(min=0)).masked_fill(~valid, float("-inf"))
        p = torch.softmax(zz.double(), 1).masked_fill(~valid, 0.0)
        wdl = torch.softmax(z[rows][:, WDL].double(), 1)
        if topk:
            v, o = p.topk(topk, dim=1)
            idx = legal.gather(1, o)
            idx = torch.where((v > 0) & (idx >= 0), idx, torch.full_like(idx, -1))
            out.append((idx.short().cpu().numpy(), torch.where(idx >= 0, v, 0).half().cpu().numpy(),
                        wdl.half().cpu().numpy()))
            continue
        out.append((p.half().cpu().numpy(), wdl.half().cpu().numpy()))
    return out


def batches(games, token_budget):
    """Groups of games (longest first so batches are even) up to token_budget tokens."""
    order = sorted(range(len(games)), key=lambda i: -len(games[i]["m"].split()))
    cur, tok = [], 0
    for i in order:
        t = len(games[i]["m"].split()) + HEADER_LEN
        if cur and tok + t > token_budget:
            yield cur
            cur, tok = [], 0
        cur.append(i)
        tok += t
    if cur:
        yield cur


def label_all(games, ops, token_budget=1600, ply_min=OPENING_PLIES, log=print, topk=None):
    """Label every game, halving the batch on a CUDA out-of-memory error. Yields (game index, p, wdl)."""
    import torch
    t0, done, positions, last = time.time(), 0, 0, 0
    todo = list(batches(games, token_budget))
    while todo:
        idx = todo.pop(0)
        try:
            res = label_batch([games[i] for i in idx], ops, ply_min, topk=topk)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(idx) == 1:
                log(f"  game {games[idx[0]]['id']} too long for the GPU, skipped")
                continue
            h = len(idx) // 2
            todo = [idx[:h], idx[h:]] + todo
            log(f"  out of memory with {len(idx)} games, retrying with {h}")
            continue
        for i, r in zip(idx, res):
            yield (i,) + tuple(r)
            done += 1
            positions += len(r[0])
        if done - last >= 40 or done == len(games):
            last = done
            el = time.time() - t0
            log(f"  {done}/{len(games)} games, {positions} positions, {el:.0f}s, {1000 * el / max(positions, 1):.2f} ms/position, "
                f"about {el / done * (len(games) - done) / 60:.1f} min left in this shard")


def selfcheck(games, m, ops, n=3, log=print):
    """Whole-game labels must equal Allie's own predict() at the same positions (else row alignment is wrong)."""
    res = label_batch(games[:n], ops)
    worst_tv, agree, tot = 0.0, 0, 0
    for g, (p, w) in zip(games[:n], res):
        a = game_arrays(g, OPENING_PLIES)
        ucis = g["m"].split()
        for r in (0, len(p) // 2, len(p) - 1):
            k = int(a["ply"][r])
            ref = dict(m.predict(ucis[:k], white_elo=g["w"], black_elo=g["b"], time_control=g["tc"], clocks=g["clk"][:k]))
            from .encode import MOVES
            leg = a["legal"][r][: a["nlegal"][r]]
            mine = {MOVES[i]: float(p[r][j]) for j, i in enumerate(leg)}
            tv = 0.5 * sum(abs(mine.get(u, 0) - ref.get(u, 0)) for u in set(mine) | set(ref))
            worst_tv = max(worst_tv, tv)
            agree += max(mine, key=mine.get) == max(ref, key=ref.get)
            tot += 1
    ok = worst_tv < 0.05 and agree == tot
    log(f"self-check vs Allie.predict: top-1 agreement {agree}/{tot}, worst total-variation distance {worst_tv:.4f} -> "
        + ("OK" if ok else "MISMATCH: do NOT label with this setup, send me this line"))
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("labels"))
    ap.add_argument("--repo", default="yimingzhang/allie-2.0")
    ap.add_argument("--token-budget", type=int, default=1600)
    ap.add_argument("--shard-games", type=int, default=250)
    ap.add_argument("--probe", action="store_true", help="self-check and time 40 games, label nothing")
    ap.add_argument("--hf-repo", help="private Hugging Face repo: each shard is uploaded as it finishes, and shards "
                    "already there are skipped (needs HF_TOKEN)")
    ap.add_argument("--hf-prefix", default="labels", help="folder inside the repo")
    ap.add_argument("--max-hours", type=float, default=7.0, help="stop cleanly after this long (rerun to continue)")
    a = ap.parse_args(argv)
    games = [json.loads(l) for l in open(a.games) if l.strip()]
    m = load_allie(a.repo)
    ops = ops_from_allie(m)
    if not selfcheck(games, m, ops):
        sys.exit(1)
    if a.probe:
        sub = games[:40]
        t = time.time()
        n = sum(len(p) for _, p, _ in label_all(sub, ops, a.token_budget))
        el = time.time() - t
        import torch
        print(json.dumps({"probe_positions": n, "seconds": round(el, 1), "ms_per_position": round(1000 * el / n, 3),
                          "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1),
                          "estimate_minutes_for_all_games": round(el / len(sub) * len(games) / 60, 1)}))
        return
    from .checkpoint import Store, TimeGuard
    store = Store(a.out, repo=a.hf_repo, prefix=a.hf_prefix)
    guard = TimeGuard(a.max_hours)
    remote = set(store.remote_names())
    for s0 in range(0, len(games), a.shard_games):
        f = a.out / f"shard_{s0 // a.shard_games:05d}.npz"
        if store.has(f.name, remote):
            continue
        if guard.stop():
            store.wait()
            print(f"time guard: stopped after {guard.elapsed_h():.2f} h with shards saved; run again to continue")
            return
        chunk = games[s0: s0 + a.shard_games]
        got = {i: (p, w) for i, p, w in label_all(chunk, ops, a.token_budget)}
        keep = [i for i in range(len(chunk)) if i in got]
        np.savez(a.out / ('tmp_' + f.name), gid=np.array([chunk[i]["id"] for i in keep]), count=np.array([len(got[i][0]) for i in keep]),
                 p=np.concatenate([got[i][0] for i in keep]), wdl=np.concatenate([got[i][1] for i in keep]))
        os.replace(a.out / ("tmp_" + f.name), f)              # atomic: a half-written shard never counts as done
        store.put_file(f)
        print("saved", f, flush=True)
    store.wait()
    print("labelling finished" + (f" ({store.upload_errors} uploads FAILED, see above)" if store.upload_errors else ""))


if __name__ == "__main__":
    main()
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)          # uploads were waited for; do not let a lingering library thread keep the process alive
