"""Phase 1 speed gate for Allie (same script on Kaggle GPU and on the Mac CPU).

  Kaggle (T4):  python allie_speed.py --device cuda --dtype fp16
  Mac (int8):   python allie_speed.py --device cpu --threads 8
  more:         --dtype bf16 | fp16 | default   --active-experts 8   --compare-to bf16
  real games:   --testset path/to/testset.jsonl   (else 2 famous public-domain games are used)

Measures ms per position three ways: one game extended by a move (KV-cache best case), independent
positions one at a time (what a search tree does), and, when the model exposes a batch method,
many positions in one call. Then prints PASS/FAIL against Gate A (<=2 ms batched on GPU,
<=30 ms single on the Mac CPU) and writes a JSON file. --compare-to DTYPE re-runs the same positions
in that dtype and reports top-1 agreement and total-variation distance (is FP16 as accurate?).

The Allie API is only partly documented, so the script first prints what the loaded object offers
and tries each optional feature inside try/except: a failure is reported, not fatal.
"""
from __future__ import annotations

import argparse, io, json, platform, statistics, sys, time
from pathlib import Path

import chess, chess.pgn

GAMES = [  # Morphy-Duke of Brunswick 1858; Byrne-Fischer 1956 (public domain)
    "1.e4 e5 2.Nf3 d6 3.d4 Bg4 4.dxe5 Bxf3 5.Qxf3 dxe5 6.Bc4 Nf6 7.Qb3 Qe7 8.Nc3 c6 9.Bg5 b5 10.Nxb5 cxb5 "
    "11.Bxb5+ Nbd7 12.O-O-O Rd8 13.Rxd7 Rxd7 14.Rd1 Qe6 15.Bxd7+ Nxd7 16.Qb8+ Nxb8 17.Rd8#",
    "1.Nf3 Nf6 2.c4 g6 3.Nc3 Bg7 4.d4 O-O 5.Bf4 d5 6.Qb3 dxc4 7.Qxc4 c6 8.e4 Nbd7 9.Rd1 Nb6 10.Qc5 Bg4 "
    "11.Bg5 Na4 12.Qa3 Nxc3 13.bxc3 Nxe4 14.Bxe7 Qb6 15.Bc4 Nxc3 16.Bc5 Rfe8+ 17.Kf1 Be6 18.Bxb6 Bxc4+ "
    "19.Kg1 Ne2+ 20.Kf1 Nxd4+ 21.Kg1 Ne2+ 22.Kf1 Nc3+ 23.Kg1 axb6 24.Qb4 Ra4 25.Qxb6 Nxd1 26.h3 Rxa2 "
    "27.Kh2 Nxf2 28.Re1 Rxe1 29.Qd8+ Bf8 30.Nxe1 Bd5 31.Nf3 Ne4 32.Qb8 b5 33.h4 h5 34.Ne5 Kg7 35.Kg1 Bc5+",
]


def builtin_games():
    out = []
    for txt in GAMES:
        b, mv = chess.Board(), []
        for tok in txt.split():
            if tok[0].isdigit() and "." in tok:
                tok = tok.split(".", 1)[1]
            if not tok:
                continue
            m = b.parse_san(tok); mv.append(m.uci()); b.push(m)
        out.append({"m": " ".join(mv), "w": 2500, "b": 2500, "tc": "5400+30"})
    return out


def load_games(path):
    if not path:
        return builtin_games()
    return [json.loads(l) for l in open(path) if l.strip()]


def positions(games, n):
    """(moves_so_far, white_elo, black_elo, tc) for plies 10.. spread over the games."""
    pool = []
    for g in games:
        mv = g["m"].split()
        pool += [(mv[:p], g["w"], g["b"], g.get("tc")) for p in range(10, len(mv), 3)]
    step = max(1, len(pool) // n)
    return pool[::step][:n]


def load(repo, device, dtype, threads, experts, backend=None):
    import torch
    from transformers import AutoModel
    kw = {"device": device}
    if device == "cpu":
        kw["int8"] = dtype != "bf16"   # CPU default and the Mac path: int8; --dtype bf16 keeps BF16
        if threads: kw["threads"] = threads
    if experts: kw["active_experts"] = experts
    if backend: kw["backend"] = backend   # "torch" = plain PyTorch, "fast" = Allie's own kernels
    if device == "cuda" and dtype == "bf16":
        import torch
        kw["dtype"] = torch.bfloat16
    t = time.perf_counter()
    try:
        from allie.lichess.api import Allie
        cls = Allie.from_pretrained
    except ImportError:
        cls = lambda r, **k: AutoModel.from_pretrained(r, trust_remote_code=True, **k)
    m = cls(repo, **kw)   # Allie's loader accepts only bf16/fp32 and blocks .to(): FP16 is cast by hand below
    print(f"loaded {repo} in {time.perf_counter() - t:.0f}s, kwargs={kw}")
    if device == "cuda" and dtype == "fp16":
        cast_fp16(m)
    return m


MODE = {"autocast": False}


def find_modules(obj, depth=4, seen=None):
    """Top-most torch Modules reachable from obj through attributes (Allie hides its net a few levels down)."""
    import torch
    seen = seen if seen is not None else set()
    found = []
    if id(obj) in seen or depth < 0: return found
    seen.add(id(obj))
    if isinstance(obj, torch.nn.Module): return [obj]
    for v in (vars(obj).values() if hasattr(obj, "__dict__") else []):
        if isinstance(v, (str, int, float, bool, type(None))): continue
        found += find_modules(v, depth - 1, seen)
    return found


def cast_all(m, dtype):
    import torch
    mods = find_modules(m)
    for mod in mods:
        torch.nn.Module.to(mod, dtype)   # base-class .to(): bypasses Allie's NotImplementedError override
    return len(mods)


def cast_fp16(m):
    """Load was BF16; cast the weights to FP16 by hand. If one prediction then fails (custom BF16-only
    kernels or cache dtype), undo and fall back to running BF16 weights under fp16 autocast."""
    import torch
    print(f"cast {cast_all(m, torch.float16)} module(s) to fp16")
    try:
        pred(m, builtin_pos())
        print("fp16 weights: forward works")
    except Exception as e:
        print(f"fp16 weights FAILED ({type(e).__name__}: {str(e)[:200]}); back to bf16 + fp16 autocast")
        cast_all(m, torch.bfloat16)
        MODE["autocast"] = True
        try:
            pred(m, builtin_pos()); print("fp16 autocast: forward works")
        except Exception as e2:
            raise SystemExit(f"FP16 not possible with this Allie build ({type(e2).__name__}: {str(e2)[:300]}). "
                             "Run the bf16 and --backend torch cells instead and judge Gate A from those.")


def builtin_pos():
    g = builtin_games()[0]
    return (g["m"].split()[:20], 2500, 2500, None)


def describe(m):
    import torch
    print("type:", type(m).__module__, type(m).__name__)
    print("public methods:", sorted(a for a in dir(m) if not a.startswith("_") and callable(getattr(m, a, None)))[:60])
    dts = {}
    for v in find_modules(m):
        if True:
            for p in v.parameters():
                dts[str(p.dtype)] = dts.get(str(p.dtype), 0) + p.numel()
    print("parameter dtypes (count):", dts)


def sync():
    try:
        import torch
        if torch.cuda.is_available(): torch.cuda.synchronize()
    except Exception:
        pass


def pred(m, p):
    mv, w, b, tc = p
    if MODE["autocast"]:
        import torch
        with torch.autocast("cuda", dtype=torch.float16):
            return dict(m.predict(mv, white_elo=w, black_elo=b, time_control=tc, clocks=[None] * len(mv)))
    return dict(m.predict(mv, white_elo=w, black_elo=b, time_control=tc, clocks=[None] * len(mv)))


def timeit(f):
    sync(); t = time.perf_counter(); r = f(); sync()
    return r, 1000 * (time.perf_counter() - t)


def pct(xs, q):
    xs = sorted(xs); return xs[min(len(xs) - 1, int(q * len(xs)))]


def run_speed(m, pos, game):
    res = {}
    for p in pos[:2]: pred(m, p)   # warm-up
    mv = game["m"].split()
    nm = [timeit(lambda k=k: pred(m, (mv[:k], game["w"], game["b"], game.get("tc"))))[1]
          for k in range(10, min(len(mv), 50))]   # same game, one more move each: cache reuse
    res["next_move_ms"] = {"median": round(statistics.median(nm), 1), "p90": round(pct(nm, .9), 1)}
    ind = [timeit(lambda p=p: pred(m, p))[1] for p in pos]   # unrelated positions, no cache help
    res["independent_ms"] = {"median": round(statistics.median(ind), 1), "p90": round(pct(ind, .9), 1)}
    for name in ("predict_batch", "predict_many", "batch_predict", "predict_batched"):
        fn = getattr(m, name, None)
        if not fn: continue
        try:
            arg = [dict(moves=p[0], white_elo=p[1], black_elo=p[2], time_control=p[3]) for p in pos[:16]]
            try: _, ms = timeit(lambda: fn(arg))
            except TypeError:
                _, ms = timeit(lambda: fn([p[0] for p in pos[:16]], white_elo=[p[1] for p in pos[:16]],
                                          black_elo=[p[2] for p in pos[:16]]))
            res["batched_ms_per_pos"] = round(ms / 16, 2); res["batch_method"] = name
            break
        except Exception as e:
            res.setdefault("batch_errors", []).append(f"{name}: {type(e).__name__}: {e}"[:200])
    if "batched_ms_per_pos" not in res:
        res["batched_ms_per_pos"] = None
        res["batch_note"] = "no usable batch method found; see 'public methods' above and report it"
    return res


def gate(res, device):
    if device == "cuda":
        b = res.get("batched_ms_per_pos")
        if b is None: return "UNDECIDED (no batch API found); single-position median %.1f ms" % res["independent_ms"]["median"]
        return f"Gate A GPU (<=2 ms batched): {'PASS' if b <= 2 else 'FAIL'} ({b} ms)"
    s = res["independent_ms"]["median"]
    return f"Gate A Mac (<=30 ms/position): {'PASS' if s <= 30 else 'FAIL'} ({s} ms independent, {res['next_move_ms']['median']} ms cached)"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", default="yimingzhang/allie-2.0")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--dtype", default="default", choices=["default", "fp16", "bf16"])
    p.add_argument("--threads", type=int)
    p.add_argument("--backend", choices=["torch", "fast"], help="plain PyTorch or Allie's own kernels")
    p.add_argument("--active-experts", type=int, help="8 = half the experts: faster, slightly less accurate")
    p.add_argument("--testset")
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--compare-to", choices=["bf16", "fp16"], help="re-run in this dtype and compare predictions")
    p.add_argument("--out", type=Path, default=Path("allie_speed_result.json"))
    a = p.parse_args(argv)

    games = load_games(a.testset); pos = positions(games, a.n)
    print(f"{len(pos)} positions from {len(games)} games")
    m = load(a.repo, a.device, a.dtype, a.threads, a.active_experts, a.backend)
    describe(m)
    res = run_speed(m, pos, games[0])
    res.update(model=a.repo, device=a.device, dtype=a.dtype, backend=a.backend, fp16_autocast=MODE["autocast"], active_experts=a.active_experts,
               threads=a.threads, platform=platform.platform(), machine=platform.machine())
    try:
        import torch
        if a.device == "cuda":
            res["gpu"] = torch.cuda.get_device_name(0); res["cuda_peak_mb"] = round(torch.cuda.max_memory_allocated() / 1e6)
    except Exception: pass
    res["gate"] = gate(res, a.device)

    if a.compare_to:
        mine = [pred(m, q) for q in pos]
        del m
        try:
            import gc, torch; gc.collect(); torch.cuda.empty_cache()
        except Exception: pass
        MODE["autocast"] = False
        ref_m = load(a.repo, a.device, a.compare_to, a.threads, a.active_experts, a.backend)
        ref = [pred(ref_m, q) for q in pos]
        agree = statistics.mean(max(x, key=x.get) == max(y, key=y.get) for x, y in zip(mine, ref))
        tv = statistics.mean(0.5 * sum(abs(x.get(k, 0) - y.get(k, 0)) for k in set(x) | set(y)) for x, y in zip(mine, ref))
        res["compare"] = {"vs": a.compare_to, "top1_agreement": round(agree, 3), "mean_total_variation": round(tv, 4),
                          "verdict": "accuracy unchanged" if agree >= 0.97 and tv <= 0.03 else "CHECK: predictions differ"}
    print(json.dumps(res, indent=1))
    a.out.write_text(json.dumps(res, indent=1))
    print("saved", a.out)


if __name__ == "__main__":
    main()
