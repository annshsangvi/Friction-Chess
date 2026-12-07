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
    if device == "cuda" and dtype == "fp16":
        # FP16 on a 15 GB T4: build the bf16 model on the CPU (RAM is plentiful), convert there, then move to the GPU
        kw = {"device": "cpu", "int8": False, "backend": "torch", "dtype": torch.bfloat16}
        backend = None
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
    m = cls(repo, **kw)   # Allie's loader accepts only bf16/fp32 and blocks .to(): FP16 is converted by hand below
    print(f"loaded {repo} in {time.perf_counter() - t:.0f}s, kwargs={kw}")
    if device == "cuda" and dtype == "fp16":
        cast_fp16(m)
    return m


MODE = {"autocast": False}


def inner(m):
    """Allie's AllieModel wraps .allie (api.Allie) whose .model is the plain-Python Model holding the weights."""
    return m.allie, m.allie.model


def convert_bf16_to_fp16(net, device="cuda"):
    """Weights live in dicts/lists of plain tensors, not nn.Parameters, so nn.Module.to() cannot reach them."""
    import torch
    import gc
    net.graphs = None; net.fast = None   # free the bf16 CUDA-graph pools FIRST (several GB), PyTorch path from here
    gc.collect(); torch.cuda.empty_cache()
    n = [0]
    def conv(x):   # in place, one tensor at a time: the bf16 original is freed as soon as its fp16 copy exists
        if isinstance(x, torch.Tensor):
            n[0] += x.dtype == torch.bfloat16
            return x.to(device=device, dtype=torch.float16) if x.dtype == torch.bfloat16 else x.to(device)
        if isinstance(x, dict):
            for k in list(x): x[k] = conv(x[k])
        elif isinstance(x, list):
            for i in range(len(x)): x[i] = conv(x[i])
        elif isinstance(x, tuple):
            return tuple(conv(v) for v in x)
        return x
    for k, v in list(vars(net).items()):
        if k in ("graphs", "fast", "dtype", "device"): continue
        setattr(net, k, conv(v))
    torch.cuda.empty_cache()
    net.dtype = torch.float16; net.device = torch.device(device)
    return n[0]


def cast_fp16(m):
    """Real FP16: convert every bf16 tensor of the inner Model, switch it to the plain PyTorch path
    (the CUDA-graph fast path was built for bf16), then check one prediction runs."""
    api, net = inner(m)
    n = convert_bf16_to_fp16(net)
    api.sessions = []
    print(f"converted {n} tensors to fp16 (model.dtype now {net.dtype}); graphs/fast disabled -> PyTorch path")
    if n == 0:
        raise SystemExit("no bf16 tensors found to convert: Allie's internals differ from what this script expects")
    try:
        pred(m, builtin_pos()); print("fp16: forward works")
    except Exception as e:
        raise SystemExit(f"FP16 forward failed ({type(e).__name__}: {str(e)[:300]}). Judge Gate A from the bf16 cells.")


def builtin_pos():
    g = builtin_games()[0]
    return (g["m"].split()[:20], 2500, 2500, None)


def describe(m):
    import torch
    print("type:", type(m).__module__, type(m).__name__)
    try:
        api, net = inner(m)
        print("inner:", type(api).__name__, type(net).__name__, "dtype", net.dtype, "fast", type(net.fast).__name__,
              "graphs", type(net.graphs).__name__)
    except Exception as e:
        print("could not reach m.allie.model:", e)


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


def run_batch(m, pos, sizes=(1, 8, 16, 32)):
    """True batching with Allie's own step(): capture the real (ids, feats, boards) tensors that predict()
    feeds the model for each position, then run N games in ONE step() call.
      batched_prefill_ms_per_pos: N whole games from scratch (what the search does for new lines)
      batched_decode_ms_per_pos : N games that each add one token on top of a cached prefix (siblings/next moves)"""
    import sys, torch
    api, net = inner(m)
    mod = sys.modules[type(net).__module__]
    Cache, step = mod.Cache, mod.step
    apimod = sys.modules[type(api).__module__]
    grabbed = []
    orig = apimod.step
    def spy(model, items, *a, **k):
        grabbed.append([(ids.clone(), f.clone(), b.clone()) for _, ids, f, b in items])
        return orig(model, items, *a, **k)
    apimod.step = spy
    try:
        for p in pos:
            api.sessions = []              # force a from-scratch prefill so the whole game is captured
            pred(m, p)
    finally:
        apimod.step = orig
    games = [g[0] for g in grabbed]       # (ids, feats, boards) of the full game
    games = [g for g in games if g[0].numel() >= 2]
    out = {"captured_games": len(games)}
    caches = {}
    for n in sizes:
        gs = (games * (n // max(len(games), 1) + 1))[:n]
        if len(gs) < n: continue
        try:
            cs = [Cache(net) for _ in range(n)]
            def prefill():
                for c in cs: c.truncate(0)
                return step(net, [(c, g[0], g[1], g[2]) for c, g in zip(cs, gs)])
            prefill(); _, ms = timeit(prefill)
            out[f"prefill_{n}_ms_per_pos"] = round(ms / n, 2)
            def decode():
                for c, g in zip(cs, gs): c.truncate(g[0].numel() - 1)
                return step(net, [(c, g[0][-1:], g[1][-1:], g[2][-1:]) for c, g in zip(cs, gs)])
            decode(); _, ms = timeit(decode)
            out[f"decode_{n}_ms_per_pos"] = round(ms / n, 2)
            out["graphs_active"] = net.graphs is not None
        except Exception as e:
            out[f"batch_{n}_error"] = f"{type(e).__name__}: {str(e)[:200]}"
    return out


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
    if a.device == "cuda":
        try:
            res["batch"] = run_batch(m, pos)
            ks = [v for k, v in res["batch"].items() if k.startswith("decode_") and not k.endswith("error")]
            pk = [v for k, v in res["batch"].items() if k.startswith("prefill_") and not k.endswith("error")]
            if ks: res["batched_ms_per_pos"] = min(ks + pk)   # best batched cost per position
        except Exception as e:
            res["batch"] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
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
