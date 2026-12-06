"""Read bench_results/ and print the comparison (also written to bench_results/report.md).

All models are compared on the SAME positions: those every listed model scored. Confidence
intervals are 95% bootstrap intervals that resample whole games (positions from one game are not
independent). "vs <baseline>" columns are paired differences on the same positions, which are much
tighter than comparing two separate intervals.

  python report.py                         # every model found in bench_results/
  python report.py --models maia2 elite allie-2.1 --baseline maia2
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

FLOOR = 1e-6   # log-loss of a move given probability 0 is capped at -ln(1e-6) = 13.8


def load(res_dir: Path, models):
    data = {}
    for m in models:
        rows = common.read_jsonl(res_dir / f"{m}.jsonl")
        data[m] = {(r["id"], r["ply"]): r for r in rows}
    return data


def game_arrays(keys, data, models, metric):
    """Per game: sum of the metric and count, for each model -> arrays (n_games, n_models)."""
    by_game = defaultdict(list)
    for k in keys:
        by_game[k[0]].append(k)
    gids = sorted(by_game)
    S = np.zeros((len(gids), len(models))); N = np.zeros(len(gids))
    for gi, g in enumerate(gids):
        ks = by_game[g]; N[gi] = len(ks)
        for mi, m in enumerate(models):
            S[gi, mi] = sum(metric(data[m][k]) for k in ks)
    return S, N


def boot(S, N, reps=1000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(N), size=(reps, len(N)))
    return S[idx].sum(1) / N[idx].sum(1)[:, None]   # (reps, n_models)


def fmt_ci(point, lo, hi, scale, dec):
    return f"{point * scale:.{dec}f} [{lo * scale:.{dec}f}, {hi * scale:.{dec}f}]"


def table(title, keys, data, models, base, reps):
    if len(keys) < 30:
        return f"\n### {title}\n\nonly {len(keys)} positions, skipped\n"
    ngames = len({k[0] for k in keys})
    out = [f"\n### {title}\n", f"{len(keys):,} positions from {ngames:,} games\n",
           f"| model | top-1 % | log-loss | top-1 vs {base} (pp) | log-loss vs {base} |",
           "|---|---|---|---|---|"]
    t1 = lambda r: float(r["top1"])
    ll = lambda r: -math.log(max(r["p"], FLOOR))
    S1, N = game_arrays(keys, data, models, t1)
    S2, _ = game_arrays(keys, data, models, ll)
    B1, B2 = boot(S1, N, reps), boot(S2, N, reps)
    P1, P2 = S1.sum(0) / N.sum(), S2.sum(0) / N.sum()
    bi = models.index(base)
    for mi, m in enumerate(models):
        c1 = np.percentile(B1[:, mi], [2.5, 97.5]); c2 = np.percentile(B2[:, mi], [2.5, 97.5])
        if mi == bi:
            d1 = d2 = "-"
        else:
            e1 = B1[:, mi] - B1[:, bi]; e2 = B2[:, mi] - B2[:, bi]
            d1 = fmt_ci(P1[mi] - P1[bi], *np.percentile(e1, [2.5, 97.5]), 100, 2)
            d2 = fmt_ci(P2[mi] - P2[bi], *np.percentile(e2, [2.5, 97.5]), 1, 4)
        out.append(f"| {m} | {fmt_ci(P1[mi], *c1, 100, 2)} | {fmt_ci(P2[mi], *c2, 1, 4)} | {d1} | {d2} |")
    return "\n".join(out) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=Path("bench_results"))
    p.add_argument("--testset", type=Path, default=Path("bench_data/testset.jsonl"))
    p.add_argument("--models", nargs="*")
    p.add_argument("--baseline", default="maia2")
    p.add_argument("--min-ply", type=int, default=10)
    p.add_argument("--per-game", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--reps", type=int, default=1000)
    p.add_argument("--out", type=Path, help="default: <results>/report.md")
    a = p.parse_args(argv)

    models = a.models or sorted(f.stem for f in a.results.glob("*.jsonl")
                                if f.stem not in ("sf_labels", "speed"))
    if a.baseline not in models:
        a.baseline = models[0]
    data = load(a.results, models)
    keys = set.intersection(*(set(d) for d in data.values()))
    keys = sorted(keys)
    games = {g["id"]: g for g in common.load_testset(a.testset)}
    facts = {}
    for gid in {k[0] for k in keys}:
        g = games[gid]
        facts.update({(gid, ply): f for ply, f in common.position_facts(
            g, common.chosen_plies(g, a.min_ply, a.per_game, a.seed)).items()})
    sf = {(r["id"], r["ply"]): r for r in common.read_jsonl(a.results / "sf_labels.jsonl")}

    lines = ["# Opponent-model benchmark on elite OTB games\n"]
    meta_path = a.testset.with_suffix(".meta.json")
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        lines.append(f"Test set: {meta['written']} games, dates {meta['date_range']}, played on/after {meta['after']}, "
                     f"both players >= {meta['min_rating']}. Checked against {meta['excluded_training_games_checked']:,} "
                     f"games of our training data; removed {meta['counts'].get('in_our_training_data', 0)}.\n")
    for m in models:
        mp = a.results / f"{m}.meta.json"
        if mp.exists():
            mm = json.loads(mp.read_text())
            lines.append(f"- {m}: {len(data[m]):,} positions scored on {mm['device']} ({mm['machine']}), "
                         f"{mm['ms_per_position_in_game']} ms/position in game order, peak RSS {mm.get('peak_rss_mb')} MB")
    lines.append(f"\nCompared on the {len(keys):,} positions every model scored.")

    lines.append(table("All positions (ply >= %d)" % a.min_ply, keys, data, models, a.baseline, a.reps))
    if sf:
        nt = [k for k in keys if k in sf and not sf[k]["trivial"]]
        lines.append(table("Non-trivial positions (Stockfish: no single forced move)", nt, data, models, a.baseline, a.reps))
        imp = [k for k in keys if k in sf and sf[k]["imperfect"]]
        lines.append(table("Imperfect moves (played move lost >= 50 cp)", imp, data, models, a.baseline, a.reps))
    else:
        nt = [k for k in keys if facts[k]["n_legal"] > 1 and not facts[k]["recapture"]]
        lines.append(table("Non-trivial positions (no Stockfish labels: excludes only-moves and recaptures)",
                           nt, data, models, a.baseline, a.reps))
    for lo, hi in common.BANDS:
        bk = [k for k in keys if lo <= facts[k]["mover_elo"] <= hi]
        lines.append(table(f"Mover rated {common.band(lo)}", bk, data, models, a.baseline, a.reps))

    sp = common.read_jsonl(a.results / "speed.jsonl")
    if sp:
        lines.append("\n### Speed and memory (speed.py)\n")
        lines.append("| model | device | next move ms (median/p90) | search siblings ms (median/p90) | batched ms/pos | peak RSS MB | GPU MB |")
        lines.append("|---|---|---|---|---|---|---|")
        for r in sp:
            gpu = r.get("mps_driver_mb", r.get("cuda_peak_mb", "-"))
            lines.append(f"| {r['model']} | {r['device']} | {r['next_move_ms']['median']} / {r['next_move_ms']['p90']} | "
                         f"{r['siblings_ms']['median']} / {r['siblings_ms']['p90']} | {r['batched_ms_per_pos']} | "
                         f"{r['peak_rss_mb']} | {gpu} |")
    text = "\n".join(lines)
    (a.out or a.results / "report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
