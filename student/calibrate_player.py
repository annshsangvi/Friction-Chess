"""Fit, per player, the rating offset and the temperature that make each model (Allie, student) predict that player best.

Why: the models learned Lichess ratings, but our players' games are mostly Chess.com (a different scale), and the
student is overconfident far from its training range. Both are fixed without any training:
  rating offset  added to BOTH players' ratings before they go into the model (e.g. Chess.com 400 -> +500)
  temperature    p ** (1/T), renormalised: T > 1 softens an overconfident model
Fitted on the player's OLDER games, scored on NEWER ones (by date), so the score is honest.

  python -m student.calibrate_player --student models/student_scale.pt \
      --pgn results/strong/GothamChess_chesscom.pgn --player GothamChess --split-date 2026-12-01 \
      --out results/calibration.json

The output JSON (offset and temperature per player and model) is read by engine_compare --calib.
It holds no moves or positions, but it is still per-player: results/ stays out of git.
"""
from __future__ import annotations

import argparse, json, math, random, statistics, time
from pathlib import Path

import chess
import chess.pgn
import numpy as np
import torch

from .encode import parse_tc
from .engine_compare import AlliePolicy, Ctx, StudentPolicy, _clock_of, board_at

T_GRID = [round(0.5 + 0.05 * i, 2) for i in range(41)]       # 0.50 .. 2.50


def game_date(h):
    d = h.get("UTCDate") or h.get("Date") or ""
    return d.replace(".", "-") if d and "?" not in d else ""


def load_games(pgn_path, player):
    games = []
    with open(Path(pgn_path).expanduser(), errors="replace") as f:
        while (g := chess.pgn.read_game(f)) is not None:
            h = g.headers
            if h.get("Variant", "Standard") != "Standard" or "FEN" in h:
                continue
            if player.lower() not in (h.get("White", "").lower(), h.get("Black", "").lower()):
                continue
            try:
                w, b = int(h["WhiteElo"]), int(h["BlackElo"])
            except (KeyError, ValueError):
                continue
            if parse_tc(h.get("TimeControl"))[0] is None:
                continue
            nodes = list(g.mainline())
            if len(nodes) < 14:
                continue
            color = chess.WHITE if h["White"].lower() == player.lower() else chess.BLACK
            games.append(dict(moves=[nd.move for nd in nodes], clocks=[_clock_of(nd) for nd in nodes], w=w, b=b,
                              tc=h.get("TimeControl"), color=color, id=h.get("Site", ""), date=game_date(h)))
    games.sort(key=lambda g: g["date"])
    return games


def split_games(games, split_date=None, test_frac=0.2):
    if split_date:
        fit = [g for g in games if g["date"] < split_date]
        test = [g for g in games if g["date"] >= split_date]
    else:
        k = int(len(games) * (1 - test_frac))
        fit, test = games[:k], games[k:]
    return fit, test


def own_positions(games, n, seed):
    """Up to n (game, ply) where the player is to move, plies 10-79, spread over games."""
    pos = [(g, k) for g in games for k in range(10, min(80, len(g["moves"]))) if (k % 2 == 0) == (g["color"] == chess.WHITE)]
    random.Random(seed).shuffle(pos)
    return pos[:n]


def probs(model, positions, delta):
    """For each position: (probabilities of the legal moves in a fixed order, index of the move actually played)."""
    out = []
    model.cache = {}
    for g, k in positions:
        model.ctx = Ctx(g["w"] + delta, g["b"] + delta, g["tc"], g["clocks"])
        d = model.predict(board_at(g, k))
        moves = list(d)
        p = np.array([d[m] for m in moves], dtype=np.float64)
        real = g["moves"][k]
        out.append((p, moves.index(real) if real in d else -1))
    model.cache = {}
    return out


def score(rows, T=1.0):
    """top-1 (%) and log-loss of the real move under p ** (1/T)."""
    nll, hit = 0.0, 0
    for p, j in rows:
        q = np.clip(p, 1e-12, None) ** (1.0 / T)
        q /= q.sum()
        nll += -math.log(max(q[j], 1e-9)) if j >= 0 else -math.log(1e-9)
        hit += int(j >= 0 and int(np.argmax(p)) == j)
    n = max(len(rows), 1)
    return {"top1": round(100 * hit / n, 2), "logloss": round(nll / n, 4), "n": len(rows)}


def fit_temperature(rows):
    return min(T_GRID, key=lambda T: score(rows, T)["logloss"])


def fit_offset(model, fit_pos, lo, hi, coarse, log):
    """Best rating offset (multiple of 100) by log-loss: a coarse grid, then refine around the best point."""
    seen = {}

    def ll(d):
        if d not in seen:
            t = time.time()
            seen[d] = score(probs(model, fit_pos, d))["logloss"]
            log(f"    offset {d:+5d}: log-loss {seen[d]:.4f}  ({time.time() - t:.0f}s)")
        return seen[d]
    best = min(range(lo, hi + 1, coarse), key=ll)
    step = coarse // 2
    while step >= 100:
        for d in (best - step, best + step):
            if lo <= d <= hi:
                ll(d)
        best = min(seen, key=seen.get)
        step //= 2
    return best, seen


def calibrate(models, games, player, split_date, n_fit, n_test, lo, hi, coarse, seed, log=print):
    fit, test = split_games(games, split_date)
    fit_pos, test_pos = own_positions(fit, n_fit, seed), own_positions(test, n_test, seed + 1)
    elos = [g["w"] if g["color"] == chess.WHITE else g["b"] for g in games]
    res = {"games_fit": len(fit), "games_test": len(test), "positions_fit": len(fit_pos), "positions_test": len(test_pos),
           "median_rating": int(statistics.median(elos)) if elos else None, "split_date": split_date or "last 20% by date",
           "models": {}}
    log(f"\n== {player}: {len(fit)} fit games, {len(test)} test games, median rating {res['median_rating']}; "
        f"{len(fit_pos)} fit / {len(test_pos)} test positions")
    if not fit_pos or not test_pos:
        log("  not enough games on one side of the split, skipped")
        return res
    for name, m in models.items():
        t0 = time.time()
        log(f"  {name}: fitting the rating offset")
        best, seen = fit_offset(m, fit_pos, lo, hi, coarse, log)
        T = fit_temperature(probs(m, fit_pos, best))
        raw, tuned = probs(m, test_pos, 0), probs(m, test_pos, best)
        r = {"offset": best, "temperature": T, "fit_logloss_by_offset": {str(k): v for k, v in sorted(seen.items())},
             "test_raw": score(raw), "test_offset_only": score(tuned), "test_calibrated": score(tuned, T),
             "seconds": round(time.time() - t0)}
        res["models"][name] = r
        log(f"  {name}: offset {best:+d}, temperature {T}; test top-1 {r['test_raw']['top1']} -> {r['test_calibrated']['top1']}, "
            f"log-loss {r['test_raw']['logloss']} -> {r['test_calibrated']['logloss']}  ({r['seconds']}s)")
    if {"allie", "student"} <= set(res["models"]):
        a, s = res["models"]["allie"], res["models"]["student"]
        res["gap_logloss_raw"] = round(s["test_raw"]["logloss"] - a["test_raw"]["logloss"], 4)
        res["gap_logloss_calibrated"] = round(s["test_calibrated"]["logloss"] - a["test_calibrated"]["logloss"], 4)
        res["gap_top1_raw"] = round(a["test_raw"]["top1"] - s["test_raw"]["top1"], 2)
        res["gap_top1_calibrated"] = round(a["test_calibrated"]["top1"] - s["test_calibrated"]["top1"], 2)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--student", required=True)
    ap.add_argument("--pgn", action="append", required=True)
    ap.add_argument("--player", action="append", required=True)
    ap.add_argument("--split-date", action="append", help="YYYY-MM-DD per player (fit before, test on/after); "
                    "default: the last 20%% of games by date are the test")
    ap.add_argument("--fit-positions", type=int, default=100)
    ap.add_argument("--test-positions", type=int, default=150)
    ap.add_argument("--offset-min", type=int, default=-400)
    ap.add_argument("--offset-max", type=int, default=1200)
    ap.add_argument("--coarse", type=int, default=400)
    ap.add_argument("--models", default="allie,student")
    ap.add_argument("--allie-repo", default="yimingzhang/allie-2.0")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("results/calibration.json"))
    a = ap.parse_args(argv)
    if len(a.pgn) != len(a.player):
        ap.error("give one --player per --pgn")
    splits = a.split_date or []
    splits = splits + [None] * (len(a.pgn) - len(splits))
    want = a.models.split(",")
    t0 = time.time()
    models = {}
    if "allie" in want:
        models["allie"] = AlliePolicy(a.allie_repo, a.threads)
    if "student" in want:
        models["student"] = StudentPolicy(a.student, a.device)
    print(f"models loaded in {time.time() - t0:.0f}s", flush=True)
    report = json.loads(a.out.read_text()) if a.out.exists() else {}
    for pgn, player, sd in zip(a.pgn, a.player, splits):
        games = load_games(pgn, player)
        report[player] = calibrate(models, games, player, sd, a.fit_positions, a.test_positions, a.offset_min,
                                   a.offset_max, a.coarse, a.seed, log=lambda s: print(s, flush=True))
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=1))        # saved after every player: nothing lost if stopped
    print("\n== SUMMARY ==")
    for p, r in report.items():
        for n, m in r.get("models", {}).items():
            print(f"  {p} {n}: offset {m['offset']:+d}, T {m['temperature']}, test top-1 {m['test_raw']['top1']} -> "
                  f"{m['test_calibrated']['top1']}, log-loss {m['test_raw']['logloss']} -> {m['test_calibrated']['logloss']}")
        if "gap_logloss_raw" in r:
            print(f"  {p} student-vs-Allie log-loss gap {r['gap_logloss_raw']} -> {r['gap_logloss_calibrated']}, "
                  f"top-1 gap {r['gap_top1_raw']} -> {r['gap_top1_calibrated']} points")
    print(f"saved {a.out} (per-player: do not commit)  total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
