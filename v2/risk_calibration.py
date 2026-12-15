"""Calibrate the engine's risk forecast ("chance the opponent's reply gives away 15%+ win chance").

The raw forecast (Candidate.blunder_prob) is the opponent model's probability mass on replies
that lose >= 15% win chance. On real top-player games it was badly off: it said ~0% where
players erred ~0.3% of the time and ~50% where they erred ~15% (the model is overconfident
about humans finding the bad move). This module fits a small correction on saved replay rows:

    risk = sigmoid(a + b * logit(max(raw, 0.003)) + c * bullet)

(Platt scaling with a game-speed term). It was chosen over isotonic regression and bigger
logistic models by 5-fold, game-grouped cross-validation on the 8,050-position replay run.

Fit (writes models/risk_calibration.json, which is gitignored: it is fitted on player games):

    python v2/risk_calibration.py results/friction_big/replay_v2/positions.jsonl

The command prints held-out (cross-fitted) before/after tables and writes a short report
next to the json. The engine loads the json automatically when it exists.
"""

from __future__ import annotations

import argparse
import json
import math
import zlib
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATH = ROOT / "models" / "risk_calibration.json"
FLOOR = 0.003            # raw forecasts below this are treated as this (logit of 0 is -inf)
THRESHOLD = 15.0         # win-chance points: the same threshold as Settings.blunder_wp
BANDS = ((0, 5, "low (under 5%)"), (5, 15, "medium (5-15%)"), (15, 101, "high (15% or more)"))


# ---------------------------------------------------------------- applying
def is_bullet(tc: str | None) -> bool:
    """Same rule as the friction tests: base + 40 * increment under 180 seconds."""
    if not tc or tc == "-":
        return False
    try:
        base, _, inc = str(tc).partition("+")
        base = float(base.split("/")[-1])
        return base + 40 * float(inc or 0) < 180
    except ValueError:
        return False


def _logit(p: float) -> float:
    p = min(max(p, FLOOR), 1 - 1e-4)
    return math.log(p / (1 - p))


def apply(cal: dict | None, raw: float, bullet: bool = False) -> float:
    """Calibrated chance of a 15%+ error. Without a calibration the raw forecast is returned."""
    if not cal:
        return raw
    a, b, c = cal["weights"]
    z = a + b * _logit(raw) + c * (1.0 if bullet else 0.0)
    return 1.0 / (1.0 + math.exp(-z))


def load(path: str | Path | None = None) -> dict | None:
    """The saved calibration, or None if there is none (the engine then shows raw forecasts)."""
    p = Path(path) if path else DEFAULT_PATH
    if not p.exists():
        return None
    cal = json.loads(p.read_text())
    return cal if cal.get("method") == "platt" and len(cal.get("weights", [])) == 3 else None


# ---------------------------------------------------------------- fitting
def usable(rows: list[dict]) -> list[dict]:
    """Rows where the real move was a SOUND engine candidate (the engine only ever plays those;
    unsound candidates get no forecast)."""
    out = []
    for r in rows:
        raw = r.get("forecast_raw", r.get("forecast"))
        if raw is None or r.get("real_sound") is False:
            continue
        out.append(dict(raw=raw / 100.0, y=1.0 if r["reply"]["lost"] >= THRESHOLD else 0.0,
                        bullet=is_bullet(r.get("tc")), game=r["game"]))
    return out


def fit(data: list[dict], l2: float = 1.0, iters: int = 50) -> list[float]:
    """Logistic regression (Newton steps, light L2 on the slopes) on [1, logit(raw), bullet]."""
    import numpy as np
    X = np.array([[1.0, _logit(d["raw"]), 1.0 if d["bullet"] else 0.0] for d in data])
    y = np.array([d["y"] for d in data])
    w = np.zeros(3)
    reg = np.diag([0.0, l2, l2])
    for _ in range(iters):
        q = 1 / (1 + np.exp(-X @ w))
        grad = X.T @ (q - y) + reg @ w
        hess = (X.T * (q * (1 - q))) @ X + reg
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.abs(step).max() < 1e-9:
            break
    return [round(float(v), 5) for v in w]


def fold_of(game: str, k: int) -> int:
    return zlib.crc32(game.encode()) % k


def cross_fit(data: list[dict], k: int = 5) -> list[float]:
    """Held-out calibrated forecast for every row: each fold is predicted by a fit on the other folds.
    Folds are by game, so positions of one game never sit on both sides."""
    out = [0.0] * len(data)
    for f in range(k):
        train = [d for d in data if fold_of(d["game"], k) != f]
        cal = {"method": "platt", "weights": fit(train)}
        for i, d in enumerate(data):
            if fold_of(d["game"], k) == f:
                out[i] = apply(cal, d["raw"], d["bullet"])
    return out


def log_loss(qs, ys) -> float:
    qs = [min(max(q, 1e-4), 1 - 1e-4) for q in qs]
    return -sum(y * math.log(q) + (1 - y) * math.log(1 - q) for q, y in zip(qs, ys)) / len(ys)


def band_table(data, qs, by="raw"):
    """Rows grouped into low/medium/high bands by the raw or the calibrated forecast."""
    rows = []
    for lo, hi, name in BANDS:
        idx = [i for i, d in enumerate(data) if lo <= 100 * (d["raw"] if by == "raw" else qs[i]) < hi]
        n = len(idx)
        rows.append(dict(band=name, n=n,
                         raw=round(100 * sum(data[i]["raw"] for i in idx) / n, 1) if n else None,
                         calibrated=round(100 * sum(qs[i] for i in idx) / n, 1) if n else None,
                         real=round(100 * sum(data[i]["y"] for i in idx) / n, 1) if n else None))
    return rows


def report(data, qs, cal) -> str:
    ys = [d["y"] for d in data]
    raw = [d["raw"] for d in data]
    lines = [
        "# Risk forecast calibration (v2 engine)", "",
        f"Fitted on {len(data)} positions where the real move was a sound engine candidate "
        f"({int(sum(ys))} real 15%+ errors). All 'calibrated' numbers below are held out: each "
        "position's forecast comes from a fit on the other games (5 folds, split by game).", "",
        f"Formula: risk = sigmoid({cal['weights'][0]} + {cal['weights'][1]} * logit(max(raw, {FLOOR})) "
        f"+ {cal['weights'][2]} * bullet)", "",
        f"Log-loss (lower is better): raw {log_loss(raw, ys):.4f}, calibrated {log_loss(qs, ys):.4f}, "
        f"one flat rate for everything {log_loss([sum(ys) / len(ys)] * len(ys), ys):.4f}.", "",
        "## Same bands as the old report (grouped by the RAW forecast)", "",
        "| Band | Positions | Old forecast | New forecast | What really happened |", "|---|---|---|---|---|"]
    for b in band_table(data, qs, "raw"):
        lines.append(f"| {b['band']} | {b['n']} | {b['raw']}% | {b['calibrated']}% | {b['real']}% |")
    lines += ["", "## Grouped by the NEW forecast", "",
              "| Band | Positions | New forecast | What really happened |", "|---|---|---|---|"]
    for b in band_table(data, qs, "calibrated"):
        lines.append(f"| {b['band']} | {b['n']} | {b['calibrated']}% | {b['real']}% |")
    lines += ["", "## Finer check (10 groups by new forecast, equal size)", "",
              "| Group | Positions | New forecast | Real |", "|---|---|---|---|"]
    order = sorted(range(len(data)), key=lambda i: qs[i])
    for j in range(10):
        idx = order[j * len(order) // 10:(j + 1) * len(order) // 10]
        lines.append(f"| {j + 1} | {len(idx)} | {100 * sum(qs[i] for i in idx) / len(idx):.2f}% | "
                     f"{100 * sum(ys[i] for i in idx) / len(idx):.2f}% |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("positions", nargs="+", help="replay positions.jsonl file(s) from student/friction_tests.py (v2)")
    ap.add_argument("--out", default=str(DEFAULT_PATH))
    a = ap.parse_args()
    rows = []
    for p in a.positions:
        rows += [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r.get("engine", "v2") == "v2"]
    data = usable(rows)
    if sum(d["y"] for d in data) < 20:
        raise SystemExit(f"Only {int(sum(d['y'] for d in data))} real errors in {len(data)} positions: too few to fit.")
    qs = cross_fit(data)
    cal = dict(method="platt", weights=fit(data), floor=FLOOR, threshold=THRESHOLD, n=len(data),
               errors=int(sum(d["y"] for d in data)), players=sorted({r["player"] for r in rows}),
               fitted=str(date.today()), source=[str(p) for p in a.positions])
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cal, indent=2))
    text = report(data, qs, cal)
    out.with_suffix(".md").write_text(text)
    print(text)
    print(f"Saved {out} (and {out.with_suffix('.md').name}). The engine uses it automatically.")


if __name__ == "__main__":
    main()
