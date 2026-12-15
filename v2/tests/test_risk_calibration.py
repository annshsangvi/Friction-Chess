"""Risk calibration: fitting recovers a known correction, held-out folds stay held out, engine wiring."""

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import risk_calibration as rc   # noqa: E402


def synth(n=6000, seed=0):
    """Raw forecasts that are 3x overconfident; true rate = raw / 3 (+1% more in bullet)."""
    rnd = random.Random(seed)
    rows = []
    for i in range(n):
        raw = rnd.choice([0.0] * 8 + [rnd.random()])
        bullet = rnd.random() < 0.4
        true = raw / 3 + 0.003 + (0.01 if bullet else 0)
        rows.append(dict(game=f"g{i // 3}", tc="60" if bullet else "180+2", real_sound=True, engine="v2",
                         forecast=round(100 * raw, 1), reply={"lost": 20.0 if rnd.random() < true else 0.0}))
    return rows


def test_is_bullet():
    assert rc.is_bullet("60") and rc.is_bullet("120+1") and not rc.is_bullet("180") and not rc.is_bullet("180+2")
    assert not rc.is_bullet(None) and not rc.is_bullet("-") and not rc.is_bullet("junk")


def test_apply_without_calibration_is_raw():
    assert rc.apply(None, 0.37) == 0.37


def test_fit_shrinks_overconfident_forecasts():
    data = rc.usable(synth())
    cal = {"method": "platt", "weights": rc.fit(data)}
    assert cal["weights"][1] < 1.0                      # slope < 1: overconfidence shrunk
    assert cal["weights"][2] > 0                        # bullet adds risk
    hi = rc.apply(cal, 0.6, False)
    assert 0.1 < hi < 0.35                              # truth ~0.2, raw said 0.6
    assert rc.apply(cal, 0.0, False) > 0.0              # never exactly 0
    qs = rc.cross_fit(data)
    ys = [d["y"] for d in data]
    assert rc.log_loss(qs, ys) < rc.log_loss([d["raw"] for d in data], ys)


def test_unsound_and_missing_rows_skipped_and_raw_preferred():
    rows = synth(30)
    rows[0]["real_sound"] = False
    rows[1]["forecast"] = None
    rows[2]["forecast_raw"] = 50.0; rows[2]["forecast"] = 10.0
    data = rc.usable(rows)
    assert len(data) == 28 and data[0]["raw"] == 0.5


def test_folds_split_by_game():
    data = rc.usable(synth(300))
    for g in {d["game"] for d in data}:
        assert len({rc.fold_of(d["game"], 5) for d in data if d["game"] == g}) == 1


def test_load_roundtrip(tmp_path):
    p = tmp_path / "cal.json"
    assert rc.load(p) is None
    p.write_text(json.dumps({"method": "platt", "weights": [-2.0, 0.7, 0.5]}))
    assert rc.load(p)["weights"] == [-2.0, 0.7, 0.5]
