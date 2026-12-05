import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from validate_difficulty import build_check, pearson, spearman, quartiles  # noqa: E402


def test_correlation_basics():
    assert pearson([1, 2, 3, 4], [2, 4, 6, 8]) == 1.0 or abs(pearson([1, 2, 3, 4], [2, 4, 6, 8]) - 1) < 1e-9
    assert abs(spearman([1, 2, 3, 4], [1, 4, 9, 100]) - 1) < 1e-9
    assert pearson([1, 1, 1], [1, 2, 3]) == 0.0


def test_predictive_fake_data_is_kept():
    rng = random.Random(0)
    s = [rng.random() for _ in range(400)]
    l = [0.02 * x + rng.random() * 0.02 for x in s]
    r = build_check(s, l)
    assert r["spearman"] > 0.5 and r["verdict"].startswith("KEEP")
    assert r["quartiles"][3]["avg_loss_pct"] > r["quartiles"][0]["avg_loss_pct"]


def test_noise_is_dropped_and_small_is_inconclusive():
    rng = random.Random(1)
    s = [rng.random() for _ in range(400)]
    l = [rng.random() * 0.05 for _ in s]
    assert build_check(s, l)["verdict"].startswith(("DROP", "WEAK"))
    assert build_check(s[:30], l[:30])["verdict"].startswith("INCONCLUSIVE")
    assert len(quartiles(s, l)) == 4
