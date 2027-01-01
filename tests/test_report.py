import numpy as np
import pytest

pytest.importorskip("pandas")

from damage.labels import LABELS
from training.report import random_order, score_report

# 20 photos already in order of score, so the first two are reviewed.
SCORES = np.tile(np.linspace(0.9, 0.1, 20)[:, None], 12)
GROUPS = np.array(["storm"] * 5 + ["flood"] * 15)


def truth():
    table = np.zeros((20, 12))
    for photo, label in [
        (0, "flooding_structures"),
        (0, "flooding_any"),
        (1, "trees_damage"),  # damage, but not serious
        (5, "roads_damage"),
    ]:
        table[photo, LABELS.index(label)] = 1
    return table


def test_headline_counts_serious_photos_only():
    report = score_report(truth(), SCORES, GROUPS)
    assert report["found_in_first_tenth"] == 1 / 2  # photo 0, not photo 5
    assert report["average_precision"] == pytest.approx((1 / 1 + 2 / 6) / 2)
    low, high = report["found_in_first_tenth_range"]
    assert 0 <= low <= 1 / 2 <= high <= 1


def test_broad_damage_uses_the_same_list():
    report = score_report(truth(), SCORES, GROUPS)
    assert report["any_damage_found_in_first_tenth"] == pytest.approx(2 / 3)  # 0 and 1, not 5


def test_mean_over_labels():
    report = score_report(truth(), SCORES, GROUPS)
    # flooding_structures 1, flooding_any 1, trees_damage 1/2, roads_damage 1/6
    assert report["mean_average_precision"] == pytest.approx((1 + 1 + 1 / 2 + 1 / 6) / 4)
    assert len(report["labels_without_positives"]) == 8


def test_table_per_disaster():
    assert score_report(truth(), SCORES, GROUPS)["per_disaster"] == {
        "flood": {"photos": 15, "serious": 1, "reviewed": 0, "serious_found": 0},
        "storm": {"photos": 5, "serious": 1, "reviewed": 2, "serious_found": 1},
    }


def test_random_order():
    report = random_order(truth())
    assert report["found_in_first_tenth"] == pytest.approx(2 / 20)
    assert report["any_damage_found_in_first_tenth"] == pytest.approx(2 / 20)
    # Two serious photos among 20: mean over places k of (1 + (k - 1) / 19) / k
    assert report["average_precision"] == pytest.approx(
        sum((1 + (k - 1) / 19) / k for k in range(1, 21)) / 20
    )
