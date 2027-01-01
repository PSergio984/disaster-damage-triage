"""Expected values are worked out by hand, as shown next to each one."""

import numpy as np
import pytest

from damage.labels import LABELS
from damage.metrics import (
    average_precision,
    bootstrap_range,
    first_tenth,
    found_in_first_tenth,
    mean_average_precision,
    random_average_precision,
    random_found_in_first_tenth,
)


def test_average_precision():
    # Serious photos at places 1 and 3: (1/1 + 2/3) / 2
    assert average_precision([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1]) == pytest.approx(5 / 6)
    # The only serious photo is last of three
    assert average_precision([0, 0, 1], [0.9, 0.8, 0.7]) == pytest.approx(1 / 3)


def test_average_precision_counts_equal_scores_as_one_step():
    # No order at all: the precision is the share of serious photos, wherever they sit
    assert average_precision([1, 0, 0, 0], [0.5] * 4) == pytest.approx(1 / 4)
    assert average_precision([0, 0, 0, 1], [0.5] * 4) == pytest.approx(1 / 4)
    # Half found at precision 1/1, the other half at precision 2/3
    assert average_precision([1, 0, 1, 0], [0.9, 0.5, 0.5, 0.1]) == pytest.approx(5 / 6)


@pytest.mark.parametrize("photos, listed", [(10, 1), (11, 2), (20, 2), (30, 3), (1049, 105)])
def test_first_tenth_rounds_up(photos, listed):
    assert len(first_tenth(np.zeros(photos), np.arange(photos))) == listed


def test_first_tenth_holds_the_highest_scores():
    assert list(first_tenth(np.zeros(20), np.arange(20))) == [19, 18]


def test_found_in_first_tenth():
    # 20 photos, so 2 are reviewed. Photo 19 is serious and reviewed; 0, 1 and 2 are missed.
    truth = np.zeros(20)
    truth[[0, 1, 2, 19]] = 1
    assert found_in_first_tenth(truth, np.arange(20)) == 1 / 4


def test_equal_scores_count_against_the_model():
    # One of ten photos is reviewed and all scores are equal, so assume it is not the serious one
    for serious in range(10):
        assert found_in_first_tenth(np.eye(10)[serious], np.full(10, 0.5)) == 0


def test_mean_average_precision_skips_labels_without_positives():
    truth = np.zeros((2, 12))
    scores = np.tile([[0.9], [0.1]], 12)
    truth[0, 0] = 1  # found first: 1
    truth[1, 1] = 1  # found second: 1/2
    mean, skipped = mean_average_precision(truth, scores)
    assert mean == pytest.approx(3 / 4)
    assert skipped == list(LABELS[2:])


def test_random_order():
    assert random_found_in_first_tenth(11) == pytest.approx(2 / 11)
    assert random_found_in_first_tenth(1049) == pytest.approx(105 / 1049)
    # One serious photo of two: first (1) or second (1/2)
    assert random_average_precision(2, 1) == pytest.approx(3 / 4)
    # Two serious of three: orders 110, 101, 011 give 1, 5/6, 7/12
    assert random_average_precision(3, 2) == pytest.approx(29 / 36)


def test_bootstrap_range():
    # Two photos, one serious: a resample holds 1 or 2 serious photos, and those
    # with none are left out. So the share of serious photos is 1/2 or 1.
    share = lambda truth, scores: truth.mean()
    assert bootstrap_range(share, [0, 1], [0.1, 0.9]) == (0.5, 1.0)


def test_bootstrap_range_is_the_same_every_time():
    rng = np.random.default_rng(7)
    truth, scores = rng.random(200) < 0.2, rng.random(200)
    first = bootstrap_range(average_precision, truth, scores)
    assert first == bootstrap_range(average_precision, truth, scores)
    assert first[0] < average_precision(truth, scores) < first[1]


@pytest.mark.parametrize("metric", [average_precision, found_in_first_tenth])
def test_bad_input_is_refused(metric):
    with pytest.raises(ValueError, match="no positive"):
        metric([0, 0], [0.1, 0.2])
    with pytest.raises(ValueError, match="not a number"):
        metric([0, 1], [0.1, float("nan")])
