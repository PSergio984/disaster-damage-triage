"""How well a ranked list puts serious photos first."""

import numpy as np

from damage.labels import LABELS


def average_precision(truth, scores):
    """Return the mean precision at each serious photo. Equal scores count as one step."""
    truth, scores = _checked(truth, scores)
    order = np.argsort(-scores, kind="stable")
    found = np.cumsum(truth[order])
    last_of_score = np.append(np.diff(scores[order]) != 0, True)
    precision = (found / np.arange(1, len(truth) + 1))[last_of_score]
    newly_found = np.diff(found[last_of_score], prepend=0)
    return float((precision * newly_found).sum() / truth.sum())


def first_tenth(truth, scores):
    """Return the positions of the photos a reviewer sees in the first 10% of the list.

    Equal scores are put in the worst order for the model: serious photos last.
    """
    order = np.lexsort((np.asarray(truth), -np.asarray(scores)))
    return order[: _tenth(len(order))]


def found_in_first_tenth(truth, scores):
    """Return the share of serious photos that are in the first 10% of the list."""
    truth, scores = _checked(truth, scores)
    return float(truth[first_tenth(truth, scores)].sum() / truth.sum())


def mean_average_precision(truth, scores, labels=LABELS):
    """Return the mean over labels, and the labels skipped for having no positives."""
    truth, scores = np.asarray(truth), np.asarray(scores)
    has_positives = truth.any(axis=0)
    values = [average_precision(truth[:, i], scores[:, i]) for i in np.flatnonzero(has_positives)]
    return float(np.mean(values)), [label for label, kept in zip(labels, has_positives) if not kept]


def bootstrap_range(metric, truth, scores, samples=2000, seed=0):
    """Return the 95% range of a metric when photos are redrawn with replacement.

    Redraws without a serious photo are left out, because no metric exists for them.
    """
    truth, scores = _checked(truth, scores)
    rng = np.random.default_rng(seed)
    draws = (rng.integers(len(truth), size=len(truth)) for _ in range(samples))
    values = [metric(truth[draw], scores[draw]) for draw in draws if truth[draw].any()]
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def random_found_in_first_tenth(photos):
    """Return the exact expected share found when photos are in random order."""
    return _tenth(photos) / photos


def random_average_precision(photos, serious):
    """Return the exact expected average precision when photos are in random order.

    A serious photo at place k has precision (1 + serious photos before it) / k,
    and each of the k - 1 places before it is serious with the same chance.
    """
    place = np.arange(1, photos + 1)
    chance = (serious - 1) / (photos - 1)
    return float(np.mean((1 + (place - 1) * chance) / place))


def _tenth(photos):
    return -(-photos // 10)  # whole numbers only, so 10% of 1,050 is exactly 105


def _checked(truth, scores):
    truth, scores = np.asarray(truth, dtype=float), np.asarray(scores, dtype=float)
    if not truth.any():
        raise ValueError("no positive photos, so the metric does not exist")
    if np.isnan(scores).any():
        raise ValueError("a score is not a number")
    return truth, scores
