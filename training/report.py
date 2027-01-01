"""The numbers reported for the test photos."""

import numpy as np

from damage.labels import LABELS, review_score
from damage.metrics import (
    average_precision,
    bootstrap_range,
    first_tenth,
    found_in_first_tenth,
    mean_average_precision,
    random_average_precision,
    random_found_in_first_tenth,
)
from training.data import is_serious

ANY_DAMAGE = (
    "buildings_affected_or_greater",
    "flooding_any",
    "debris_any",
    "roads_damage",
    "trees_damage",
)


def review_scores(probabilities):
    return np.array([review_score(row)[0] for row in probabilities])


def score_report(targets, probabilities, groups):
    """Compare one model's probabilities with the true labels, both (photos, 12)."""
    serious, scores = is_serious(targets), review_scores(probabilities)
    any_damage = targets[:, [LABELS.index(label) for label in ANY_DAMAGE]].any(axis=1)
    label_mean, skipped = mean_average_precision(targets, probabilities)
    return {
        "found_in_first_tenth": found_in_first_tenth(serious, scores),
        "found_in_first_tenth_range": bootstrap_range(found_in_first_tenth, serious, scores),
        "average_precision": average_precision(serious, scores),
        "average_precision_range": bootstrap_range(average_precision, serious, scores),
        # The same list, ordered by serious damage, checked against the broad definition
        "any_damage_found_in_first_tenth": found_in_first_tenth(any_damage, scores),
        "mean_average_precision": label_mean,
        "labels_without_positives": skipped,
        "per_disaster": _per_disaster(serious, scores, groups),
    }


def random_order(targets):
    """Return the exact expected scores of a list in random order."""
    serious = is_serious(targets)
    found = random_found_in_first_tenth(len(serious))
    return {
        "found_in_first_tenth": found,
        "average_precision": random_average_precision(len(serious), int(serious.sum())),
        "any_damage_found_in_first_tenth": found,
    }


def _per_disaster(serious, scores, groups):
    reviewed = np.zeros(len(serious), dtype=bool)
    reviewed[first_tenth(serious, scores)] = True
    return {
        str(group): {
            "photos": int((groups == group).sum()),
            "serious": int(serious[groups == group].sum()),
            "reviewed": int(reviewed[groups == group].sum()),
            "serious_found": int((serious & reviewed)[groups == group].sum()),
        }
        for group in np.unique(groups)
    }
