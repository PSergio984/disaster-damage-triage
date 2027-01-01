from damage.labels import LABELS, SERIOUS, review_score


def test_label_order_matches_the_training_files():
    assert LABELS == (
        "bridges_any", "buildings_any", "buildings_affected_or_greater",
        "buildings_minor_or_greater", "debris_any", "flooding_any",
        "flooding_structures", "roads_any", "roads_damage", "trees_any",
        "trees_damage", "water_any",
    )
    assert SERIOUS == ("buildings_minor_or_greater", "flooding_structures", "roads_damage")


def test_score_ignores_labels_that_are_not_serious():
    probabilities = [0.9, 0.95, 0.8, 0.10, 0.7, 0.85, 0.30, 0.99, 0.20, 0.99, 0.9, 0.9]
    assert review_score(probabilities) == (0.30, "flooding_structures")


def test_score_names_the_highest_serious_label():
    probabilities = [0, 0, 0, 0.10, 0, 0, 0.30, 0, 0.75, 0, 0, 0]
    assert review_score(probabilities) == (0.75, "roads_damage")
