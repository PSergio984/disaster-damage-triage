"""The labels the model predicts and how they become one review score."""

LABELS = (
    "bridges_any",
    "buildings_any",
    "buildings_affected_or_greater",
    "buildings_minor_or_greater",
    "debris_any",
    "flooding_any",
    "flooding_structures",
    "roads_any",
    "roads_damage",
    "trees_any",
    "trees_damage",
    "water_any",
)
SERIOUS = ("buildings_minor_or_greater", "flooding_structures", "roads_damage")


def review_score(probabilities):
    """Return the highest serious-damage probability and the label it came from."""
    return max((float(probabilities[LABELS.index(label)]), label) for label in SERIOUS)
