"""The table of finished runs, results/runs.csv."""

import csv
import os
import time
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Everything that decides the outcome of a run. Unused settings stay None."""

    model: str
    size: str  # width x height
    lr: float | None = None
    dropout: float | None = None
    hidden: int | None = None  # units in the extra layer, 0 for no extra layer
    c: float | None = None  # regularisation of the simple model, smaller is stronger
    fold: int = 3
    seed: int = 0
    max_epochs: int | None = 15


SETTINGS = [field.name for field in fields(Settings)]
SCORES = [
    "epochs",
    "best_epoch",
    "average_precision",
    "found_in_first_tenth",
    "mean_average_precision",
    "minutes",
]
COLUMNS = ["finished", *SETTINGS, "photos", *SCORES]


def find_run(path, settings, photos):
    """Return the finished run with these settings on this photo table, or None."""
    wanted = _as_text({**asdict(settings), "photos": photos})
    for row in _read(path):
        if wanted.items() <= row.items():
            return row
    return None


def log_run(path, settings, photos, scores):
    """Add one finished run. A crash halfway leaves the earlier runs as they were."""
    path = Path(path)
    finished = datetime.now(UTC).isoformat(timespec="seconds")
    row = dict.fromkeys(COLUMNS) | {"finished": finished, **asdict(settings), "photos": photos}
    row = _as_text(row | scores)
    rows = [*_read(path), row]
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_suffix(".part")
    with open(unfinished, "w", newline="") as file:
        writer = csv.DictWriter(file, COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    _replace(unfinished, path)
    return row


def _read(path):
    if not Path(path).exists():
        return []
    with open(path, newline="") as file:
        return list(csv.DictReader(file))


def _as_text(row):
    return {name: "" if value is None else str(value) for name, value in row.items()}


def _replace(unfinished, path):
    """Windows refuses to replace a file that is open, for example in Excel."""
    for _ in range(60):
        try:
            return os.replace(unfinished, path)
        except PermissionError:
            print(f"Close {path} so the run can be saved. Trying again in 10 seconds.")
            time.sleep(10)
    raise PermissionError(f"{path} stayed open. The new run is in {unfinished}")
