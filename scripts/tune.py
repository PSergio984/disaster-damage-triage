"""Run tuning steps 1 to 6 in order.

    uv run python -m scripts.tune --data data

It can be stopped at any time. The next start repeats only the run that was unfinished.

Steps and reasons: the ticket "Which models and tuning runs do we commit to?".
"""

import argparse
import ctypes
import sys
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import train
from training.data import table_id
from training.runs import Settings, find_run

STOP_HELP = "start no new run after this time, such as 2027-01-03T16:00+00:00"
TIE = 0.01
STRENGTHS = (0.0001, 0.001, 0.01, 0.1, 1.0)  # strongest regularisation first
SMALL, LARGE = "384x256", "672x448"
BELOW_NORMAL_PRIORITY = 0x4000  # Windows' name: BELOW_NORMAL_PRIORITY_CLASS


class OutOfTime(Exception):
    pass


def pick(runs):
    """Return the first setting within 0.01 of the best score.

    runs are (setting, scores) pairs, simplest or cheapest setting first.
    """
    scores = [float(scores["average_precision"]) for _, scores in runs]
    return next(setting for (setting, _), score in zip(runs, scores) if max(scores) - score < TIE)


def shortest_first(runs):
    """No learning rate is simpler than another, so the one that needs fewer epochs is cheaper."""
    return sorted(runs, key=lambda run: int(run[1]["best_epoch"]))


def tune_all(run):
    """Return the best settings per model. run(settings) trains once and returns the scores."""

    def compare(settings, **options):
        [(name, values)] = options.items()
        tried = [replace(settings, **{name: value}) for value in values]
        runs = [(settings, run(settings)) for settings in tried]
        best = pick(shortest_first(runs) if name == "lr" else runs)
        print(f"Best {name}: {getattr(best, name)}", flush=True)
        return best

    best = Settings("efficientnet_b0", SMALL, dropout=0.0, hidden=0)
    best = compare(best, lr=(1e-4, 3e-4, 1e-3))
    best = compare(best, dropout=(0.0, 0.2, 0.5))
    best = compare(best, hidden=(0, 256))
    best = compare(best, size=(SMALL, LARGE))
    bit_50 = compare(replace(best, model="bit_50", size=LARGE), lr=(1e-4, 3e-5))
    return {"efficientnet_b0": best, "bit_50": bit_50}


def run_or_skip(settings, data, runs, stop_at):
    finished = find_run(runs, settings, table_id(data))
    if finished:
        return finished
    if stop_at and datetime.now(UTC) >= stop_at:
        raise OutOfTime(f"{stop_at:%d %B %Y, %H:%M} UTC has passed, so {settings} was not started")
    return train.tune(settings, data, runs)


def tune_simple_model(data, runs, stop_at):
    def finished(c):
        settings = Settings("logistic_regression", train.SIMPLE_SIZE, c=c, max_epochs=None)
        return find_run(runs, settings, table_id(data))

    missing = [c for c in STRENGTHS if not finished(c)]
    if missing and stop_at and datetime.now(UTC) >= stop_at:
        raise OutOfTime("the stop time has passed, so the simple model was not started")
    if missing:
        train.tune_simple_model(missing, 3, data, runs)
    return pick([(c, finished(c)) for c in STRENGTHS])


def lower_priority():
    """Let other programs go first, so the computer stays usable during tuning."""
    if sys.platform == "win32":
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        process = ctypes.c_void_p(kernel32.GetCurrentProcess())
        if not kernel32.SetPriorityClass(process, BELOW_NORMAL_PRIORITY):
            raise ctypes.WinError(ctypes.get_last_error())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, default=Path("results/runs.csv"))
    parser.add_argument("--stop-at", type=datetime.fromisoformat, help=STOP_HELP)
    args = parser.parse_args()
    lower_priority()
    try:
        print("Best C:", tune_simple_model(args.data, args.runs, args.stop_at), flush=True)
        for best in tune_all(lambda s: run_or_skip(s, args.data, args.runs, args.stop_at)).values():
            print(best)
    except OutOfTime as reason:
        print(f"Stopped: {reason}")


if __name__ == "__main__":
    main()
