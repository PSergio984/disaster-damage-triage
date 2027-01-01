"""Check the winning settings on all three folds, then train the final models.

    uv run python -m scripts.final --data data

Run this after scripts.tune. It can be stopped and started again in the same way.
The test photos are not used here.
"""

import argparse
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import pandas as pd

import train
from scripts.tune import STOP_HELP, lower_priority, run_or_skip, tune_all

FOLDS = (1, 2, 3)


def average_epochs(runs):
    return max(1, round(sum(int(run["best_epoch"]) for run in runs) / len(runs)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, default=Path("results/runs.csv"))
    parser.add_argument("--stop-at", type=datetime.fromisoformat, help=STOP_HELP)
    args = parser.parse_args()
    lower_priority()

    def run(settings):
        return run_or_skip(settings, args.data, args.runs, args.stop_at)

    best = tune_all(run)
    hosted = [replace(best["efficientnet_b0"], fold=fold) for fold in FOLDS]
    checks = [run(settings) for settings in hosted]
    for check in checks:
        print(f"Fold {check['fold']}: average precision {check['average_precision']}", flush=True)
    # Every dev photo, scored by a model that never saw its disaster. The notebook uses this.
    tables = [pd.read_csv(train.validation_file(args.data, settings)) for settings in hosted]
    pd.concat(tables).to_csv(args.runs.parent / "validation_scores.csv", index=False)

    finals = (
        (hosted[0], average_epochs(checks), "efficientnet_b0-1", Path("models/model.onnx")),
        (best["bit_50"], average_epochs([run(best["bit_50"])]), "bit_50-1", args.data / "bit_50.onnx"),
    )
    for settings, epochs, version, path in finals:
        if path.exists():
            print(f"{path} already exists, so it was not trained again")
        else:
            train.train_final(settings, epochs, args.data, path, version)


if __name__ == "__main__":
    main()
