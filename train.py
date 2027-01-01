"""Train, log, export and score the damage models. See `python train.py --help`."""

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from damage.labels import LABELS
from damage.metrics import average_precision, found_in_first_tenth, mean_average_precision
from training.data import is_serious, load_pixels, read_photos, split_rows, table_id, targets_of
from training.export import export, open_model, run_model
from training.model import DEVICE, MODELS, PhotoModel, Trainer, predict
from training.report import random_order, review_scores, score_report
from training.runs import Settings, log_run

PATIENCE = 3
SIMPLE_BACKBONE, SIMPLE_SIZE = "efficientnet_b0", "384x256"


def tune(settings, data, runs):
    """Train on two folds, score the third after every epoch, and log the best epoch."""
    photos = read_photos(data, "dev")
    training, validation = split_rows(photos, settings.fold)
    pixels, targets = load_pixels(data, "dev", settings.size), targets_of(photos)
    started = time.perf_counter()
    trainer = _trainer(settings)
    history, best_probabilities = [], None
    for epoch in range(1, settings.max_epochs + 1):
        epoch_started = time.perf_counter()
        loss = trainer.epoch(pixels, targets, training)
        trained = time.perf_counter()
        with_sigmoid = torch.nn.Sequential(trainer.model, torch.nn.Sigmoid())
        probabilities = predict(with_sigmoid, pixels, validation)
        scores = _scores(targets[validation], probabilities)
        history.append(scores)
        if best_epoch([scores["average_precision"] for scores in history]) == epoch:
            best_probabilities = probabilities
        print(
            f"{_describe(settings)} | epoch {epoch}/{settings.max_epochs} loss {loss:.4f} "
            f"AP {scores['average_precision']:.4f} found {scores['found_in_first_tenth']:.3f} | "
            f"train {trained - epoch_started:.0f} s, check {time.perf_counter() - trained:.0f} s"
            f"{_gpu_memory()}",
            flush=True,
        )
        if should_stop([scores["average_precision"] for scores in history]):
            break
    best = best_epoch([scores["average_precision"] for scores in history])
    minutes = round((time.perf_counter() - started) / 60, 1)
    saved = validation_file(data, settings)
    saved.parent.mkdir(exist_ok=True)
    table = pd.DataFrame(best_probabilities, columns=LABELS)
    table.insert(0, "photo", photos.photo[validation].to_numpy())
    table.to_csv(saved, index=False, float_format="%.5f")
    result = {"epochs": len(history), "best_epoch": best, **history[best - 1], "minutes": minutes}
    return log_run(runs, settings, table_id(data), result)


def validation_file(data, settings):
    """Return where a run keeps its best epoch's probabilities for the validation photos."""
    s = settings
    name = f"{s.model}_{s.size}_lr{s.lr}_dropout{s.dropout}_hidden{s.hidden}_fold{s.fold}_seed{s.seed}"
    return Path(data) / "validation" / f"{name}.csv"


def best_epoch(history):
    return history.index(max(history)) + 1


def should_stop(history):
    return len(history) - best_epoch(history) >= PATIENCE


def tune_simple_model(strengths, fold, data, runs):
    """Score logistic regression on frozen features, once per regularisation strength."""
    photos = read_photos(data, "dev")
    training, validation = split_rows(photos, fold)
    started = time.perf_counter()
    features, targets = _frozen_features(data, "dev"), targets_of(photos)
    rows = []
    for c in strengths:
        model = _fit_simple_model(features[training], targets[training], c)
        scores = _scores(targets[validation], model.predict_proba(features[validation]))
        minutes = round((time.perf_counter() - started) / 60, 1)
        settings = Settings("logistic_regression", SIMPLE_SIZE, c=c, fold=fold, max_epochs=None)
        rows.append(log_run(runs, settings, table_id(data), {**scores, "minutes": minutes}))
        print(f"{_describe(settings)} | AP {scores['average_precision']:.4f}", flush=True)
        started = time.perf_counter()
    return rows


def train_final(settings, epochs, data, path, version):
    """Train on every dev photo for a fixed number of epochs, then export."""
    photos = read_photos(data, "dev")
    pixels, targets = load_pixels(data, "dev", settings.size), targets_of(photos)
    trainer = _trainer(settings)
    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        loss = trainer.epoch(pixels, targets, np.arange(len(photos)))
        seconds = time.perf_counter() - started
        print(f"{version} | epoch {epoch}/{epochs} loss {loss:.4f} | {seconds:.0f} s", flush=True)
    # Kept in the data folder, so a failed export does not cost the training
    torch.save(trainer.model.state_dict(), Path(data) / f"{version}.pt")
    export(trainer.model, pixels, version, path)


def score_test_set(onnx_files, mit_file, c, data, out):
    """Score every final model on the test photos and write one results file."""
    photos = read_photos(data, "test")
    targets, groups = targets_of(photos), photos.group.to_numpy()
    probabilities = {"mit_reference": read_mit_scores(mit_file, photos)}
    for file in onnx_files:
        session = open_model(file)
        _, height, width, _ = session.get_inputs()[0].shape
        version = session.get_modelmeta().custom_metadata_map["model_version"]
        print(f"Scoring {version}", flush=True)
        probabilities[version] = run_model(session, load_pixels(data, "test", f"{width}x{height}"))
    dev_targets = targets_of(read_photos(data, "dev"))
    simple_model = _fit_simple_model(_frozen_features(data, "dev"), dev_targets, c)
    probabilities["simple_model"] = simple_model.predict_proba(_frozen_features(data, "test"))

    random = random_order(targets)
    results = {
        "scored": datetime.now(UTC).isoformat(timespec="seconds"),
        "photos": len(photos),
        "serious": int(is_serious(targets).sum()),
        "reviewed": round(random["found_in_first_tenth"] * len(photos)),
        "random_order": random,
        "models": {
            name: score_report(targets, values, groups) for name, values in probabilities.items()
        },
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


def read_mit_scores(path, photos):
    """Return MIT's probabilities in our photo and label order."""
    scores = pd.read_csv(path, index_col="photo")
    if sorted(scores.index) != sorted(photos.photo):
        raise ValueError(f"{path} does not cover exactly the test photos")
    return scores.loc[photos.photo, list(LABELS)].to_numpy()


def _trainer(settings):
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(settings.seed)
    model = PhotoModel(settings.model, settings.hidden, settings.dropout)
    return Trainer(model, settings.lr, MODELS[settings.model][1], settings.seed)


def _scores(targets, probabilities):
    serious, scores = is_serious(targets), review_scores(probabilities)
    label_mean, _ = mean_average_precision(targets, probabilities)
    return {
        "average_precision": round(average_precision(serious, scores), 4),
        "found_in_first_tenth": round(found_in_first_tenth(serious, scores), 4),
        "mean_average_precision": round(label_mean, 4),
    }


def _frozen_features(data, split):
    """Return what the pretrained network sees in each photo, before any training on ours."""
    pixels = load_pixels(data, split, SIMPLE_SIZE)
    model = PhotoModel(SIMPLE_BACKBONE)
    model.head = torch.nn.Identity()
    return predict(model, pixels, np.arange(len(pixels)))


def _fit_simple_model(features, targets, c):
    # scikit-learn 1.10 replaced C with alpha = 1 / C
    regression = LogisticRegression(alpha=1 / c, max_iter=1000)
    return make_pipeline(StandardScaler(), OneVsRestClassifier(regression)).fit(features, targets)


def _describe(settings):
    names = ("lr", "dropout", "hidden", "c", "fold")
    values = [f"{name}={getattr(settings, name)}" for name in names]
    used = [text for text in values if not text.endswith("None")]
    return " ".join([settings.model, settings.size, *used])


def _gpu_memory():
    return f", {torch.cuda.max_memory_reserved() / 2**30:.1f} GB" if DEVICE == "cuda" else ""


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, text):
        added = commands.add_parser(name, help=text)
        added.add_argument("--data", type=Path, default=Path("data"))
        return added

    def add_settings(added):
        added.add_argument("--model", choices=MODELS, default="efficientnet_b0")
        added.add_argument("--size", default="384x256", help="width x height")
        added.add_argument("--lr", type=float, required=True)
        added.add_argument("--dropout", type=float, default=0.0)
        added.add_argument("--hidden", type=int, default=0, help="extra layer, 0 for none")
        added.add_argument("--seed", type=int, default=0)

    cache = command("cache", "prepare the dev photos for one input size")
    cache.add_argument("--size", default="384x256", help="width x height")
    cache.add_argument("--workers", type=int, default=4)

    simple = command("simple", "score logistic regression on frozen features")
    simple.add_argument("--c", type=float, nargs="+", required=True)

    tuning = command("tune", "train on two folds and score the third")
    add_settings(tuning)
    tuning.add_argument("--max-epochs", type=int, default=15)
    for added in (simple, tuning):
        added.add_argument("--fold", type=int, default=3)
        added.add_argument("--runs", type=Path, default=Path("results/runs.csv"))

    final = command("final", "train on all dev photos and export")
    add_settings(final)
    final.add_argument("--epochs", type=int, required=True, help="0 checks the export only")
    final.add_argument("--version", required=True, help="stored in the file as model_version")
    final.add_argument("--out", type=Path, required=True)

    test = command("test", "score the final models on the test photos, once")
    test.add_argument("--score-test-set", action="store_true", help="confirm that you mean it")
    test.add_argument("--onnx", type=Path, nargs="+", required=True)
    test.add_argument("--mit", type=Path, required=True, help="from scripts/mit_reference.py")
    test.add_argument("--c", type=float, required=True, help="chosen for the simple model")
    test.add_argument("--out", type=Path, default=Path("results/test.json"))

    args = parser.parse_args(arguments)
    if args.command == "cache":
        print(load_pixels(args.data, "dev", args.size, args.workers).shape)
    elif args.command == "simple":
        tune_simple_model(args.c, args.fold, args.data, args.runs)
    elif args.command == "test":
        if not args.score_test_set:
            sys.exit("The test photos are scored once, at the end. Add --score-test-set to do it.")
        if args.out.exists():
            sys.exit(f"{args.out} already exists: the test photos were scored before.")
        score_test_set(args.onnx, args.mit, args.c, args.data, args.out)
    else:
        model = {"model": args.model, "size": args.size, "seed": args.seed}
        head = {"lr": args.lr, "dropout": args.dropout, "hidden": args.hidden}
        if args.command == "tune":
            settings = Settings(**model, **head, fold=args.fold, max_epochs=args.max_epochs)
            tune(settings, args.data, args.runs)
        else:
            train_final(Settings(**model, **head), args.epochs, args.data, args.out, args.version)


if __name__ == "__main__":
    main()
