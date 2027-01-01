import csv
import os

import pytest

from training import runs
from training.runs import Settings, find_run, log_run

SCORES = {"best_epoch": 4, "average_precision": 0.5}


def test_a_finished_run_is_found_again(tmp_path):
    path = tmp_path / "results" / "runs.csv"
    first, second = Settings("bit_50", "672x448", lr=3e-5), Settings("bit_50", "672x448", lr=1e-4)
    assert find_run(path, first, "abc") is None
    log_run(path, first, "abc", SCORES)
    assert find_run(path, second, "abc") is None
    log_run(path, second, "abc", {**SCORES, "best_epoch": 7})
    assert find_run(path, first, "abc")["best_epoch"] == "4"
    assert find_run(path, second, "abc")["best_epoch"] == "7"
    with open(path, newline="") as file:
        assert len(list(csv.reader(file))) == 3, "one header and two runs"


def test_a_run_on_other_photos_does_not_count(tmp_path):
    settings = Settings("bit_50", "672x448", lr=3e-5)
    log_run(tmp_path / "runs.csv", settings, "abc", SCORES)
    assert find_run(tmp_path / "runs.csv", settings, "def") is None


def test_a_shorter_run_does_not_count(tmp_path):
    log_run(tmp_path / "runs.csv", Settings("bit_50", "672x448", max_epochs=1), "abc", SCORES)
    assert find_run(tmp_path / "runs.csv", Settings("bit_50", "672x448"), "abc") is None


def test_an_open_file_does_not_lose_the_run(tmp_path, monkeypatch):
    path, settings = tmp_path / "runs.csv", Settings("bit_50", "672x448")
    replace, failures = os.replace, [PermissionError("open in Excel")]

    def busy_once(*names):
        if failures:
            raise failures.pop()
        replace(*names)

    monkeypatch.setattr(runs.os, "replace", busy_once)
    monkeypatch.setattr(runs.time, "sleep", lambda seconds: None)
    log_run(path, settings, "abc", SCORES)
    assert find_run(path, settings, "abc")


def test_a_failed_write_keeps_the_earlier_runs(tmp_path, monkeypatch):
    path, settings = tmp_path / "runs.csv", Settings("bit_50", "672x448")
    log_run(path, settings, "abc", SCORES)
    before = path.read_bytes()

    def broken(*names):
        raise OSError("disk full")

    monkeypatch.setattr(runs.os, "replace", broken)
    with pytest.raises(OSError, match="disk full"):
        log_run(path, settings, "abc", SCORES)
    assert path.read_bytes() == before
