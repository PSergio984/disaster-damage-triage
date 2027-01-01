import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

for package in ("pandas", "torch", "timm", "sklearn"):
    pytest.importorskip(package)

from scripts import tune
from training.runs import Settings, find_run, log_run


ROOT = Path(__file__).parent.parent


def scored(**scores):
    return [(name, {"average_precision": str(value)}) for name, value in scores.items()]


def test_small_differences_go_to_the_simpler_setting():
    assert tune.pick(scored(none=0.500, layer=0.509)) == "none"
    assert tune.pick(scored(none=0.500, layer=0.520)) == "layer"
    # "b" is within 0.01 of the best, "a" is not
    assert tune.pick(scored(a=0.500, b=0.512, c=0.515)) == "b"


def test_learning_rate_ties_go_to_the_shorter_training():
    runs = [
        (1e-4, {"average_precision": "0.505", "best_epoch": "12"}),
        (3e-4, {"average_precision": "0.500", "best_epoch": "5"}),
        (1e-3, {"average_precision": "0.400", "best_epoch": "1"}),
    ]
    assert tune.pick(tune.shortest_first(runs)) == 3e-4


def test_each_step_uses_the_best_settings_so_far():
    asked = []

    def run(settings):
        asked.append(settings)
        score = 0.5
        score += 0.1 * (settings.lr == 3e-4)
        score += 0.1 * (settings.dropout == 0.2)
        score += 0.001 * (settings.hidden == 256)  # a tie
        score += 0.1 * (settings.size == "672x448")
        return {"average_precision": str(score), "best_epoch": "5"}

    best = tune.tune_all(run)
    small, large = "384x256", "672x448"
    b0, bit = "efficientnet_b0", "bit_50"
    assert asked == [
        Settings(b0, small, lr=1e-4, dropout=0.0, hidden=0),
        Settings(b0, small, lr=3e-4, dropout=0.0, hidden=0),
        Settings(b0, small, lr=1e-3, dropout=0.0, hidden=0),
        Settings(b0, small, lr=3e-4, dropout=0.0, hidden=0),
        Settings(b0, small, lr=3e-4, dropout=0.2, hidden=0),
        Settings(b0, small, lr=3e-4, dropout=0.5, hidden=0),
        Settings(b0, small, lr=3e-4, dropout=0.2, hidden=0),
        Settings(b0, small, lr=3e-4, dropout=0.2, hidden=256),
        Settings(b0, small, lr=3e-4, dropout=0.2, hidden=0),
        Settings(b0, large, lr=3e-4, dropout=0.2, hidden=0),
        Settings(bit, large, lr=1e-4, dropout=0.2, hidden=0),
        Settings(bit, large, lr=3e-5, dropout=0.2, hidden=0),
    ]
    assert best[b0] == Settings(b0, large, lr=3e-4, dropout=0.2, hidden=0)
    assert best[bit].size == large


@pytest.fixture
def runner(tmp_path, monkeypatch):
    """A runner whose training only logs a made-up score."""
    (tmp_path / "photos.csv").write_text("photo\n")
    started = []

    def train_once(settings, data, runs):
        started.append(settings)
        return log_run(runs, settings, tune.table_id(data), {"average_precision": 0.5})

    monkeypatch.setattr(tune.train, "tune", train_once)
    return tmp_path, tmp_path / "runs.csv", started


def test_finished_runs_are_skipped(runner):
    data, runs, started = runner
    settings = Settings("bit_50", "672x448", lr=1e-4)
    later = datetime.now(UTC) + timedelta(hours=1)
    first = tune.run_or_skip(settings, data, runs, later)
    assert tune.run_or_skip(settings, data, runs, later) == first
    assert started == [settings]


def test_nothing_new_starts_after_the_stop_time(runner):
    data, runs, started = runner
    done, new = Settings("bit_50", "672x448", lr=1e-4), Settings("bit_50", "672x448", lr=3e-5)
    now = datetime.now(UTC)
    tune.run_or_skip(done, data, runs, now + timedelta(hours=1))
    assert tune.run_or_skip(done, data, runs, now), "a finished run can still be read"
    with pytest.raises(tune.OutOfTime):
        tune.run_or_skip(new, data, runs, now)
    assert started == [done] and find_run(runs, new, tune.table_id(data)) is None


def test_ctrl_c_during_a_run_keeps_the_finished_runs(runner, monkeypatch):
    data, runs, _ = runner
    done, stopped = Settings("bit_50", "672x448", lr=1e-4), Settings("bit_50", "672x448", lr=3e-5)
    later = datetime.now(UTC) + timedelta(hours=1)
    tune.run_or_skip(done, data, runs, later)
    before = runs.read_bytes()

    def interrupted(*arguments):
        raise KeyboardInterrupt

    monkeypatch.setattr(tune.train, "tune", interrupted)
    with pytest.raises(KeyboardInterrupt):
        tune.run_or_skip(stopped, data, runs, later)
    assert runs.read_bytes() == before


# Runs the real tuning command. Training only logs a made-up score, except for the
# third network, where the process hangs while training or while saving.
HANGING_TUNING = """
import os, sys, time
from scripts import tune
from training.runs import Settings, log_run

data, runs, moment = sys.argv[1:]
started = []

def hang(*arguments):
    print("hanging", flush=True)
    time.sleep(60)

def simple(strengths, fold, data, runs):
    for c in strengths:
        settings = Settings("logistic_regression", tune.SMALL, c=c, max_epochs=None)
        log_run(runs, settings, tune.table_id(data), {"average_precision": 0.1})

def network(settings, data, runs):
    started.append(settings)
    if len(started) == 3:
        if moment == "training":
            hang()
        os.replace = hang
    return log_run(runs, settings, tune.table_id(data), {"average_precision": 0.5, "best_epoch": 1})

tune.train.tune_simple_model, tune.train.tune = simple, network
sys.argv = ["tune", "--data", data, "--runs", runs, "--stop-at", "2999-01-01T00:00+00:00"]
tune.main()
"""


@pytest.mark.parametrize("moment", ["training", "saving"])
def test_a_killed_process_repeats_only_the_unfinished_run(runner, moment):
    data, runs, started = runner
    command = [sys.executable, "-c", HANGING_TUNING, str(data), str(runs), moment]
    with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, text=True) as process:
        output = iter(process.stdout.readline, "")
        assert any(line.strip() == "hanging" for line in output)
        process.kill()

    later = datetime.now(UTC) + timedelta(hours=1)
    rates = [Settings("efficientnet_b0", tune.SMALL, lr=lr, dropout=0.0, hidden=0)
             for lr in (1e-4, 3e-4, 1e-3)]  # fmt: skip
    for settings in rates:
        tune.run_or_skip(settings, data, runs, later)
    assert started == rates[2:], "the first two were saved before the kill"
    assert len(runs.read_text().splitlines()) == 1 + len(tune.STRENGTHS) + 3


@pytest.mark.skipif(sys.platform != "win32", reason="priority is only lowered on Windows")
def test_tuning_gives_way_to_other_programs():
    check = (
        "import ctypes; from scripts.tune import lower_priority; lower_priority(); "
        "kernel32 = ctypes.WinDLL('kernel32'); "
        "kernel32.GetCurrentProcess.restype = ctypes.c_void_p; "
        "print(kernel32.GetPriorityClass(ctypes.c_void_p(kernel32.GetCurrentProcess())))"
    )
    result = subprocess.run([sys.executable, "-c", check], cwd=ROOT, capture_output=True, text=True)
    assert result.stdout.strip() == "16384"  # BELOW_NORMAL_PRIORITY_CLASS in Microsoft's docs


def test_stop_time(tmp_path, monkeypatch):
    """Past the stop time nothing starts. Without one, a run starts on any date."""
    started = []
    monkeypatch.setattr(tune.train, "tune", lambda settings, data, runs: started.append(settings))
    monkeypatch.setattr(tune, "table_id", lambda data: "abc")
    settings, runs = Settings("efficientnet_b0", tune.SMALL), tmp_path / "runs.csv"
    with pytest.raises(tune.OutOfTime):
        tune.run_or_skip(settings, tmp_path, runs, datetime(2020, 1, 1, tzinfo=UTC))
    assert started == []
    tune.run_or_skip(settings, tmp_path, runs, None)
    assert started == [settings]
