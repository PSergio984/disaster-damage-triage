import numpy as np
import pytest

for package in ("pandas", "torch"):
    pytest.importorskip(package)

from damage.labels import LABELS
from scripts.mit_reference import MODEL, in_our_order, main


def test_labels_are_matched_by_name():
    # A model that lists its labels backwards, and gives label i of ours the value i
    label2id = {label: 11 - i for i, label in enumerate(LABELS)}
    theirs = np.arange(11, -1, -1)[None]
    assert in_our_order(theirs, label2id).tolist() == [list(range(12))]


def test_a_missing_label_is_refused():
    with pytest.raises(KeyError):
        in_our_order(np.zeros((1, 11)), {label: i for i, label in enumerate(LABELS[1:])})


def test_only_the_version_that_never_saw_the_test_photos():
    assert MODEL == "MITLL/LADI-v2-classifier-small-reference"


def test_test_photos_need_an_explicit_flag(tmp_path):
    with pytest.raises(SystemExit, match="--score-test-set"):
        main(["--data", str(tmp_path)])
