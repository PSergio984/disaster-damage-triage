import pytest

pytest.importorskip("torch")

from scripts.final import average_epochs


def test_final_training_uses_the_average_best_epoch():
    assert average_epochs([{"best_epoch": "4"}, {"best_epoch": "6"}, {"best_epoch": "9"}]) == 6
    assert average_epochs([{"best_epoch": "1"}]) == 1
