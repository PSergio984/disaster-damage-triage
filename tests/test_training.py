import json

import numpy as np
import pytest

for package in ("pandas", "torch", "timm", "sklearn", "onnx", "onnxscript"):
    pytest.importorskip(package)

import onnx
import onnxruntime
import timm
import torch
from PIL import Image
from tiny_photos import make_photos

import train
from damage.labels import LABELS
from training import model as model_module
from training.data import load_pixels
from training.export import export
from training.model import PhotoModel, Trainer, augment, predict
from training.runs import Settings

TINY = Settings("tiny", "96x64", lr=1e-3, dropout=0.0, hidden=0, fold=3, max_epochs=2)


@pytest.fixture
def data(tmp_path, monkeypatch):
    # timm's own test model, without downloaded weights
    monkeypatch.setitem(model_module.MODELS, "tiny", ("test_efficientnet.r160_in1k", 4))
    create = timm.create_model
    monkeypatch.setattr(timm, "create_model", lambda name, **options: create(name, **options | {"pretrained": False}))
    monkeypatch.setattr(train, "SIMPLE_BACKBONE", "tiny")
    monkeypatch.setattr(train, "SIMPLE_SIZE", "96x64")
    return make_photos(tmp_path / "data")


def test_photos_are_normalised_with_the_models_own_numbers(data):
    # test_efficientnet: mean 0.485, 0.456, 0.406 and std 0.229, 0.224, 0.225
    photo = torch.tensor([[[[255, 0, 255]]]], dtype=torch.uint8)
    values = PhotoModel("tiny").normalised(photo.permute(0, 3, 1, 2) / 255).flatten().tolist()
    assert values == pytest.approx([0.515 / 0.229, -0.456 / 0.224, 0.594 / 0.225], abs=1e-4)


@pytest.mark.parametrize("hidden, layers", [(0, [(256, 12)]), (256, [(256, 256), (256, 12)])])
def test_extra_layer(data, hidden, layers):
    head = PhotoModel("tiny", hidden=hidden, dropout=0.5).head
    linear = [layer for layer in head if isinstance(layer, torch.nn.Linear)]
    assert [(layer.in_features, layer.out_features) for layer in linear] == layers
    assert [layer.p for layer in head if isinstance(layer, torch.nn.Dropout)] == [0.5]


def test_augmentation_is_mild_and_flips_about_half():
    torch.manual_seed(0)
    photos = torch.full((200, 3, 2, 2), 0.4)
    photos[:, :, :, 1] = 0.6  # right half is brighter
    changed = augment(photos)
    flipped = (changed[:, 0, 0, 0] > changed[:, 0, 0, 1]).float().mean()
    assert 0.4 < flipped < 0.6
    # Brightness and contrast change by at most 20%: 0.6 * 1.2 + 20% of the gap to the mean
    assert changed.min() > 0.25 and changed.max() < 0.8
    assert changed.std(dim=0).min() > 0.01, "photos should not all change in the same way"


class Brightness(torch.nn.Module):
    def forward(self, photo):
        return photo.float().mean(dim=(1, 2))


class Plain(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weights = torch.nn.Parameter(torch.zeros(3, 12))

    def forward(self, photo):
        return photo.float().mean(dim=(1, 2)) / 255 @ self.weights


def test_small_steps_add_up_to_the_same_update():
    pixels = np.random.default_rng(0).integers(0, 256, (6, 2, 2, 3), dtype=np.uint8)
    targets = np.eye(6, 12, dtype=np.float32)
    weights = []
    for micro_batch in (4, 6):  # 4 leaves an uneven rest of 2
        plain = Plain()
        Trainer(plain, lr=0.1, micro_batch=micro_batch, seed=0).epoch(pixels, targets, np.arange(6))
        weights.append(plain.weights.detach().cpu())
    assert weights[0].abs().min() > 0
    torch.testing.assert_close(weights[0], weights[1])


def test_extreme_values_survive_prediction():
    # Half precision ends at 65,504. Nearly black photos passed that in EfficientNet-B0.
    layer = torch.nn.Linear(3, 1, bias=False)
    torch.nn.init.constant_(layer.weight, 100)
    model = torch.nn.Sequential(Brightness(), layer)
    white = np.full((1, 2, 2, 3), 255, dtype=np.uint8)
    assert predict(model, white, np.arange(1)) == pytest.approx(255 * 3 * 100)


def test_results_come_back_in_the_order_asked():
    # Photo i is a flat grey of strength i, and there are more photos than read-ahead holds
    pixels = np.repeat(np.arange(250, dtype=np.uint8), 12).reshape(250, 2, 2, 3)
    rows = np.arange(250)[::-1]
    assert predict(Brightness(), pixels, rows)[:, 0].tolist() == list(range(249, -1, -1))
    assert predict(Brightness(), pixels, rows[:1])[:, 0].tolist() == [249]


def test_training_lowers_the_loss(data):
    torch.manual_seed(0)
    trainer = Trainer(PhotoModel("tiny"), lr=1e-2, micro_batch=4, seed=0)
    pixels = load_pixels(data, "dev", "96x64")
    targets = np.repeat(np.arange(12)[:, None] >= 6, 12, axis=1).astype(np.float32)  # bright
    losses = [trainer.epoch(pixels, targets, np.arange(12)) for _ in range(20)]
    assert losses[-1] < 0.5 * losses[0]


def test_stops_after_three_epochs_without_a_better_score():
    assert train.best_epoch([0.5, 0.6, 0.55]) == 2
    assert train.best_epoch([0.5, 0.6, 0.6]) == 2, "an equal score is not better"
    assert not train.should_stop([0.5, 0.6, 0.55, 0.6])
    assert train.should_stop([0.5, 0.6, 0.55, 0.6, 0.59])


def test_tuning_run_keeps_validation_photos_out_of_training(data, tmp_path, monkeypatch):
    trained, scored = [], []
    epoch = Trainer.epoch
    monkeypatch.setattr(
        Trainer, "epoch", lambda self, p, t, rows: trained.append(rows) or epoch(self, p, t, rows)
    )
    monkeypatch.setattr(
        train, "predict", lambda m, p, rows: scored.append(rows) or predict(m, p, rows)
    )
    row = train.tune(TINY, data, tmp_path / "runs.csv")
    with open(train.validation_file(data, TINY)) as file:
        saved = [line.split(",")[0] for line in file]
    assert saved == ["photo", "4.jpg", "5.jpg", "7.jpg", "9.jpg"]
    assert len(trained) == len(scored) == 2
    assert all(list(rows) == [0, 1, 2, 3, 6, 8, 10, 11] for rows in trained)
    assert all(list(rows) == [4, 5, 7, 9] for rows in scored)
    assert row["epochs"] == "2" and 0 < float(row["average_precision"]) <= 1


def test_tuning_makes_no_test_cache(data, tmp_path):
    train.tune(TINY, data, tmp_path / "runs.csv")
    assert [path.name[:4] for path in (data / "cache").iterdir()] == ["dev_"]


def test_simple_model_logs_one_run_per_strength(data, tmp_path):
    rows = train.tune_simple_model([0.01, 1.0], 3, data, tmp_path / "runs.csv")
    assert [row["c"] for row in rows] == ["0.01", "1.0"]
    assert {row["model"] for row in rows} == {"logistic_regression"}


@pytest.fixture
def exported(data, tmp_path):
    torch.manual_seed(0)
    model = PhotoModel("tiny", hidden=256).eval()
    photos = load_pixels(data, "dev", "96x64")
    path = tmp_path / "models" / "model.onnx"
    export(model, photos, "tiny-v1", path)
    return model, photos, path


def test_exported_model_has_the_agreed_interface(exported):
    _, _, path = exported
    session = onnxruntime.InferenceSession(path)
    [photo], [probabilities] = session.get_inputs(), session.get_outputs()
    assert (photo.name, photo.type, photo.shape) == ("photo", "tensor(uint8)", [1, 64, 96, 3])
    assert probabilities.name == "probabilities" and probabilities.type == "tensor(float)"
    assert probabilities.shape == [1, 12]
    assert session.get_modelmeta().custom_metadata_map["model_version"] == "tiny-v1"
    assert [file.name for file in path.parent.iterdir()] == ["model.onnx"], "one file only"


def test_exported_model_matches_pytorch(exported):
    model, photos, path = exported
    session = onnxruntime.InferenceSession(path)
    for photo in photos[:3]:
        [[*ours]] = session.run(None, {"photo": photo[None]})[0]
        with torch.no_grad():
            theirs = torch.sigmoid(model.cpu()(torch.from_numpy(photo[None].copy())))[0].tolist()
        assert ours == pytest.approx(theirs, abs=0.001)


def test_a_model_that_does_not_match_is_not_kept(exported, tmp_path, monkeypatch):
    model, photos, _ = exported
    save = onnx.save

    def save_damaged(proto, path, **options):
        for weights in proto.graph.initializer:
            if list(weights.dims) == [12]:  # the offsets of the last layer
                weights.raw_data = np.full(12, 3, dtype=np.float32).tobytes()
        save(proto, path, **options)

    monkeypatch.setattr(onnx, "save", save_damaged)
    with pytest.raises(ValueError, match="differs from PyTorch"):
        export(model, photos, "tiny-v1", tmp_path / "bad" / "model.onnx")
    assert list((tmp_path / "bad").iterdir()) == []


def test_final_training_uses_every_dev_photo(data, tmp_path, monkeypatch):
    trained = []
    monkeypatch.setattr(Trainer, "epoch", lambda self, p, t, rows: trained.append(rows) or 0.0)
    train.train_final(TINY, 2, data, tmp_path / "model.onnx", "tiny-v1")
    assert [list(rows) for rows in trained] == [list(range(12))] * 2
    assert (tmp_path / "model.onnx").exists()


def test_test_photos_need_an_explicit_flag(data, tmp_path):
    with pytest.raises(SystemExit, match="--score-test-set"):
        train.main(["test", "--data", str(data), "--onnx", "m.onnx", "--mit", "m.csv", "--c", "1"])
    assert not (data / "cache").exists()


def test_scoring_the_test_set(data, exported, tmp_path):
    for i, strength in enumerate((0, 200)):
        Image.new("RGB", (96, 64), (strength, 0, 0)).save(data / "photos" / f"test{i}.jpg")
    table = (data / "photos.csv").read_text().replace(
        "test1.jpg,test-url1,test,disaster9,,,," + ",".join("1" * 12),
        "test1.jpg,test-url1,test,disaster9,,,," + ",".join("0" * 12),
    )
    (data / "photos.csv").write_text(table)
    # MIT's file lists the photos and labels in another order than ours
    mit = tmp_path / "mit.csv"
    names = ["photo", *reversed(LABELS)]
    mit.write_text("\n".join([",".join(names), *(f"{p}.jpg" + f",{s}" * 12 for p, s in
                                                [("test0", 0.9), ("test1", 0.2)])]))
    command = ["test", "--score-test-set", "--data", str(data), "--onnx", str(exported[2]),
               "--mit", str(mit), "--c", "1", "--out", str(tmp_path / "test.json")]  # fmt: skip
    train.main(command)
    results = json.loads((tmp_path / "test.json").read_text())
    assert (results["photos"], results["serious"], results["reviewed"]) == (2, 1, 1)
    assert set(results["models"]) == {"tiny-v1", "simple_model", "mit_reference"}
    assert results["models"]["mit_reference"]["average_precision"] == 1
    assert results["random_order"]["found_in_first_tenth"] == 0.5
    with pytest.raises(SystemExit, match="already"):
        train.main(command)


def test_mit_scores_for_other_photos_are_refused(data, tmp_path):
    mit = tmp_path / "mit.csv"
    mit.write_text(",".join(["photo", *LABELS]) + "\ntest0.jpg" + ",0.5" * 12)
    with pytest.raises(ValueError, match="test photos"):
        train.read_mit_scores(mit, train.read_photos(data, "test"))
