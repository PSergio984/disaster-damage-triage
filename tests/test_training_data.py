import numpy as np
import pytest

pytest.importorskip("pandas")

from PIL import Image
from tiny_photos import make_photos

from training.data import load_pixels, read_photos, split_rows


@pytest.fixture
def data(tmp_path):
    return make_photos(tmp_path / "data")


def cache_files(data):
    return sorted(path.name for path in (data / "cache").iterdir())


def test_dev_and_test_photos_are_read_apart(data):
    assert list(read_photos(data, "dev").photo) == [f"{i}.jpg" for i in range(12)]
    assert list(read_photos(data, "test").photo) == ["test1.jpg", "test0.jpg"]


def test_validation_photos_are_never_in_training(data):
    training, validation = split_rows(read_photos(data, "dev"), fold=3)
    assert list(validation) == [4, 5, 7, 9]
    assert list(training) == [0, 1, 2, 3, 6, 8, 10, 11]


def test_a_disaster_on_both_sides_is_refused(data):
    photos = read_photos(data, "dev")
    photos.loc[0, "group"] = "disaster3"
    with pytest.raises(ValueError, match="disaster3"):
        split_rows(photos, fold=3)


def test_an_empty_fold_is_refused(data):
    with pytest.raises(ValueError, match="fold 4"):
        split_rows(read_photos(data, "dev"), fold=4)


def test_pixels_follow_the_table(data):
    # The test photos have no files, so this also shows that they are not opened
    pixels = load_pixels(data, "dev", "48x32")
    assert pixels.shape == (12, 32, 48, 3) and pixels.dtype == np.uint8
    for row in range(12):
        assert abs(int(pixels[row, 16, 24, 0]) - 20 * row) <= 2


def test_cache_is_reused(data):
    load_pixels(data, "dev", "48x32")
    [name] = cache_files(data)
    saved = np.load(data / "cache" / name)
    saved[0] = 99
    np.save(data / "cache" / name, saved)
    assert load_pixels(data, "dev", "48x32")[0, 0, 0, 0] == 99


def test_each_size_has_its_own_cache(data):
    load_pixels(data, "dev", "48x32")
    assert load_pixels(data, "dev", "96x64").shape == (12, 64, 96, 3)
    assert len(cache_files(data)) == 2


def test_cache_is_rebuilt_when_the_table_changes(data):
    load_pixels(data, "dev", "48x32")
    table = (data / "photos.csv").read_text().splitlines()
    del table[1]  # photo 0
    (data / "photos.csv").write_text("\n".join(table))
    pixels = load_pixels(data, "dev", "48x32")
    assert len(pixels) == 11 and abs(int(pixels[0, 16, 24, 0]) - 20) <= 2
    assert len(cache_files(data)) == 1, "the old cache should be gone"


def test_cache_is_rebuilt_when_a_photo_changes(data):
    load_pixels(data, "dev", "48x32")
    Image.new("RGB", (300, 200), (200, 0, 0)).save(data / "photos" / "0.jpg")
    assert abs(int(load_pixels(data, "dev", "48x32")[0, 16, 24, 0]) - 200) <= 2


def test_half_written_cache_is_never_used(data):
    good = (data / "photos" / "11.jpg").read_bytes()
    (data / "photos" / "11.jpg").write_bytes(b"x" * len(good))
    with pytest.raises(OSError):
        load_pixels(data, "dev", "48x32")
    assert cache_files(data) == []
    (data / "photos" / "11.jpg").write_bytes(good)
    assert abs(int(load_pixels(data, "dev", "48x32")[11, 16, 24, 0]) - 220) <= 2
