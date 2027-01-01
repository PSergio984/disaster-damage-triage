"""A made-up data folder, small enough to train on in a second."""

import csv

from PIL import Image

from damage.labels import LABELS

DEV_FOLDS = (1, 1, 2, 2, 3, 3, 1, 3, 2, 3, 1, 2)
TEST_PHOTOS = 2


def make_photos(data):
    """Write 12 dev photos and list 2 test photos whose files do not exist.

    Photo i is plain red of strength 20 * i. Even photos have every label.
    Each fold holds one disaster.
    """
    (data / "photos").mkdir(parents=True)
    rows = []
    for i, fold in enumerate(DEV_FOLDS):
        Image.new("RGB", (96, 64), (20 * i, 0, 0)).save(data / "photos" / f"{i}.jpg")
        rows.append([f"{i}.jpg", f"url{i}", "dev", f"disaster{fold}", fold, "", ""] + [1 - i % 2] * 12)
    for i in range(TEST_PHOTOS):
        rows.insert(1, [f"test{i}.jpg", f"test-url{i}", "test", "disaster9", "", "", ""] + [1] * 12)
    write_table(data, rows)
    return data


def write_table(data, rows):
    with open(data / "photos.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["photo", "url", "split", "group", "fold", "lat", "lon", *LABELS])
        writer.writerows(rows)
