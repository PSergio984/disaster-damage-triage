"""Read the photo table, prepare pixels once, and keep disasters apart."""

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from damage import photo as photo_module
from damage.labels import LABELS, SERIOUS

CHUNK = 64


def read_photos(data, split):
    """Return the rows of photos.csv for one split, "dev" or "test"."""
    photos = pd.read_csv(Path(data) / "photos.csv")
    return photos[photos.split == split].reset_index(drop=True)


def targets_of(photos):
    return photos[list(LABELS)].to_numpy(dtype=np.float32)


def is_serious(targets):
    """Return which rows of a 12-label table have at least one serious label."""
    return targets[:, [LABELS.index(label) for label in SERIOUS]].any(axis=1)


def split_rows(photos, fold):
    """Return the row numbers for training and for validation on one fold."""
    in_fold = (photos.fold == fold).to_numpy()
    if not in_fold.any() or in_fold.all():
        raise ValueError(f"fold {fold} needs photos on both sides of the split")
    shared = set(photos.group[in_fold]) & set(photos.group[~in_fold])
    if shared:
        raise ValueError(f"disasters on both sides of the split: {sorted(shared)}")
    return np.flatnonzero(~in_fold), np.flatnonzero(in_fold)


def table_id(data):
    """Return a short code for the contents of photos.csv."""
    return hashlib.sha256((Path(data) / "photos.csv").read_bytes()).hexdigest()[:8]


def parse_size(size):
    width, height = size.split("x")
    return int(width), int(height)


def load_pixels(data, split, size, workers=4):
    """Return the split's photos as (photos, height, width, 3) pixels read from disk.

    The first call prepares every photo and saves the result in data/cache. The file
    name holds a code for everything the pixels depend on, so an outdated cache is
    never picked up. The file gets that name only once it is complete.
    """
    files = [Path(data) / "photos" / name for name in read_photos(data, split).photo]
    cache = Path(data) / "cache"
    path = cache / f"{split}_{size}_{_pixels_id(data, files)}.npy"
    if not path.exists():
        cache.mkdir(exist_ok=True)
        unfinished = path.with_suffix(f".{os.getpid()}.part")
        try:
            _write_pixels(unfinished, files, size, workers)
            os.replace(unfinished, path)
        finally:
            unfinished.unlink(missing_ok=True)
        _delete_others(cache.glob(f"{split}_{size}_*"), path)
    return np.load(path, mmap_mode="r")


def _pixels_id(data, files):
    sizes = [file.stat().st_size for file in files]
    prepared_by = Path(photo_module.__file__).read_text()
    return hashlib.sha256(f"{table_id(data)} {sizes} {prepared_by}".encode()).hexdigest()[:12]


def _write_pixels(path, files, size, workers):
    width, height = parse_size(size)

    def prepare(file):
        with Image.open(file) as image:
            return photo_module.fit(image, width, height)

    header = {"descr": "|u1", "fortran_order": False, "shape": (len(files), height, width, 3)}
    with open(path, "wb") as output, ThreadPoolExecutor(workers) as pool:
        np.lib.format.write_array_header_1_0(output, header)
        for start in range(0, len(files), CHUNK):
            for pixels in pool.map(prepare, files[start : start + CHUNK]):
                output.write(pixels.tobytes())


def _delete_others(paths, keep):
    for path in paths:
        if path != keep:
            try:
                path.unlink()
            except PermissionError:
                print(f"{path.name} is outdated but in use, so it was not deleted")
