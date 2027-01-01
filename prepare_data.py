"""Turn the official LADI v2 archive into small photos and one table of labels."""

import argparse
import csv
import hashlib
import io
import shutil
import tarfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from urllib.request import Request, urlopen

from PIL import Image, ImageOps

from damage.groups import assign_folds, group_of, needs_date
from damage.labels import LABELS, SERIOUS
from damage.photo import GPS_IFD, location

ARCHIVE_URL = "https://ladi.s3.amazonaws.com/ladi_v2_resized.tar.gz"
# The archive also holds "train_full" label files. They include the test photos: never use them.
LABEL_FILES = {
    "v2/ladi_v2a_labels_train_resized.csv": "dev",
    "v2/ladi_v2a_labels_val_resized.csv": "dev",
    "v2/ladi_v2a_labels_test_resized.csv": "test",
}
OFFICIAL_COUNTS = {"dev": 8882, "test": 1049}
COLUMNS = ("photo", "url", "split", "group", "fold", "lat", "lon", *LABELS)
EXIF_IFD, DATE_TAKEN = 0x8769, 0x9003
CREDIT_TAGS = (0x8298, 0x013B)  # copyright, artist


def download(url, path):
    """Download to a .part file, continuing an earlier one, and rename it when complete."""
    with urlopen(Request(url, method="HEAD"), timeout=60) as response:
        total = int(response.headers["Content-Length"])
    print(f"Downloading {total / 1e9:.2f} GB to {path}. If it stops, run the command again to continue.")
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    done = part.stat().st_size if part.exists() else 0
    if done < total:
        request = Request(url, headers={"Range": f"bytes={done}-"})
        with urlopen(request, timeout=60) as response:
            # 206 means the server sent only the missing bytes.
            with part.open("ab" if response.status == 206 else "wb") as file:
                shutil.copyfileobj(response, file, 1 << 20)
    done = part.stat().st_size
    if done != total:
        raise SystemExit(f"{part} has {done} of {total} bytes. Run again, or delete it if it is too big.")
    part.replace(path)


def read_labels(tar, members):
    """Read the three label files and return {path in the archive: table row}."""
    rows, seen, waiting = {}, {}, set(LABEL_FILES)
    for member in members:
        if member.name not in waiting:
            continue
        waiting.remove(member.name)
        split = LABEL_FILES[member.name]
        text = tar.extractfile(member).read().decode("utf-8")
        for line in csv.DictReader(text.splitlines()):
            url, labels = line["url"], {label: line[label] for label in LABELS}
            if seen.setdefault(url, (split, labels)) != (split, labels):
                raise SystemExit(f"{url} is repeated with different labels or splits")
            group = "" if needs_date(url) else group_of(url, None)
            if group is not None:
                rows[line["local_path"]] = dict.fromkeys(COLUMNS, "") | labels | {
                    "url": url, "split": split, "group": group}
        if not waiting:
            return rows
    raise SystemExit(f"the archive has no {', '.join(sorted(waiting))}")


def date_taken(image):
    try:
        return datetime.strptime(image.getexif().get_ifd(EXIF_IFD)[DATE_TAKEN], "%Y:%m:%d %H:%M:%S").date()
    except (KeyError, ValueError):
        return None


def save_copy(image, path, max_side):
    """Save an upright copy that keeps only GPS and photo credit from the metadata."""
    old, new = image.getexif(), Image.Exif()
    for tag in CREDIT_TAGS:
        if tag in old:
            new[tag] = old[tag]
    if gps := old.get_ifd(GPS_IFD):
        new.get_ifd(GPS_IFD).update(gps)
    ImageOps.exif_transpose(image, in_place=True)
    image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    # Pillow copies the source's JPEG comment unless told otherwise.
    image.save(path, "JPEG", quality=85, exif=new, comment=b"")


def check(rows, photos_dir, expected=None):
    """Stop if a photo is missing or repeated, a disaster leaks, or a count is wrong."""
    missing = [r["url"] for r in rows if not (r["photo"] and (photos_dir / r["photo"]).is_file())]
    if missing:
        raise SystemExit(f"{len(missing)} photos are missing, for example {missing[0]}")
    url, count = Counter(r["url"] for r in rows).most_common(1)[0]
    if count > 1:
        raise SystemExit(f"repeated URL: {url}")
    place = {}
    for r in rows:
        if place.setdefault(r["group"], (r["split"], r["fold"])) != (r["split"], r["fold"]):
            raise SystemExit(f"{r['group']} is in more than one fold or split")
    found = Counter(r["split"] for r in rows)
    for split, count in (expected or {}).items():
        if found[split] != count:
            raise SystemExit(f"expected {count} {split} photos, found {found[split]}")


def add_folds(rows):
    dev = [r for r in rows if r["split"] == "dev"]
    photos = Counter(r["group"] for r in dev)
    serious = Counter(r["group"] for r in dev if is_serious(r))
    fold_of = assign_folds(photos, serious)
    for r in dev:
        r["fold"] = fold_of[r["group"]]


def is_serious(row):
    return any(row[label] == "1" for label in SERIOUS)


def prepare(archive, out, max_side, expected=None):
    """Write out/photos/ and then out/photos.csv. Return the table rows."""
    photos_dir, table = out / "photos", out / "photos.csv"
    photos_dir.mkdir(parents=True, exist_ok=True)
    table.unlink(missing_ok=True)  # the photos are about to change, so the old table is no longer true
    saved = 0
    try:
        with tarfile.open(archive, "r|gz") as tar:
            members = iter(tar)
            by_path = read_labels(tar, members)
            for member in members:
                row = by_path.get(member.name)
                if row is None or not member.isfile():
                    continue
                image = Image.open(io.BytesIO(tar.extractfile(member).read()))
                if needs_date(row["url"]):
                    row["group"] = group_of(row["url"], date_taken(image))
                row |= location(image) or {}
                name = hashlib.sha256(row["url"].encode()).hexdigest()[:16] + ".jpg"
                save_copy(image, photos_dir / name, max_side)
                row["photo"] = name
                saved += 1
                if saved % 1000 == 0:
                    print(f"{saved} of {len(by_path)} photos", flush=True)
    except tarfile.ReadError as error:
        raise SystemExit(f"{archive} is incomplete or damaged ({error}). Delete it and run again.")

    rows = sorted(by_path.values(), key=lambda r: (r["split"], r["url"]))
    add_folds(rows)
    check(rows, photos_dir, expected)
    unfinished = table.with_suffix(".tmp")
    with unfinished.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    unfinished.replace(table)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/raw/ladi_v2_resized.tar.gz"))
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--max-side", type=int, default=768)
    args = parser.parse_args(argv)
    if not args.archive.exists():
        download(ARCHIVE_URL, args.archive)
    rows = prepare(args.archive, args.out, args.max_side, OFFICIAL_COUNTS)
    photos = Counter((r["split"], r["fold"]) for r in rows)
    serious = Counter((r["split"], r["fold"]) for r in rows if is_serious(r))
    for split, fold in sorted(photos, key=str):
        print(f"{split} {fold}: {photos[split, fold]} photos, {serious[split, fold]} serious")


if __name__ == "__main__":
    main()
