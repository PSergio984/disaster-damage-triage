import csv
import io
import tarfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from PIL import Image

import prepare_data
from damage.labels import LABELS
from prepare_data import check, download, main, prepare, save_copy

BASE = "https://fema-cap-imagery.s3.amazonaws.com/Images/"


def row(photo, split="dev", group="ida_2021", fold=1):
    return {"photo": photo, "url": BASE + photo, "split": split, "group": group, "fold": fold}


@pytest.fixture
def photos_dir(tmp_path):
    for name in ("a.jpg", "b.jpg", "c.jpg"):
        (tmp_path / name).touch()
    return tmp_path


def good_rows():
    return [row("a.jpg"), row("b.jpg", group="9073", fold=2), row("c.jpg", "test", "VT_2023", "")]


def test_good_rows_pass(photos_dir):
    check(good_rows(), photos_dir, {"dev": 2, "test": 1})


def test_wrong_count_stops(photos_dir):
    with pytest.raises(SystemExit, match="expected 3 dev photos, found 2"):
        check(good_rows(), photos_dir, {"dev": 3, "test": 1})


def test_repeated_url_stops(photos_dir):
    rows = good_rows()
    rows[1]["url"] = rows[0]["url"]
    with pytest.raises(SystemExit, match="repeated URL.*a.jpg"):
        check(rows, photos_dir)


def test_group_in_two_folds_stops(photos_dir):
    rows = good_rows()
    rows[1]["group"] = "ida_2021"
    with pytest.raises(SystemExit, match="ida_2021 is in more than one fold or split"):
        check(rows, photos_dir)


def test_group_in_both_splits_stops(photos_dir):
    rows = good_rows()
    rows[2]["group"] = "9073"
    with pytest.raises(SystemExit, match="9073 is in more than one fold or split"):
        check(rows, photos_dir)


def test_row_without_a_photo_file_stops(photos_dir):
    (photos_dir / "b.jpg").unlink()
    with pytest.raises(SystemExit, match="1 photos are missing.*b.jpg"):
        check(good_rows(), photos_dir)


def test_row_never_found_in_the_archive_stops(photos_dir):
    rows = good_rows()
    rows[0]["photo"] = ""
    with pytest.raises(SystemExit, match="1 photos are missing.*a.jpg"):
        check(rows, photos_dir)


def jpeg(size=(60, 40), image=None, **save):
    buffer = io.BytesIO()
    (image or Image.new("RGB", size, (200, 100, 50))).save(buffer, "JPEG", **save)
    return buffer.getvalue()


def copy_of(data, path, max_side=768):
    save_copy(Image.open(io.BytesIO(data)), path, max_side)
    return Image.open(path)


@pytest.mark.parametrize("before, after", [
    ((1800, 1200), (768, 512)),
    ((1200, 1800), (512, 768)),
    ((600, 400), (600, 400)),  # never enlarged
])
def test_copy_size(tmp_path, before, after):
    assert copy_of(jpeg(before), tmp_path / "a.jpg").size == after


def test_copy_keeps_only_gps_and_credit(tmp_path):
    exif = Image.Exif()
    exif[0x010F] = "NIKON"
    exif[0x8298] = "Civil Air Patrol"
    exif[0x013B] = "A. Photographer"
    exif.get_ifd(0x8769)[0x9003] = "2021:09:07 10:00:00"
    gps = {1: "N", 2: (29.0, 30.0, 0.0), 3: "W", 4: (90.0, 15.0, 0.0), 6: 300.0}
    exif.get_ifd(0x8825).update(gps)
    copy = copy_of(jpeg(exif=exif, comment=b"private note"), tmp_path / "a.jpg")
    kept = copy.getexif()
    assert dict(kept.get_ifd(0x8825)) == gps
    assert {tag: value for tag, value in kept.items() if tag != 0x8825} == {
        0x8298: "Civil Air Patrol", 0x013B: "A. Photographer"}
    assert "comment" not in copy.info


def test_rotated_photo_is_turned_upright(tmp_path):
    image = Image.new("RGB", (60, 40), (0, 0, 0))
    image.paste((255, 255, 255), (0, 0, 30, 40))  # left half white
    exif = Image.Exif()
    exif[0x0112] = 6  # needs a quarter turn clockwise, which puts the left half on top
    copy = copy_of(jpeg(image=image, exif=exif), tmp_path / "a.jpg")
    assert copy.size == (40, 60)
    assert copy.getpixel((20, 5))[0] > 245
    assert copy.getpixel((20, 55))[0] < 10
    assert 0x0112 not in copy.getexif()


def photo(colour, taken=None, gps=False):
    exif = Image.Exif()
    if taken:
        exif.get_ifd(0x8769)[0x9003] = taken
    if gps:
        exif.get_ifd(0x8825).update({1: "N", 2: (27.0, 30.0, 36.0), 3: "W", 4: (81.0, 26.0, 45.6)})
    return jpeg(image=Image.new("RGB", (60, 40), colour), exif=exif)


def label_file(*lines):
    """Each line is (path after /Images/, positive labels)."""
    text = io.StringIO()
    writer = csv.writer(text)
    writer.writerow(["url", "local_path", *LABELS])
    for path, positive in lines:
        writer.writerow([BASE + path, "v2/images_resized/" + path, *(int(l in positive) for l in LABELS)])
    return text.getvalue().encode()


def archive_of(path, members):
    with tarfile.open(path, "w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            if data is None:
                info.type, info.linkname = tarfile.SYMTYPE, "elsewhere.jpg"
            else:
                info.size = len(data)
            tar.addfile(info, io.BytesIO(data or b""))
    return path


def members(**changes):
    found = {
        "train": label_file(
            ("9213/1/red.jpg", ["roads_damage", "roads_any"]),
            ("CAP_-_Testing/1/green.jpg", []),
            ("5/1/training.jpg", []),
            ("9073/../../../blue.jpg", ["trees_any"]),
        ),
        "val": label_file(("9213/1/white.jpg", [])),
        "test": label_file(("VT_2023/1/black.jpg", []), ("VT_2023/1/black.jpg", [])),
        "train_full": label_file(("9213/1/extra.jpg", [])),
        **changes,
    }
    images = {
        "9213/1/red.jpg": photo((255, 0, 0), gps=True),
        "CAP_-_Testing/1/green.jpg": photo((0, 255, 0), taken="2021:09:07 10:00:00"),
        "5/1/training.jpg": photo((9, 9, 9)),
        "9073/../../../blue.jpg": photo((0, 0, 255)),
        "9213/1/white.jpg": photo((255, 255, 255)),
        "VT_2023/1/black.jpg": photo((0, 0, 0)),
        "9213/1/extra.jpg": photo((9, 9, 9)),
    }
    return {f"v2/ladi_v2a_labels_{name}_resized.csv": data for name, data in found.items()} | {
        "v2/images_resized/" + path: data for path, data in images.items()}


@pytest.fixture
def out(tmp_path):
    return tmp_path / "deep" / "er" / "data"


def test_archive_becomes_photos_and_a_table(tmp_path, out):
    archive = archive_of(tmp_path / "a.tar.gz", members())
    prepare(archive, out, 768, {"dev": 4, "test": 1})
    text = (out / "photos.csv").read_text(encoding="utf-8")
    assert text.splitlines()[0] == (
        "photo,url,split,group,fold,lat,lon,bridges_any,buildings_any,"
        "buildings_affected_or_greater,buildings_minor_or_greater,debris_any,flooding_any,"
        "flooding_structures,roads_any,roads_damage,trees_any,trees_damage,water_any")
    rows = list(csv.reader(text.splitlines()[1:]))
    assert [r[1:] for r in rows] == [
        [BASE + "9073/../../../blue.jpg", "dev", "9073", "2", "", "", *"000000000100"],
        [BASE + "9213/1/red.jpg", "dev", "ida_2021", "1", "27.51", "-81.446", *"000000011000"],
        [BASE + "9213/1/white.jpg", "dev", "ida_2021", "1", "", "", *"000000000000"],
        [BASE + "CAP_-_Testing/1/green.jpg", "dev", "ida_2021", "1", "", "", *"000000000000"],
        [BASE + "VT_2023/1/black.jpg", "test", "VT_2023", "", "", "", *"000000000000"],
    ]
    # Every table row points at its own picture.
    for r, colour in zip(rows, [(0, 0, 255), (255, 0, 0), (255, 255, 255), (0, 255, 0), (0, 0, 0)]):
        pixel = Image.open(out / "photos" / r[0]).getpixel((30, 20))
        assert all(abs(a - b) < 5 for a, b in zip(pixel, colour))
    # Nothing else was written, inside or outside the output folder.
    written = {p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file()}
    assert written == {"a.tar.gz", "deep/er/data/photos.csv"} | {
        f"deep/er/data/photos/{r[0]}" for r in rows}


@pytest.mark.parametrize("changes", [
    {"test": label_file(("VT_2023/1/black.jpg", []), ("VT_2023/1/black.jpg", ["roads_any"]))},
    {"test": label_file(("9213/1/white.jpg", []))},  # same labels, but also in dev
])
def test_repeats_that_disagree_stop(tmp_path, out, changes):
    archive = archive_of(tmp_path / "a.tar.gz", members(**changes))
    with pytest.raises(SystemExit, match="different labels or splits"):
        prepare(archive, out, 768)


def test_link_is_not_a_photo(tmp_path, out):
    archive = archive_of(tmp_path / "a.tar.gz",
                         members() | {"v2/images_resized/9213/1/white.jpg": None})
    with pytest.raises(SystemExit, match="1 photos are missing.*white.jpg"):
        prepare(archive, out, 768)


def test_missing_label_file_stops(tmp_path, out):
    some = members()
    del some["v2/ladi_v2a_labels_val_resized.csv"]
    with pytest.raises(SystemExit, match="ladi_v2a_labels_val_resized.csv"):
        prepare(archive_of(tmp_path / "a.tar.gz", some), out, 768)


def test_interrupted_run_leaves_no_table(tmp_path, out):
    archive = archive_of(tmp_path / "a.tar.gz", members())
    archive.write_bytes(archive.read_bytes()[:-600])
    out.mkdir(parents=True)
    (out / "photos.csv").write_text("from an earlier run")
    with pytest.raises(SystemExit, match="incomplete or damaged"):
        prepare(archive, out, 768)
    assert not (out / "photos.csv").exists()


@pytest.fixture
def server():
    """Serves server.data with byte ranges, like S3."""
    class Handler(BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(self.server.data)))
            self.end_headers()

        def do_GET(self):
            start = int(self.headers["Range"].removeprefix("bytes=").rstrip("-"))
            self.server.starts.append(start)
            self.send_response(206)
            self.end_headers()
            self.wfile.write(self.server.data[start:start + self.server.most])

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.data, server.starts, server.most = b"0123456789", [], 1_000_000
    server.url = f"http://127.0.0.1:{server.server_port}/a.tar.gz"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def test_download_continues_where_it_stopped(tmp_path, server):
    path = tmp_path / "raw" / "a.tar.gz"
    server.most = 4
    with pytest.raises(SystemExit, match="4 of 10 bytes"):
        download(server.url, path)
    assert not path.exists()
    server.most = 100
    download(server.url, path)
    assert path.read_bytes() == b"0123456789"
    assert server.starts == [0, 4]


def test_command_downloads_a_missing_archive_and_checks_official_counts(tmp_path, out, server, monkeypatch):
    server.data = archive_of(tmp_path / "source.tar.gz", members()).read_bytes()
    monkeypatch.setattr(prepare_data, "ARCHIVE_URL", server.url)
    with pytest.raises(SystemExit, match="expected 8882 dev photos, found 4"):
        main(["--archive", str(tmp_path / "a.tar.gz"), "--out", str(out)])
    assert (tmp_path / "a.tar.gz").read_bytes() == server.data
    assert not (out / "photos.csv").exists()
