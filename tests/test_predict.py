import asyncio
import io
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from predict import app

# Always answers with the probabilities below. Input is 6 wide and 4 high.
MODEL = Path(__file__).parent / "fixtures" / "fixed_model.onnx"
TOO_BIG = {"detail": "Photos can be up to 20 MB and 50 megapixels."}
DAMAGED = {"detail": "This JPEG is damaged."}
NOT_JPEG = {"detail": "This file is not a JPEG."}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(MODEL))
    with TestClient(app) as client:
        yield client


def encoded(image, kind="JPEG", **save):
    buffer = io.BytesIO()
    image.save(buffer, kind, **save)
    return buffer.getvalue()


def jpeg(**save):
    return encoded(Image.new("RGB", (60, 40), (200, 100, 50)), **save)


def jpeg_claiming(width, height):
    """A small JPEG whose header says it is width x height."""
    photo = jpeg()
    frame = photo.index(b"\xff\xc0")
    return photo[: frame + 5] + height.to_bytes(2) + width.to_bytes(2) + photo[frame + 9 :]


def post(client, photo, name="photo.jpg"):
    return client.post("/predict", files={"file": (name, photo)})


def test_good_photo(client):
    exif = Image.Exif()
    exif.get_ifd(0x8825).update({1: "N", 2: (27.0, 30.0, 36.0), 3: "W", 4: (81.0, 26.0, 45.6)})
    response = post(client, jpeg(exif=exif))
    assert response.status_code == 200
    answer = response.json()
    assert answer.pop("labels") == pytest.approx(
        {
            "bridges_any": 0.01,
            "buildings_any": 0.95,
            "buildings_affected_or_greater": 0.5,
            "buildings_minor_or_greater": 0.25,
            "debris_any": 0.1,
            "flooding_any": 0.9,
            "flooding_structures": 0.75,
            "roads_any": 0.99,
            "roads_damage": 0.4,
            "trees_any": 0.97,
            "trees_damage": 0.2,
            "water_any": 0.98,
        }
    )
    assert answer == {
        "score": 0.75,
        "top_reason": "flooding_structures",
        "location": {"lat": 27.51, "lon": -81.446},
        "model_version": "fixed-1",
    }


def test_photo_without_gps_has_null_location(client):
    answer = post(client, jpeg()).json()
    assert answer["location"] is None


def test_no_file(client):
    missing = {"detail": "Send one JPEG in the form field 'file'."}
    for response in (
        client.post("/predict"),
        client.post("/predict", files={"photo": ("photo.jpg", jpeg())}),
        client.post("/predict", data={"file": "text"}),
    ):
        assert (response.status_code, response.json()) == (422, missing)


def test_png_renamed_to_jpg(client):
    response = post(client, encoded(Image.new("RGB", (60, 40)), "PNG"), "photo.jpg")
    assert (response.status_code, response.json()) == (415, NOT_JPEG)


def test_empty_file(client):
    response = post(client, b"")
    assert (response.status_code, response.json()) == (415, NOT_JPEG)


def test_jpeg_with_another_name_is_accepted(client):
    assert post(client, jpeg(), "photo.png").status_code == 200


@pytest.mark.parametrize("kept", [10, 0.5, 0.9], ids=["ten bytes", "half", "most"])
def test_truncated_jpeg(client, kept):
    photo = encoded(Image.effect_noise((600, 400), 80))
    response = post(client, photo[: kept if kept == 10 else int(len(photo) * kept)])
    assert (response.status_code, response.json()) == (400, DAMAGED)


def test_damaged_photo_details(client):
    exif = Image.Exif()
    exif[0x010E] = "roof"  # description
    exif[0x0112] = 6
    # Text under a tag that must hold a number makes Pillow raise struct.error.
    photo = jpeg(exif=exif).replace(b"\x01\x0e", b"\x01\x00", 1)
    response = post(client, photo)
    assert (response.status_code, response.json()) == (400, DAMAGED)


def test_photo_of_20_mb_is_accepted_and_one_byte_more_is_not(client):
    photo = jpeg()
    photo += bytes(20_971_520 - len(photo))  # JPEG readers ignore bytes after the end
    assert post(client, photo).status_code == 200
    response = post(client, photo + b"\0")
    assert (response.status_code, response.json()) == (413, TOO_BIG)


def post_in_parts(headers, parts):
    """Call the app as a server would. Return the status, the answer and the parts read."""
    parts, read, sent = iter(parts), [], []

    async def receive():
        read.append(next(parts))
        return {"type": "http.request", "body": read[-1], "more_body": True}

    async def send(message):
        sent.append(message)

    headers = [(b"content-type", b"multipart/form-data; boundary=b"), *headers]
    scope = {"type": "http", "method": "POST", "path": "/predict", "query_string": b"", "headers": headers}
    asyncio.run(app(scope, receive, send))
    return sent[0]["status"], json.loads(sent[1]["body"]), len(read)


def test_large_content_length_is_refused_before_the_body_is_read():
    status, answer, read = post_in_parts([(b"content-length", b"30000000")], [b"x"] * 30)
    assert (status, answer) == (413, TOO_BIG)
    assert read == 0


@pytest.mark.parametrize("length", [[], [(b"content-length", b"100")]], ids=["missing", "wrong"])
def test_large_body_is_stopped_when_content_length_does_not_say_so(length):
    start = b'--b\r\nContent-Disposition: form-data; name="file"; filename="a.jpg"\r\n\r\n'
    status, answer, read = post_in_parts(length, [start] + [bytes(1_000_000)] * 40)
    assert (status, answer) == (413, TOO_BIG)
    assert read == 23  # the start and 22 parts: 20 MB plus the form allowance is 21,037,056 bytes


# Pillow itself warns above 89 megapixels and raises above 179.
@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("size", [(10_000, 5_001), (10_000, 10_000), (60_000, 60_000)])
def test_over_50_megapixels(client, size):
    response = post(client, jpeg_claiming(*size))
    assert (response.status_code, response.json()) == (413, TOO_BIG)


def test_exactly_50_megapixels_is_accepted(client):
    assert post(client, jpeg_claiming(10_000, 5_000)).status_code == 200


def test_health(client):
    response = client.get("/health")
    assert (response.status_code, response.json()) == (200, {"status": "ok"})


def test_photos_sent_together_run_one_at_a_time(client, monkeypatch):
    running = []
    most = []

    class SlowModel:
        def run(self, *_):
            running.append(1)
            most.append(len(running))
            time.sleep(0.1)
            running.pop()
            return [np.zeros((1, 12), np.float32)]

    monkeypatch.setattr(app.state, "model", SlowModel())
    with ThreadPoolExecutor(2) as pool:
        answers = list(pool.map(lambda photo: post(client, photo), [jpeg(), jpeg()]))
    assert [answer.status_code for answer in answers] == [200, 200]
    assert most == [1, 1]


def test_health_answers_while_a_photo_is_running(client, monkeypatch):
    started, release = threading.Event(), threading.Event()

    class StuckModel:
        def run(self, *_):
            started.set()
            release.wait(5)
            return [np.zeros((1, 12), np.float32)]

    monkeypatch.setattr(app.state, "model", StuckModel())
    with ThreadPoolExecutor(1) as pool:
        answer = pool.submit(post, client, jpeg())
        assert started.wait(5)
        assert client.get("/health").status_code == 200
        assert not answer.done()
        release.set()
        assert answer.result().status_code == 200


def test_missing_model_stops_startup(monkeypatch):
    monkeypatch.setenv("MODEL_PATH", "nowhere/model.onnx")
    message = re.escape("No model file at nowhere/model.onnx. Set MODEL_PATH to an ONNX file.")
    with pytest.raises(FileNotFoundError, match=message), TestClient(app):
        pass


def test_page_and_its_files_are_served(client):
    page = client.get("/")
    assert page.status_code == 200
    assert "<title>Disaster damage triage</title>" in page.text
    paths = re.findall(r'(?:src|href)="(/static/[^"]+)"', page.text)
    assert paths == ["/static/page.css", "/static/page.js"]
    paths += ["/static/rank.js"] + [f"/static/samples/{number}.jpg" for number in range(1, 7)]
    assert [client.get(path).status_code for path in paths] == [200] * 9
