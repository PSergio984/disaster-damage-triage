import io

import numpy as np
import pytest
from PIL import Image

from damage.photo import fit, location


def reopened(image, **save):
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=95, **save)
    buffer.seek(0)
    return Image.open(buffer)


def with_gps(lat, lat_ref, lon, lon_ref):
    exif = Image.Exif()
    exif.get_ifd(0x8825).update({1: lat_ref, 2: lat, 3: lon_ref, 4: lon})
    return reopened(Image.new("RGB", (30, 20)), exif=exif)


def test_three_by_two_photo_fills_the_frame():
    pixels = fit(Image.new("RGB", (1800, 1200), (200, 100, 50)), 672, 448)
    assert pixels.shape == (448, 672, 3)
    assert pixels.dtype == np.uint8
    assert pixels[0, 0].tolist() == [200, 100, 50]
    assert pixels[447, 671].tolist() == [200, 100, 50]


def test_square_photo_is_padded_not_cropped():
    pixels = fit(Image.new("RGB", (1000, 1000), (255, 255, 255)), 672, 448)
    assert pixels[224, 111].tolist() == [0, 0, 0]
    assert pixels[224, 112].tolist() == [255, 255, 255]
    assert pixels[224, 559].tolist() == [255, 255, 255]
    assert pixels[224, 560].tolist() == [0, 0, 0]


def test_orientation_tag_is_applied():
    image = Image.new("RGB", (600, 400), (0, 0, 0))
    image.paste((255, 255, 255), (0, 0, 300, 400))  # left half white
    exif = Image.Exif()
    exif[0x0112] = 3  # taken upside down
    pixels = fit(reopened(image, exif=exif), 384, 256)
    assert pixels[128, 20].mean() < 10
    assert pixels[128, 360].mean() > 245


@pytest.mark.parametrize("mode", ["L", "CMYK"])
def test_other_colour_modes_become_rgb(mode):
    assert fit(reopened(Image.new(mode, (600, 400))), 384, 256).shape == (256, 384, 3)


def test_large_photo_is_shrunk_while_decoding():
    photo = reopened(Image.new("RGB", (6000, 4000)))
    fit(photo, 672, 448)
    assert photo.size == (1500, 1000)


def test_location_reads_hemispheres():
    photo = with_gps((27.0, 30.0, 36.0), "N", (81.0, 26.0, 45.6), "W")
    assert location(photo) == {"lat": 27.51, "lon": -81.446}


def test_location_south_and_east():
    photo = with_gps((14.0, 30.0, 0.0), "S", (121.0, 0.0, 0.0), "E")
    assert location(photo) == {"lat": -14.5, "lon": 121.0}


def test_no_location():
    assert location(reopened(Image.new("RGB", (30, 20)))) is None
    assert location(with_gps((0.0, 0.0, 0.0), "N", (0.0, 0.0, 0.0), "E")) is None
    assert location(with_gps((95.0, 0.0, 0.0), "N", (10.0, 0.0, 0.0), "E")) is None
