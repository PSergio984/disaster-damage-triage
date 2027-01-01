"""Turn a photo into model input, the same way for training and for the service."""

import numpy as np
from PIL import Image, ImageOps

GPS_IFD = 0x8825


def fit(image, width, height):
    """Shrink the whole photo into width x height RGB pixels, padding with black."""
    # Decoding a large JPEG at full size would use most of the free host's memory.
    image.draft("RGB", (width * 2, height * 2))
    image.load()
    ImageOps.exif_transpose(image, in_place=True)
    if image.mode != "RGB":
        image = image.convert("RGB")
    return np.asarray(ImageOps.pad(image, (width, height), Image.Resampling.BICUBIC))


def location(image):
    """Return where the aircraft was, or None when the GPS data is missing or wrong."""
    gps = image.getexif().get_ifd(GPS_IFD)
    try:
        lat = _degrees(gps[2], gps[1] == "S")
        lon = _degrees(gps[4], gps[3] == "W")
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
    if (lat, lon) == (0, 0) or not (abs(lat) <= 90 and abs(lon) <= 180):
        return None
    return {"lat": lat, "lon": lon}


def _degrees(parts, negative):
    degrees, minutes, seconds = (float(part) for part in parts)
    value = round(degrees + minutes / 60 + seconds / 3600, 6)
    return -value if negative else value
