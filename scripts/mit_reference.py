"""Run MIT's reference classifier on the test photos, for comparison.

Transformers is needed only here, so this runs in an environment of its own:

    uv run --isolated --no-project --with transformers==5.27.1 --with torch==2.16.0 \\
        --with pillow==13.0.0 --with pandas==3.1.2 \\
        python -m scripts.mit_reference --score-test-set

Adding Transformers on top of the project's environment does not work on Windows:
PyTorch then cannot find its GPU libraries.

Never use the version without "-reference": it was trained on the test photos.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
from PIL import Image, ImageOps

from damage.labels import LABELS
from training.data import read_photos

MODEL = "MITLL/LADI-v2-classifier-small-reference"
REVISION = "6ba5a0300601284bc6b69dddb46c8991a8ac196c"


def classify(files):
    """Return MIT's probabilities in our label order, with MIT's own preprocessing."""
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    # Short side to 448, centre square, as in the settings published with the model.
    # Pillow does the resizing, as it did in the Transformers version MIT used.
    processor = AutoImageProcessor.from_pretrained(MODEL, revision=REVISION, backend="pil")
    model = AutoModelForImageClassification.from_pretrained(MODEL, revision=REVISION).eval()
    rows = []
    for file in files:
        with Image.open(file) as image:
            photo = ImageOps.exif_transpose(image).convert("RGB")
        with torch.inference_mode():
            logits = model(**processor(photo, return_tensors="pt")).logits
        rows.append(in_our_order(torch.sigmoid(logits).numpy(), model.config.label2id)[0])
    return rows


def in_our_order(probabilities, label2id):
    return probabilities[:, [label2id[label] for label in LABELS]]


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--score-test-set", action="store_true", help="confirm that you mean it")
    args = parser.parse_args(arguments)
    if not args.score_test_set:
        sys.exit("The test photos are scored once, at the end. Add --score-test-set to do it.")
    photos = read_photos(args.data, "test").photo
    table = pd.DataFrame(classify([args.data / "photos" / name for name in photos]), columns=LABELS)
    table.insert(0, "photo", photos)
    path = args.data / "mit_test_scores.csv"
    table.to_csv(path, index=False)
    print(f"Saved {len(table)} rows to {path}")


if __name__ == "__main__":
    main()
