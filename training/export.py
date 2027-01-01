"""Turn a trained model into the single ONNX file the service loads."""

from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import torch

TOLERANCE = 0.001
CHECKED_PHOTOS = 16


def export(model, photos, version, path):
    """Write the model to path, but only when ONNX Runtime agrees with PyTorch.

    photos are prepared photos (photos, height, width, 3). They set the input size,
    and some of them are used for the check.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model = torch.nn.Sequential(model, torch.nn.Sigmoid()).cpu().eval()
    sample = photos[np.linspace(0, len(photos) - 1, CHECKED_PHOTOS, dtype=int)]
    unfinished = path.with_suffix(".part")
    try:
        torch.onnx.export(
            model,
            (torch.from_numpy(sample[:1]),),
            unfinished,
            input_names=["photo"],
            output_names=["probabilities"],
            dynamo=True,
            external_data=False,
            verbose=False,
        )
        proto = onnx.load(unfinished)
        onnx.helper.set_model_props(proto, {"model_version": version})
        onnx.save(proto, unfinished)
        difference = _largest_difference(model, unfinished, sample)
        if not difference <= TOLERANCE:
            raise ValueError(f"the ONNX model differs from PyTorch by {difference:.4f}")
        unfinished.replace(path)
    finally:
        unfinished.unlink(missing_ok=True)
    print(f"{path}: {version}, largest difference from PyTorch {difference:.1e}")


def open_model(path):
    """Load an ONNX model the way the service does, without a memory arena."""
    options = onnxruntime.SessionOptions()
    options.enable_cpu_mem_arena = False
    return onnxruntime.InferenceSession(path, options, providers=["CPUExecutionProvider"])


def run_model(session, photos):
    """Return the probabilities for prepared photos, one photo at a time."""
    return np.concatenate([session.run(None, {"photo": photo[None]})[0] for photo in photos])


def _largest_difference(model, path, photos):
    with torch.inference_mode():
        expected = torch.cat([model(torch.from_numpy(photo[None])) for photo in photos]).numpy()
    return np.abs(run_model(open_model(path), photos) - expected).max()
