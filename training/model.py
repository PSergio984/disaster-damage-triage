"""The network, one epoch of training, and prediction."""

from concurrent.futures import ThreadPoolExecutor
from itertools import islice

import numpy as np
import timm
import torch
from torch import nn

from damage.labels import LABELS

# Name: timm weights, and photos per step that fit on a 12 GB GPU at 672x448
MODELS = {
    "efficientnet_b0": ("efficientnet_b0.ra4_e3600_r224_in1k", 16),
    "bit_50": ("resnetv2_50x1_bit.goog_in21k_ft_in1k", 8),
    "convnext_tiny": ("convnext_tiny.in12k_ft_in1k_384", 8),
}
BATCH = 32  # photos per weight update, whatever the GPU holds at once
READERS = 4  # threads reading ahead, so the GPU does not wait for the disk
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class PhotoModel(nn.Module):
    """Takes uint8 photos (batch, height, width, RGB) and returns one logit per label."""

    def __init__(self, name, hidden=0, dropout=0.0):
        super().__init__()
        self.backbone = timm.create_model(MODELS[name][0], pretrained=True, num_classes=0)
        config = self.backbone.pretrained_cfg
        self.register_buffer("mean", torch.tensor(config["mean"]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(config["std"]).view(1, 3, 1, 1))
        units = self.backbone.num_features
        extra = [nn.Linear(units, hidden), nn.ReLU()] if hidden else []
        self.head = nn.Sequential(*extra, nn.Dropout(dropout), nn.Linear(hidden or units, len(LABELS)))

    def forward(self, photo):
        return self.head(self.features(photo))

    def features(self, photo):
        # Without contiguous(), batch normalisation made training 7 times slower on the GPU
        photo = photo.permute(0, 3, 1, 2).contiguous().float() / 255
        if self.training:
            photo = augment(photo)
        return self.backbone(self.normalised(photo))

    def normalised(self, photo):
        return (photo - self.mean) / self.std


def augment(photo):
    """Flip half of the photos and change brightness and contrast by up to 20%."""

    def per_photo(low, high):
        return torch.empty(len(photo), 1, 1, 1, device=photo.device).uniform_(low, high)

    photo = torch.where(per_photo(0, 1) < 0.5, photo.flip(3), photo)
    photo = photo * per_photo(0.8, 1.2)
    average = photo.mean(dim=(1, 2, 3), keepdim=True)
    return (average + (photo - average) * per_photo(0.8, 1.2)).clamp(0, 1)


class Trainer:
    def __init__(self, model, lr, micro_batch, seed):
        self.model = model.to(DEVICE)
        self.micro_batch = micro_batch
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr)
        self.scaler = torch.amp.GradScaler(DEVICE, enabled=DEVICE == "cuda")
        self.rng = np.random.default_rng(seed)

    def epoch(self, pixels, targets, rows):
        """Train once on the given rows, in random order, and return the mean loss."""
        self.model.train()
        total = 0
        batches = list(_chunks(self.rng.permutation(rows), BATCH))
        photos = _read_ahead(
            pixels, (part for batch in batches for part in _chunks(batch, self.micro_batch))
        )
        for batch in batches:
            for part in _chunks(batch, self.micro_batch):
                wanted = torch.from_numpy(targets[part]).to(DEVICE)
                with torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"):
                    logits = self.model(next(photos))
                    loss = nn.functional.binary_cross_entropy_with_logits(logits, wanted)
                # Each part counts by its size, so the sum is the loss of the whole batch
                self.scaler.scale(loss * len(part) / len(batch)).backward()
                total += loss.detach() * len(part)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad()
        return float(total) / len(rows)


@torch.inference_mode()
def predict(model, pixels, rows):
    """Return the model's outputs for the given rows as one array.

    This runs in full precision, like the exported model. In half precision, nearly
    black photos overflowed and got no score.
    """
    model.to(DEVICE).eval()
    photos = _read_ahead(pixels, _chunks(rows, BATCH))
    return np.concatenate([model(part).cpu().numpy() for part in photos])


def _read_ahead(pixels, parts):
    """Yield the photos of each part, in order, on the GPU."""
    with ThreadPoolExecutor(READERS) as pool:
        waiting = [pool.submit(pixels.__getitem__, part) for part in islice(parts, READERS)]
        while waiting:
            photos = waiting.pop(0).result()
            waiting += [pool.submit(pixels.__getitem__, part) for part in islice(parts, 1)]
            yield torch.from_numpy(photos).to(DEVICE)


def _chunks(rows, size):
    return (rows[start : start + size] for start in range(0, len(rows), size))
