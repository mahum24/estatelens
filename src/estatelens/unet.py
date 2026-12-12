"""A small U-Net, trained on the same split, so the cheap method has something to beat.

Deliberately small. The question this project asks is whether a surveyor's
laptop needs a neural network at all, and that question is only answered
honestly if the network is one that could actually be run on it — not one that
needs a datacentre and would never be deployed.

Everything that could leak is closed: the split is by scene, the augmentation
is applied after the split, and the decision threshold is chosen on the
training images only.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .images import SIZE, Sample, load_image, load_mask
from .segment import FLAG_PIXELS, clean

#: Channels at the first level; every level below doubles it.
WIDTH = 12

#: Training settings. Small numbers, because this has to finish on four CPU
#: cores and because a model that needs more than this to beat a filter bank is
#: not the model to ship to a surveying practice.
EPOCHS = 30
BATCH = 8
LEARNING_RATE = 1.5e-3

#: Share of training scenes held back to decide when to stop.
VALIDATION_SHARE = 0.2


def available() -> bool:
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


def _build():
    import torch
    from torch import nn

    class Block(nn.Module):
        def __init__(self, inputs: int, outputs: int):
            super().__init__()
            self.body = nn.Sequential(
                nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
                nn.BatchNorm2d(outputs),
                nn.ReLU(inplace=True),
                nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
                nn.BatchNorm2d(outputs),
                nn.ReLU(inplace=True),
            )

        def forward(self, x):
            return self.body(x)

    class UNet(nn.Module):
        def __init__(self, width: int = WIDTH):
            super().__init__()
            self.down1 = Block(1, width)
            self.down2 = Block(width, width * 2)
            self.down3 = Block(width * 2, width * 4)
            self.bottom = Block(width * 4, width * 8)
            self.pool = nn.MaxPool2d(2)
            self.up3 = nn.ConvTranspose2d(width * 8, width * 4, 2, stride=2)
            self.merge3 = Block(width * 8, width * 4)
            self.up2 = nn.ConvTranspose2d(width * 4, width * 2, 2, stride=2)
            self.merge2 = Block(width * 4, width * 2)
            self.up1 = nn.ConvTranspose2d(width * 2, width, 2, stride=2)
            self.merge1 = Block(width * 2, width)
            self.head = nn.Conv2d(width, 1, 1)

        def forward(self, x):
            a = self.down1(x)
            b = self.down2(self.pool(a))
            c = self.down3(self.pool(b))
            d = self.bottom(self.pool(c))
            x = self.merge3(torch.cat([self.up3(d), c], dim=1))
            x = self.merge2(torch.cat([self.up2(x), b], dim=1))
            x = self.merge1(torch.cat([self.up1(x), a], dim=1))
            return self.head(x)

    return UNet()


def _stack(rows: list[Sample]) -> tuple[np.ndarray, np.ndarray]:
    images = np.stack([load_image(sample) for sample in rows])[:, None]
    masks = np.stack([load_mask(sample) for sample in rows]).astype(np.float32)[:, None]
    return images, masks


def _augment(images: np.ndarray, masks: np.ndarray, rng: np.random.Generator):
    """Flips and right-angle turns only.

    A crack looks like a crack upside down. It does not look like a crack
    stretched, so no scaling, and colour jitter would be meaningless on a
    greyscale surface where the defect *is* the darkness.
    """
    if rng.random() < 0.5:
        images, masks = images[..., ::-1], masks[..., ::-1]
    if rng.random() < 0.5:
        images, masks = images[..., ::-1, :], masks[..., ::-1, :]
    turns = int(rng.integers(0, 4))
    if turns:
        images = np.rot90(images, turns, axes=(-2, -1))
        masks = np.rot90(masks, turns, axes=(-2, -1))
    return np.ascontiguousarray(images), np.ascontiguousarray(masks)


@dataclass
class UNetSegmenter:
    name: str = "u-net"
    needs_runtime: bool = True
    threshold: float = 0.5
    epochs: int = EPOCHS
    seed: int = 0
    history: list[dict] = field(default_factory=list)
    _model: object = field(default=None, repr=False)

    def fit(self, train: list[Sample], progress=print) -> "UNetSegmenter":
        import torch
        from torch import nn

        torch.manual_seed(self.seed)
        torch.set_num_threads(max(1, (torch.get_num_threads() or 4)))
        rng = np.random.default_rng(self.seed)

        groups = sorted({sample.group for sample in train})
        order = rng.permutation(len(groups))
        held = {groups[i] for i in order[: max(1, int(len(groups) * VALIDATION_SHARE))]}
        fitting = [s for s in train if s.group not in held]
        watching = [s for s in train if s.group in held]

        x_fit, y_fit = _stack(fitting)
        x_watch, y_watch = _stack(watching)

        model = _build()
        optimiser = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
        bce = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([float(max((1 - y_fit.mean()) / max(y_fit.mean(), 1e-6), 1.0))])
        )

        best_state, best_loss = None, float("inf")
        started = time.perf_counter()
        for epoch in range(1, self.epochs + 1):
            model.train()
            shuffled = rng.permutation(len(x_fit))
            running = 0.0
            for start in range(0, len(shuffled), BATCH):
                batch = shuffled[start : start + BATCH]
                images, masks = _augment(x_fit[batch], y_fit[batch], rng)
                images_t = torch.from_numpy(images)
                masks_t = torch.from_numpy(masks)
                logits = model(images_t)
                probability = torch.sigmoid(logits)
                overlap = (probability * masks_t).sum()
                dice = 1.0 - (2 * overlap + 1.0) / (probability.sum() + masks_t.sum() + 1.0)
                loss = bce(logits, masks_t) + dice
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
                running += float(loss) * len(batch)

            model.eval()
            with torch.no_grad():
                watch_logits = model(torch.from_numpy(x_watch))
                watch_probability = torch.sigmoid(watch_logits)
                watch_masks = torch.from_numpy(y_watch)
                overlap = (watch_probability * watch_masks).sum()
                watch_loss = float(
                    bce(watch_logits, watch_masks)
                    + 1.0
                    - (2 * overlap + 1.0) / (watch_probability.sum() + watch_masks.sum() + 1.0)
                )
            self.history.append(
                {"epoch": epoch, "train": running / len(x_fit), "held": watch_loss}
            )
            if watch_loss < best_loss:
                best_loss = watch_loss
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            if epoch % 5 == 0 or epoch == self.epochs:
                progress(
                    f"    epoch {epoch}/{self.epochs} train {running / len(x_fit):.4f} "
                    f"held {watch_loss:.4f} ({time.perf_counter() - started:.0f}s)"
                )

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        self._model = model
        self._choose_threshold(fitting)
        return self

    def _choose_threshold(self, rows: list[Sample], candidates: int = 19) -> None:
        """On training images only, so the held-out score stays honest."""
        from .segment import _dice

        scores = [self.predict(sample) for sample in rows]
        truth = [load_mask(sample) for sample in rows]
        best, best_dice = 0.5, -1.0
        for value in np.linspace(0.05, 0.95, candidates):
            dice = float(
                np.mean([_dice(clean(s >= value), t) for s, t in zip(scores, truth)])
            )
            if dice > best_dice:
                best, best_dice = float(value), dice
        self.threshold = best

    def predict(self, sample: Sample) -> np.ndarray:
        import torch

        if self._model is None:
            raise RuntimeError("fit the model before predicting")
        image = load_image(sample)[None, None]
        with torch.no_grad():
            return torch.sigmoid(self._model(torch.from_numpy(image)))[0, 0].numpy()

    def binarise(self, score: np.ndarray) -> np.ndarray:
        return clean(score >= self.threshold)

    def parameters(self) -> int:
        if self._model is None:
            return 0
        return int(sum(p.numel() for p in self._model.parameters()))
