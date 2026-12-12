"""Two ways to find a defect in a photograph, and the same evaluation for both.

The cheap one is a filter bank with no training and no neural network runtime:
flatten the lighting, pick out thin dark structures with a morphological
black-hat, measure how ridge-like each pixel is from the image Hessian, and
threshold. The only thing fitted is the threshold, and that is fitted on the
training split.

The expensive one is a small U-Net trained on the same split.

Both are scored the same way: pixel overlap, and whether the photograph gets
flagged at all. The second matters more for a surveyor than the first — the
product of this work is a shortlist of places to look, not a pixel map.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage

from .images import SIZE, Sample, load_image, load_mask

#: Scales, in pixels, at which a crack is looked for. A hairline crack and a
#: spalled patch are both defects and are not the same width.
SCALES = (1.0, 2.0, 4.0)

#: Structuring element for the black-hat, in pixels. Larger than the widest
#: crack of interest, so the opening removes the crack and leaves the surface.
BLACKHAT_RADIUS = 7

#: Connected regions smaller than this are dropped as speckle.
MIN_REGION_PIXELS = 12


def _flatten(image: np.ndarray, sigma: float = 12.0) -> np.ndarray:
    """Remove slow lighting variation, which otherwise dominates any threshold."""
    background = ndimage.gaussian_filter(image, sigma)
    return image - background


def _blackhat(image: np.ndarray, radius: int = BLACKHAT_RADIUS) -> np.ndarray:
    """How much darker a pixel is than the surface it sits in."""
    size = 2 * radius + 1
    closed = ndimage.grey_closing(image, size=(size, size))
    return closed - image


def _ridge(image: np.ndarray, scale: float) -> np.ndarray:
    """Hessian ridge response: large where the surface dips in one direction only.

    This is what separates a crack from a shadow. A shadow is dark across a
    patch; a crack is dark along a line, so the Hessian has one large
    eigenvalue and one near zero.

    Both eigenvalues are needed to say that, and an earlier version of this
    function returned only the larger one — which is just edge strength, and
    fires along the whole boundary of a dark patch as readily as along a
    crack. The anisotropy factor below is what the docstring was always
    claiming: full response when the smaller eigenvalue vanishes, falling to
    nothing when the two are equal, which is a blob.
    """
    # The Hessian is taken at the scale directly. Smoothing first and then
    # asking for a second derivative at sigma zero, which is what this did at
    # first, is not a derivative operator at all: scipy builds a degenerate
    # kernel whose weights do not sum to zero, so it returns a large response
    # on a perfectly flat surface.
    xx = ndimage.gaussian_filter(image, scale, order=(2, 0))
    yy = ndimage.gaussian_filter(image, scale, order=(0, 2))
    xy = ndimage.gaussian_filter(image, scale, order=(1, 1))
    trace = xx + yy
    difference = np.sqrt(np.maximum((xx - yy) ** 2 + 4 * xy**2, 0.0))
    larger = 0.5 * (trace + difference)
    smaller = 0.5 * (trace - difference)

    strength = np.maximum(larger, 0.0)
    anisotropy = 1.0 - np.abs(smaller) / (np.abs(larger) + 1e-6)
    return strength * np.clip(anisotropy, 0.0, 1.0) * scale**2


def classical_score(image: np.ndarray) -> np.ndarray:
    """A defect score per pixel, in 0-1, with nothing learned."""
    flat = _flatten(image)
    response = _blackhat(flat)
    # The ridge filter is fed the flattened image as it stands, not its
    # negative. A crack is a dark valley, and a valley is exactly where the
    # second derivative across it is large and positive — which is the
    # eigenvalue this filter keeps. Inverting first turns the crack into a
    # bright ridge whose centre has no positive curvature at all, so the
    # response moves off the crack and onto its two flanks.
    ridges = np.maximum.reduce([_ridge(flat, scale) for scale in SCALES])

    combined = response * (1.0 + ridges)
    spread = combined.max() - combined.min()
    if spread <= 0:
        return np.zeros_like(combined)
    return (combined - combined.min()) / spread


def clean(mask: np.ndarray, minimum: int = MIN_REGION_PIXELS) -> np.ndarray:
    """Drop regions too small to be worth a surveyor walking over to."""
    labelled, count = ndimage.label(mask)
    if count == 0:
        return mask
    sizes = ndimage.sum_labels(mask, labelled, index=np.arange(1, count + 1))
    keep = np.flatnonzero(sizes >= minimum) + 1
    return np.isin(labelled, keep)


@dataclass
class Classical:
    """The filter bank, with one number fitted: where to cut the score."""

    threshold: float = 0.5
    name: str = "filter bank"
    needs_runtime: bool = False

    def fit(self, train: list[Sample], candidates: int = 25) -> "Classical":
        """Pick the threshold that maximises Dice on the training split."""
        scores = [classical_score(load_image(sample)) for sample in train]
        truth = [load_mask(sample) for sample in train]
        grid = np.linspace(0.02, 0.6, candidates)
        best, best_dice = grid[0], -1.0
        for value in grid:
            dice = float(
                np.mean([_dice(clean(s >= value), t) for s, t in zip(scores, truth)])
            )
            if dice > best_dice:
                best, best_dice = float(value), dice
        self.threshold = best
        return self

    def predict(self, sample: Sample) -> np.ndarray:
        return classical_score(load_image(sample))

    def binarise(self, score: np.ndarray) -> np.ndarray:
        return clean(score >= self.threshold)


def _dice(prediction: np.ndarray, truth: np.ndarray) -> float:
    total = prediction.sum() + truth.sum()
    if total == 0:
        return 1.0
    return float(2.0 * np.logical_and(prediction, truth).sum() / total)


def _iou(prediction: np.ndarray, truth: np.ndarray) -> float:
    union = np.logical_or(prediction, truth).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(prediction, truth).sum() / union)


#: A photograph counts as flagged when this many predicted pixels survive
#: cleaning. One stray pixel is not a reason to send someone up a ladder.
FLAG_PIXELS = 40


@dataclass(frozen=True)
class Scores:
    method: str
    trained_on: str
    tested_on: str
    images: int
    dice: float
    iou: float
    pixel_precision: float
    pixel_recall: float
    image_recall: float
    image_precision: float
    seconds: float


def evaluate(model, test: list[Sample], method: str, trained_on: str, tested_on: str) -> Scores:
    """Score a model at pixel level and at the level a surveyor would use it."""
    import time

    started = time.perf_counter()
    dices, ious = [], []
    true_positive = false_positive = false_negative = 0.0
    flagged_right = flagged_wrong = has_defect = flagged_total = 0

    for sample in test:
        truth = load_mask(sample)
        prediction = model.binarise(model.predict(sample))
        dices.append(_dice(prediction, truth))
        ious.append(_iou(prediction, truth))
        true_positive += float(np.logical_and(prediction, truth).sum())
        false_positive += float(np.logical_and(prediction, ~truth).sum())
        false_negative += float(np.logical_and(~prediction, truth).sum())

        flagged = int(prediction.sum()) >= FLAG_PIXELS
        present = bool(truth.any())
        has_defect += int(present)
        flagged_total += int(flagged)
        flagged_right += int(flagged and present)
        flagged_wrong += int(flagged and not present)

    return Scores(
        method=method,
        trained_on=trained_on,
        tested_on=tested_on,
        images=len(test),
        dice=float(np.mean(dices)) if dices else 0.0,
        iou=float(np.mean(ious)) if ious else 0.0,
        pixel_precision=float(true_positive / max(true_positive + false_positive, 1e-9)),
        pixel_recall=float(true_positive / max(true_positive + false_negative, 1e-9)),
        image_recall=float(flagged_right / max(has_defect, 1)),
        image_precision=float(flagged_right / max(flagged_total, 1)),
        seconds=time.perf_counter() - started,
    )
