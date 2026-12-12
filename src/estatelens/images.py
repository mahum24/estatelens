"""The two image domains, and the leak that has to be audited before anything else.

Both sources ship with the publisher's own train and test split. Neither split
is safe to use as given, because both datasets were built by cutting or
collecting several frames from the same underlying scene: the tunnel set has
292 images carrying only 114 distinct source identifiers, and the survey set is
a Roboflow export whose file names still contain the original photograph.

A model evaluated across such a split is partly being tested on frames it has
already seen. So the grouping is recovered from the file names, the publisher's
split is audited against it and the result reported, and every split this
project uses is made by group.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .sources import RAW, require

DOMAINS = ("tunnel", "survey")

#: Images are worked at this size. Both sources are already square and close to
#: it, so this is a resample rather than a crop, and no crack is cut off.
SIZE = 256

#: A mask pixel counts as crack above this, on a 0-255 scale. The tunnel masks
#: are binary already; the threshold exists for the resampling, which makes
#: intermediate values at every crack edge.
MASK_THRESHOLD = 127


@dataclass(frozen=True)
class Sample:
    domain: str
    publisher_split: str
    image: Path
    #: The scene this frame came from. Frames sharing one must not be split.
    group: str


def tunnel_key(name: str) -> str:
    """``1011-3.bmp`` and ``1011-1.bmp`` are two frames of tunnel 1011."""
    stem = Path(name).stem
    return stem.split("-")[0]


def survey_key(name: str) -> str:
    """Strip the Roboflow suffix: ``wall_jpg.rf.<hash>.jpg`` came from ``wall``."""
    stem = Path(name).name
    stem = re.sub(r"\.rf\.[0-9a-f]+\.(jpg|jpeg|png)$", "", stem, flags=re.I)
    stem = re.sub(r"_(jpg|jpeg|png)$", "", stem, flags=re.I)
    return stem.lower()


def _tunnel_samples() -> list[Sample]:
    folder = RAW / "images" / "tunnel"
    if not folder.exists():
        return []
    out = []
    for path in sorted(folder.glob("*")):
        parts = path.name.split("__")
        if len(parts) < 3:
            continue
        split = parts[-2]
        if split.endswith("annot"):
            continue  # the mask, found from its image
        out.append(
            Sample(
                domain="tunnel",
                publisher_split="train" if split == "train" else "test",
                image=path,
                group=tunnel_key(parts[-1]),
            )
        )
    return out


def _tunnel_mask_path(sample: Sample) -> Path:
    parts = sample.image.name.split("__")
    parts[-2] = parts[-2] + "annot"
    return sample.image.parent / "__".join(parts)


@lru_cache(maxsize=4)
def _coco(split: str) -> dict:
    path = RAW / "images" / "survey" / split / "_annotations.coco.json"
    if not path.exists():
        return {"images": [], "annotations": []}
    return json.loads(path.read_text())


def _survey_samples() -> list[Sample]:
    out = []
    for split in ("train", "test", "valid-mini"):
        folder = RAW / "images" / "survey" / split
        if not folder.exists():
            continue
        for entry in _coco(split)["images"]:
            path = folder / entry["file_name"]
            if not path.exists():
                continue
            out.append(
                Sample(
                    domain="survey",
                    publisher_split="train" if split == "train" else "test",
                    image=path,
                    group=survey_key(entry["file_name"]),
                )
            )
    return sorted(out, key=lambda s: s.image.name)


@lru_cache(maxsize=2)
def samples(domain: str) -> tuple[Sample, ...]:
    if domain == "tunnel":
        return tuple(_tunnel_samples())
    if domain == "survey":
        return tuple(_survey_samples())
    raise ValueError(f"unknown domain {domain!r}; expected one of {DOMAINS}")


def load_image(sample: Sample) -> np.ndarray:
    """Greyscale, resampled to ``SIZE``, scaled to 0-1."""
    with Image.open(require(sample.image)) as handle:
        grey = handle.convert("L").resize((SIZE, SIZE), Image.BILINEAR)
    return np.asarray(grey, dtype=np.float32) / 255.0


def _survey_mask(sample: Sample) -> np.ndarray:
    """Rasterise the instance polygons for one photograph.

    Roboflow exports a placeholder supercategory alongside the real class, and
    its id is always zero. Painting that one too would mark whole images as
    cracked.
    """
    split = sample.image.parent.name
    document = _coco(split)
    entry = next(
        (item for item in document["images"] if item["file_name"] == sample.image.name),
        None,
    )
    if entry is None:
        return np.zeros((SIZE, SIZE), dtype=bool)

    canvas = Image.new("L", (entry["width"], entry["height"]), 0)
    painter = ImageDraw.Draw(canvas)
    for annotation in document["annotations"]:
        if annotation["image_id"] != entry["id"] or annotation.get("category_id") == 0:
            continue
        for polygon in annotation.get("segmentation") or []:
            if len(polygon) >= 6:
                painter.polygon(
                    [(polygon[i], polygon[i + 1]) for i in range(0, len(polygon) - 1, 2)],
                    fill=255,
                )
    resized = canvas.resize((SIZE, SIZE), Image.BILINEAR)
    return np.asarray(resized) > MASK_THRESHOLD


def load_mask(sample: Sample) -> np.ndarray:
    """True where the annotation says there is a defect."""
    if sample.domain == "tunnel":
        path = _tunnel_mask_path(sample)
        if not path.exists():
            return np.zeros((SIZE, SIZE), dtype=bool)
        with Image.open(path) as handle:
            mask = handle.convert("L").resize((SIZE, SIZE), Image.BILINEAR)
        return np.asarray(mask) > MASK_THRESHOLD
    return _survey_mask(sample)


def leak_report(domain: str) -> dict:
    """How much of the publisher's own split shares scenes across the boundary."""
    rows = samples(domain)
    by_group: dict[str, set[str]] = {}
    for sample in rows:
        by_group.setdefault(sample.group, set()).add(sample.publisher_split)
    crossing = sorted(group for group, splits in by_group.items() if len(splits) > 1)
    sizes = [sum(1 for s in rows if s.group == group) for group in by_group]
    return {
        "domain": domain,
        "images": len(rows),
        "groups": len(by_group),
        "images_per_group_mean": float(np.mean(sizes)) if sizes else 0.0,
        "images_per_group_max": int(max(sizes)) if sizes else 0,
        "groups_crossing_publisher_split": len(crossing),
        "images_in_crossing_groups": int(
            sum(1 for s in rows if s.group in set(crossing))
        ),
        "examples": crossing[:5],
    }


def grouped_split(domain: str, holdout: float = 0.3, seed: int = 0) -> dict[str, list[Sample]]:
    """Split by scene, not by image.

    Groups are shuffled and taken until the held-out share is reached, so a
    scene is wholly in one side or the other. The publisher's own split is
    ignored, because the audit above shows it is not safe to use as given.
    """
    rows = samples(domain)
    groups = sorted({sample.group for sample in rows})
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(groups))

    target = holdout * len(rows)
    held: set[str] = set()
    taken = 0
    for position in order:
        if taken >= target:
            break
        group = groups[position]
        held.add(group)
        taken += sum(1 for sample in rows if sample.group == group)

    return {
        "train": [sample for sample in rows if sample.group not in held],
        "test": [sample for sample in rows if sample.group in held],
    }


def coverage(domain: str) -> dict:
    """What share of pixels and of images carry a defect at all."""
    rows = samples(domain)
    if not rows:
        return {"domain": domain, "images": 0}
    positives = []
    with_any = 0
    for sample in rows:
        mask = load_mask(sample)
        share = float(mask.mean())
        positives.append(share)
        with_any += int(mask.any())
    return {
        "domain": domain,
        "images": len(rows),
        "images_with_any_defect": with_any,
        "defect_pixel_share_mean": float(np.mean(positives)),
        "defect_pixel_share_median": float(np.median(positives)),
    }
