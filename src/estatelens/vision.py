"""The vision experiment: cheap against trained, in domain and across domains.

Two questions, and the second is the one that matters for a surveying practice.

*Does the network earn its runtime?* Both methods get the same grouped split,
the same training images, and a threshold fitted on training images only.

*Does either of them travel?* A model trained on one domain is tested on the
other. The two sources were photographed differently — one from an inspection
vehicle inside tunnels, one handheld — and annotated differently, one tracing
cracks with a brush a couple of pixels wide and the other drawing polygons
around whole damaged patches. If a model only works where it was trained, a
practice buying it needs to know that before it photographs its first school.
"""

from __future__ import annotations

from dataclasses import asdict

import pandas as pd

from . import images as image_data
from .segment import Classical, evaluate
from .unet import UNetSegmenter, available

#: Independent re-draws of the grouped split.
SEEDS = (0, 1, 2)


def run(seeds=SEEDS, progress=print) -> pd.DataFrame:
    rows = []
    for seed in seeds:
        splits = {
            domain: image_data.grouped_split(domain, seed=seed)
            for domain in image_data.DOMAINS
        }
        for trained_on in image_data.DOMAINS:
            train = splits[trained_on]["train"]

            progress(f"  seed {seed}, trained on {trained_on}: filter bank")
            models = [("filter bank", Classical().fit(train))]

            if available():
                progress(f"  seed {seed}, trained on {trained_on}: u-net")
                models.append(
                    ("u-net", UNetSegmenter(seed=seed).fit(train, progress=progress))
                )

            for name, model in models:
                for tested_on in image_data.DOMAINS:
                    score = evaluate(
                        model,
                        splits[tested_on]["test"],
                        method=name,
                        trained_on=trained_on,
                        tested_on=tested_on,
                    )
                    record = asdict(score)
                    record["seed"] = seed
                    record["in_domain"] = trained_on == tested_on
                    record["needs_runtime"] = getattr(model, "needs_runtime", False)
                    record["parameters"] = getattr(model, "parameters", lambda: 0)()
                    record["threshold"] = getattr(model, "threshold", float("nan"))
                    rows.append(record)
                    progress(
                        f"    {name}: {trained_on} -> {tested_on} "
                        f"dice {score.dice:.3f} image recall {score.image_recall:.3f}"
                    )
    return pd.DataFrame(rows)


def summarise(frame: pd.DataFrame) -> dict:
    """What the table says, with the drop across domains stated rather than hidden."""
    by = (
        frame.groupby(["method", "trained_on", "tested_on"])[
            ["dice", "iou", "pixel_precision", "pixel_recall", "image_recall", "image_precision"]
        ]
        .mean()
        .reset_index()
    )
    in_domain = frame[frame["in_domain"]].groupby("method")["dice"].mean()
    across = frame[~frame["in_domain"]].groupby("method")["dice"].mean()

    best_in = in_domain.idxmax()
    summary = {
        "seeds": sorted(frame["seed"].unique().tolist()),
        "domains": sorted(frame["tested_on"].unique().tolist()),
        "cells": by.to_dict("records"),
        "in_domain_dice": in_domain.to_dict(),
        "cross_domain_dice": across.to_dict(),
        "cross_domain_drop": {
            method: float(in_domain[method] - across[method]) for method in in_domain.index
        },
        "best_in_domain": str(best_in),
        "parameters": {
            method: int(group["parameters"].max())
            for method, group in frame.groupby("method")
        },
        "seconds_per_image": {
            method: float((group["seconds"] / group["images"]).mean())
            for method, group in frame.groupby("method")
        },
    }
    cheap, trained = "filter bank", "u-net"
    if cheap in in_domain and trained in in_domain:
        summary["network_gain_in_domain"] = float(in_domain[trained] - in_domain[cheap])
        summary["network_gain_across_domains"] = float(across[trained] - across[cheap])
    return summary
