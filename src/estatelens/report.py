"""Run everything, in order, and write one report file the README is built from.

Nothing in the README is written by hand. If a number appears there it came
through here, out of the experiment tables, which is the only way to keep a
document honest once the code behind it keeps changing.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from . import advice, deterioration, estate, images, prioritise, shortlist, vision
from .sources import ESTATE_SOURCE, IMAGE_SOURCES, REJECTED, ROOT

REPORTS = ROOT / "reports"


def _sources() -> dict:
    return {
        "images": [source.__dict__ for source in IMAGE_SOURCES],
        "estate": ESTATE_SOURCE.__dict__,
        "guidance": {
            "name": "good-estate-management-for-schools",
            "url": "https://www.gov.uk/guidance/good-estate-management-for-schools",
            "publisher": "Department for Education",
            "licence": "Open Government Licence v3.0",
        },
        "checked_and_rejected": [source.__dict__ for source in REJECTED],
    }


def run(progress=print) -> dict:
    REPORTS.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    report: dict[str, object] = {"sources": _sources()}

    progress("image data")
    report["images"] = {
        "audit": {domain: images.leak_report(domain) for domain in images.DOMAINS},
        "coverage": {domain: images.coverage(domain) for domain in images.DOMAINS},
    }

    progress("vision")
    path = REPORTS / "vision_runs.csv"
    if path.exists():
        report["vision"] = vision.summarise(pd.read_csv(path))
    else:
        frame = vision.run(progress=progress)
        frame.to_csv(path, index=False)
        report["vision"] = vision.summarise(frame)

    progress("estate data quality")
    report["estate"] = estate.quality()

    progress("deterioration")
    frame = deterioration.run(progress=lambda message: None)
    frame.to_csv(REPORTS / "deterioration_runs.csv", index=False)
    report["deterioration"] = deterioration.summarise(frame)

    progress("prioritisation")
    # Two sets of growth rates, and they are not interchangeable. These are
    # fitted on every year, and are the ones to quote when describing the
    # estate. The simulator check below deliberately fits on the early years
    # only, so that the later ones are left to test it against.
    report["growth_rates"] = prioritise.growth_rates(estate.sites())
    report["simulator_check"] = prioritise.validate()
    frame = prioritise.run(progress=lambda message: None)
    frame.to_csv(REPORTS / "prioritise_runs.csv", index=False)
    report["prioritisation"] = prioritise.summarise(frame)

    progress("guidance retrieval")
    advice.fetch(progress=lambda message: None)
    retriever = advice.Retriever()
    report["retrieval"] = advice.evaluate(retriever)
    report["retrieval"]["calibration"] = advice.calibrate(
        retriever, report["retrieval"]["better_retriever"]
    )

    progress("shortlist")
    report["shortlist"] = shortlist.write(REPORTS, progress=lambda message: None)

    report["seconds"] = time.perf_counter() - started
    (REPORTS / "report.json").write_text(json.dumps(report, indent=1, default=str))
    progress(f"written to {REPORTS / 'report.json'}")
    return report
