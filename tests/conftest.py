import numpy as np
import pandas as pd
import pytest

from estatelens import advice, estate, images
from estatelens.sources import RAW


def _have(path):
    return path.exists() and any(path.iterdir())


needs_images = pytest.mark.skipif(
    not _have(RAW / "images"), reason="run `estatelens fetch` first"
)
needs_estate = pytest.mark.skipif(
    not _have(RAW / "estate"), reason="run `estatelens fetch` first"
)
needs_guidance = pytest.mark.skipif(
    not _have(RAW / "guidance"), reason="run `estatelens fetch` first"
)


@pytest.fixture(scope="session")
def panel():
    return estate.panel()


@pytest.fixture(scope="session")
def clean(panel):
    return estate.sites(panel)


@pytest.fixture(scope="session")
def tunnel():
    return images.samples("tunnel")


@pytest.fixture(scope="session")
def survey():
    return images.samples("survey")


@pytest.fixture(scope="session")
def retriever():
    return advice.Retriever()


@pytest.fixture
def toy_frame():
    """A tiny estate: two sites, three years, known arithmetic."""
    rows = []
    for index, code in enumerate(["AAA", "BBB"]):
        for offset, year in enumerate(["2022-23", "2023-24", "2024-25"]):
            rows.append(
                {
                    "year": year,
                    "year_start": 2022 + offset,
                    "site_code": code,
                    "site_name": f"site {code}",
                    "trust_name": "TRUST",
                    "site_type": "General acute hospital",
                    "floor_area": 1000.0 * (index + 1),
                    "backlog_high": 100.0 * (offset + 1) * (index + 1),
                    "backlog_significant": 50.0,
                    "backlog_moderate": 25.0,
                    "backlog_low": 10.0,
                    "maintenance_spend": 5.0,
                    "unsuitable": 10.0,
                    "backlog_method": "Formal 6 facet survey",
                    "surveyed_share": "81 - 100%",
                    "is_aggregate": False,
                }
            )
    frame = pd.DataFrame(rows)
    frame["backlog_total"] = frame[
        ["backlog_high", "backlog_significant", "backlog_moderate", "backlog_low"]
    ].sum(axis=1)
    frame["unsuitable_share"] = 0.1
    frame["mean_build_year"] = 1980.0
    return frame
