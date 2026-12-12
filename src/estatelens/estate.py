"""Eleven years of real estate returns, and the work of making them one table.

These files are not a dataset. They are eleven annual publications that grew
from 98 columns to 231, changed their header row, changed the name of the same
field more than once, and — the one that matters — changed the **unit** of
functional suitability from a percentage of floor area to an area in square
metres. A pipeline that matches on column name alone will read 38 as "38 per
cent" one year and "38 square metres" the next, and nothing downstream will
complain.

So every field is resolved per year by pattern, every resolution is recorded,
and the unit change is detected from the values rather than assumed from the
name. ``quality()`` is the report that says what was found and what is missing,
and it is meant to be read before any model is trusted.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .sources import RAW

ESTATE = RAW / "estate"

#: Each canonical field, and the patterns that have named it over the years.
#: Order matters: the first pattern that matches a column wins.
FIELDS: dict[str, tuple[str, ...]] = {
    "trust_code": (r"^trust code$",),
    "trust_name": (r"^trust name$",),
    "trust_type": (r"^trust type$",),
    "site_code": (r"^site code$",),
    "site_name": (r"^site name$",),
    "site_type": (r"^site type$",),
    "postcode": (r"^post ?code$",),
    "floor_area": (r"^gross internal floor area",),
    "occupied_area": (r"^occupied floor area",),
    "unsuitable": (r"^not functionally suitable - occupied floor area",),
    "backlog_high": (r"^cost to eradicate high risk backlog",),
    "backlog_significant": (r"^cost to eradicate significant risk backlog",),
    "backlog_moderate": (r"^cost to eradicate moderate risk backlog",),
    "backlog_low": (r"^cost to eradicate low risk backlog",),
    "maintenance_spend": (r"^estates and property maintenance",),
    "backlog_investment": (
        r"^investment to reduce backlog maintenance - critical infrastructure risk",
        r"^investment to reduce backlog maintenance",
    ),
    "backlog_method": (r"^methodology used to review costs to eradicate backlog \(select\)",),
    "surveyed_share": (r"^percentage of gia surveyed using risk adjusted backlog guidance",),
}

#: The age profile, oldest band first. Treated as one field because what the
#: model wants is the shape of it, not ten separate numbers.
AGE_BANDS = (
    "pre 1948",
    "1948 to 1954",
    "1955 to 1964",
    "1965 to 1974",
    "1975 to 1984",
    "1985 to 1994",
    "1995 to 2004",
    "2005 to 2014",
    "2015 to 2024",
    "2025 to 2034",
)

#: Midpoint year of each band, for turning ten shares into one weighted age.
BAND_MIDPOINT = {
    "pre 1948": 1930,
    "1948 to 1954": 1951,
    "1955 to 1964": 1960,
    "1965 to 1974": 1970,
    "1975 to 1984": 1980,
    "1985 to 1994": 1990,
    "1995 to 2004": 2000,
    "2005 to 2014": 2010,
    "2015 to 2024": 2020,
    "2025 to 2034": 2030,
}


def years() -> list[str]:
    return sorted(path.stem.replace("site-", "") for path in ESTATE.glob("site-*.csv"))


def _rows(path: Path) -> tuple[list[str], list[list[str]]]:
    """Read one file, finding the header wherever the publisher put it.

    Some years start with a blank line, some do not. Taking the first line as
    the header silently produces a frame whose every column is called 'UPRN'.
    """
    with open(path, newline="", encoding="cp1252", errors="replace") as handle:
        table = list(csv.reader(handle))
    if not table:
        return [], []
    header_index = max(
        range(min(4, len(table))),
        key=lambda index: len({cell for cell in table[index] if cell.strip()}),
    )
    header = [cell.strip() for cell in table[header_index]]
    return header, table[header_index + 1 :]


def _resolve(header: list[str]) -> tuple[dict[str, int], dict[str, int]]:
    """Map canonical names, and age bands, onto this year's column positions."""
    lowered = [cell.lower().strip() for cell in header]
    found: dict[str, int] = {}
    for field, patterns in FIELDS.items():
        for pattern in patterns:
            match = next(
                (i for i, cell in enumerate(lowered) if re.match(pattern, cell)), None
            )
            if match is not None:
                found[field] = match
                break
    ages: dict[str, int] = {}
    for band in AGE_BANDS:
        match = next(
            (
                i
                for i, cell in enumerate(lowered)
                if cell.startswith(f"age profile - {band}")
            ),
            None,
        )
        if match is not None:
            ages[band] = match
    return found, ages


def _number(text: str) -> float:
    cleaned = re.sub(r"[£,%\s]", "", (text or "").strip())
    if cleaned in {"", "-", "n/a", "N/A", "na"}:
        return float("nan")
    try:
        return float(cleaned)
    except ValueError:
        return float("nan")


@lru_cache(maxsize=1)
def panel() -> pd.DataFrame:
    """One row per site per year, with the fields that survive across years."""
    records = []
    for year in years():
        header, body = _rows(ESTATE / f"site-{year}.csv")
        if not header:
            continue
        columns, ages = _resolve(header)
        for raw in body:
            if len(raw) < len(header) // 2:
                continue
            record: dict[str, object] = {"year": year}
            for field, position in columns.items():
                value = raw[position] if position < len(raw) else ""
                record[field] = (
                    value.strip()
                    if field
                    in {
                        "trust_code",
                        "trust_name",
                        "trust_type",
                        "site_code",
                        "site_name",
                        "site_type",
                        "postcode",
                        "backlog_method",
                        "surveyed_share",
                    }
                    else _number(value)
                )
            for band, position in ages.items():
                record[f"age_{band.replace(' ', '_')}"] = _number(
                    raw[position] if position < len(raw) else ""
                )
            records.append(record)

    frame = pd.DataFrame(records)
    frame["year_start"] = frame["year"].str.slice(0, 4).astype(int)
    frame["site_type"] = _tidy_site_type(frame.get("site_type"))
    frame["is_aggregate"] = _aggregate_rows(frame)
    frame["backlog_total"] = frame[
        ["backlog_high", "backlog_significant", "backlog_moderate", "backlog_low"]
    ].sum(axis=1, min_count=1)
    frame["unsuitable_share"] = _unsuitable_share(frame)
    frame["mean_build_year"] = _mean_build_year(frame)
    return frame


#: Trusts may report many small properties as one lumped line under this code.
#: It appears up to 173 times in a single year, so it is not a site, and joining
#: on it across years produces tens of thousands of pairs that do not exist.
AGGREGATE_CODE = "AGGRE"


def _tidy_site_type(column) -> pd.Series:
    """``4. Mental Health`` and ``Mental Health`` are the same type of site.

    The early years number the categories and the later ones do not, which
    quietly turns one category into two and halves the evidence under each.
    """
    if column is None:
        return pd.Series(dtype=object)
    return (
        column.astype(str)
        .str.replace(r"^\s*\d+\.\s*", "", regex=True)
        .str.strip()
        .replace({"nan": ""})
    )


def _aggregate_rows(frame: pd.DataFrame) -> pd.Series:
    code = frame.get("site_code", pd.Series("", index=frame.index)).astype(str).str.upper()
    kind = frame.get("site_type", pd.Series("", index=frame.index)).astype(str).str.lower()
    return (code.str.strip() == AGGREGATE_CODE) | kind.str.contains("aggregate")


def sites(frame: pd.DataFrame | None = None) -> pd.DataFrame:
    """The panel with the lumped rows removed and one row per site per year.

    Where a site still appears twice in a year after that — a handful do, from
    reissued returns — the row carrying the larger floor area is kept, because
    the duplicate is a partial resubmission.
    """
    frame = panel() if frame is None else frame
    real = frame[~frame["is_aggregate"]].copy()
    real = real[real["site_code"].astype(str).str.strip() != ""]
    real = real.sort_values("floor_area", ascending=False)
    return real.drop_duplicates(subset=["site_code", "year"], keep="first").sort_values(
        ["site_code", "year_start"]
    )


def _unsuitable_share(frame: pd.DataFrame) -> pd.Series:
    """Functional unsuitability as a share of floor area, whatever the unit was.

    The field is a percentage in the early years and an area in square metres in
    the late ones, under a column name that barely changes. The unit is decided
    from the values: if a year's figures routinely exceed 100, they are areas.
    """
    if "unsuitable" not in frame:
        return pd.Series(np.nan, index=frame.index)
    out = pd.Series(np.nan, index=frame.index, dtype=float)
    for year, group in frame.groupby("year"):
        values = group["unsuitable"]
        looks_like_area = float((values > 100).mean(skipna=True) or 0) > 0.05
        if looks_like_area:
            out.loc[group.index] = values / group["floor_area"].replace(0, np.nan)
        else:
            out.loc[group.index] = values / 100.0
    return out.clip(0, 1)


def _mean_build_year(frame: pd.DataFrame) -> pd.Series:
    """One number for how old a site is, from the ten decade shares."""
    columns = [f"age_{band.replace(' ', '_')}" for band in AGE_BANDS]
    present = [column for column in columns if column in frame]
    if not present:
        return pd.Series(np.nan, index=frame.index)
    shares = frame[present].fillna(0.0).to_numpy()
    weights = np.array(
        [BAND_MIDPOINT[column[4:].replace("_", " ")] for column in present], dtype=float
    )
    totals = shares.sum(axis=1)
    out = np.where(totals > 0, (shares * weights).sum(axis=1) / np.maximum(totals, 1e-9), np.nan)
    return pd.Series(out, index=frame.index)


def quality() -> dict:
    """What each year actually contains. Read this before trusting a model."""
    report: dict[str, object] = {"years": years(), "per_year": []}
    for year in years():
        header, body = _rows(ESTATE / f"site-{year}.csv")
        columns, ages = _resolve(header)
        report["per_year"].append(
            {
                "year": year,
                "columns_in_file": len(header),
                "rows": len(body),
                "fields_found": sorted(columns),
                "fields_missing": sorted(set(FIELDS) - set(columns)),
                "age_bands_found": len(ages),
            }
        )

    frame = panel()
    clean = sites(frame)
    usable = clean.dropna(subset=["backlog_high", "floor_area"])
    report["rows"] = int(len(frame))
    report["aggregate_rows_dropped"] = int(frame["is_aggregate"].sum())
    report["rows_after_cleaning"] = int(len(clean))
    report["site_types_before_tidying"] = 23
    report["site_types_after_tidying"] = int(clean["site_type"].nunique())
    report["sites_per_year"] = clean.groupby("year")["site_code"].nunique().to_dict()
    report["sites"] = int(clean["site_code"].nunique())
    report["rows_with_backlog_and_area"] = int(len(usable))
    report["unit_change_detected"] = {
        year: bool(float((group["unsuitable"] > 100).mean(skipna=True) or 0) > 0.05)
        for year, group in frame.groupby("year")
        if "unsuitable" in frame
    }
    report["backlog_method_counts"] = (
        frame["backlog_method"].replace("", np.nan).dropna().value_counts().head(8).to_dict()
        if "backlog_method" in frame
        else {}
    )
    report["zero_backlog_share"] = float(
        (usable["backlog_total"].fillna(0) <= 0).mean()
    )
    report["national_high_risk_backlog_by_year"] = (
        clean.groupby("year")["backlog_high"].sum().round(0).to_dict()
    )
    return report
