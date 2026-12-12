"""The estate pipeline, where most of the real-world mess lives."""

import numpy as np
import pandas as pd
import pytest

from estatelens import estate
from tests.conftest import needs_estate


def test_number_strips_currency_and_separators():
    assert estate._number("£1,234") == 1234.0
    assert estate._number("12%") == 12.0
    assert estate._number(" 7 ") == 7.0


def test_number_returns_nan_for_blanks_and_dashes():
    for text in ("", "   ", "-", "n/a", "N/A", "not a number"):
        assert np.isnan(estate._number(text))


def test_site_type_loses_its_numbering():
    column = pd.Series(["1. General acute hospital", "General acute hospital", "4. Mental Health"])
    tidied = estate._tidy_site_type(column)
    assert tidied.tolist() == ["General acute hospital", "General acute hospital", "Mental Health"]


def test_site_type_tidying_actually_merges_categories():
    column = pd.Series(["1. Ambulance services", "Ambulance services"])
    assert estate._tidy_site_type(column).nunique() == 1


def test_aggregate_rows_are_recognised_by_code_and_by_type():
    frame = pd.DataFrame(
        {
            "site_code": ["AGGRE", "RX1", "RX2"],
            "site_type": ["Something", "Aggregate Site", "General acute hospital"],
        }
    )
    assert estate._aggregate_rows(frame).tolist() == [True, True, False]


def test_resolve_finds_fields_under_either_years_naming():
    header = [
        "Trust Code",
        "Site Code",
        "Gross internal floor area (m²)",
        "Cost to eradicate high risk backlog (£)",
        "Age profile - pre 1948 (%)",
    ]
    found, ages = estate._resolve(header)
    assert found["site_code"] == 1
    assert found["floor_area"] == 2
    assert found["backlog_high"] == 3
    assert ages["pre 1948"] == 4


def test_resolve_reports_what_it_could_not_find():
    found, ages = estate._resolve(["Site Code"])
    assert "backlog_high" not in found
    assert ages == {}


def test_unsuitable_share_reads_percentages_as_percentages():
    frame = pd.DataFrame(
        {
            "year": ["2019-20"] * 3,
            "unsuitable": [10.0, 20.0, 30.0],
            "floor_area": [1000.0, 1000.0, 1000.0],
        }
    )
    share = estate._unsuitable_share(frame)
    assert share.tolist() == pytest.approx([0.1, 0.2, 0.3])


def test_unsuitable_share_reads_areas_as_areas():
    """The same column changed unit mid-series; the values decide, not the name."""
    frame = pd.DataFrame(
        {
            "year": ["2024-25"] * 3,
            "unsuitable": [500.0, 250.0, 1000.0],
            "floor_area": [1000.0, 1000.0, 1000.0],
        }
    )
    share = estate._unsuitable_share(frame)
    assert share.tolist() == pytest.approx([0.5, 0.25, 1.0])


def test_unsuitable_share_never_exceeds_one():
    frame = pd.DataFrame(
        {"year": ["2024-25"] * 2, "unsuitable": [5000.0, 200.0], "floor_area": [1000.0, 1000.0]}
    )
    assert (estate._unsuitable_share(frame) <= 1.0).all()


def test_mean_build_year_weights_the_decade_shares():
    frame = pd.DataFrame({"age_pre_1948": [100.0], "age_2015_to_2024": [0.0]})
    assert estate._mean_build_year(frame).iloc[0] == pytest.approx(1930.0)


def test_mean_build_year_splits_evenly_between_two_bands():
    frame = pd.DataFrame({"age_pre_1948": [50.0], "age_2015_to_2024": [50.0]})
    assert estate._mean_build_year(frame).iloc[0] == pytest.approx((1930 + 2020) / 2)


def test_mean_build_year_is_nan_when_nothing_is_reported():
    frame = pd.DataFrame({"age_pre_1948": [0.0], "age_2015_to_2024": [0.0]})
    assert np.isnan(estate._mean_build_year(frame).iloc[0])


def test_sites_drops_the_aggregate_rows(toy_frame):
    toy_frame.loc[0, "is_aggregate"] = True
    assert len(estate.sites(toy_frame)) == len(toy_frame) - 1


def test_sites_keeps_one_row_per_site_per_year(toy_frame):
    doubled = pd.concat([toy_frame, toy_frame], ignore_index=True)
    result = estate.sites(doubled)
    assert not result.duplicated(subset=["site_code", "year"]).any()


def test_sites_keeps_the_larger_floor_area_of_a_duplicate(toy_frame):
    smaller = toy_frame.iloc[[0]].copy()
    smaller["floor_area"] = 1.0
    result = estate.sites(pd.concat([toy_frame, smaller], ignore_index=True))
    row = result[(result["site_code"] == "AAA") & (result["year"] == "2022-23")]
    assert row["floor_area"].iloc[0] == 1000.0


@needs_estate
def test_panel_covers_more_than_one_year(panel):
    assert panel["year"].nunique() >= 8


@needs_estate
def test_panel_has_no_blank_site_codes(clean):
    assert (clean["site_code"].astype(str).str.strip() != "").all()


@needs_estate
def test_backlog_is_never_negative(clean):
    for band in ("high", "significant", "moderate", "low"):
        column = clean[f"backlog_{band}"].dropna()
        assert (column >= 0).all()


@needs_estate
def test_the_unit_change_is_detected_in_the_later_years():
    """Functional suitability switches from a percentage to square metres."""
    detected = estate.quality()["unit_change_detected"]
    assert detected["2019-20"] is False
    assert detected["2025-26"] is True


@needs_estate
def test_quality_report_lists_missing_fields_per_year():
    report = estate.quality()
    years = {row["year"]: row for row in report["per_year"]}
    assert years["2017-18"]["age_bands_found"] == 0
    assert years["2025-26"]["age_bands_found"] == 10


@needs_estate
def test_cleaning_removes_hundreds_of_aggregate_rows():
    report = estate.quality()
    assert report["aggregate_rows_dropped"] > 300
    assert report["rows_after_cleaning"] < report["rows"]


@needs_estate
def test_tidying_merges_the_duplicated_site_types():
    report = estate.quality()
    assert report["site_types_after_tidying"] < report["site_types_before_tidying"]
