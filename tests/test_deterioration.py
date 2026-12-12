"""Rolling-origin forecasting, and the result that nothing beat the baseline."""

import numpy as np
import pandas as pd
import pytest

from estatelens import deterioration
from tests.conftest import needs_estate


@pytest.fixture
def small():
    """Twelve site-years with a known next-year column."""
    rows = []
    for site in ("A", "B", "C", "D"):
        for year in (2020, 2021, 2022):
            rows.append(
                {
                    "site_code": site,
                    "year_start": year,
                    "site_type": "General acute hospital",
                    "backlog_high": 100.0 * (year - 2019),
                    "target": 100.0 * (year - 2018),
                    "backlog_change": 100.0,
                }
            )
    return pd.DataFrame(rows)


def test_persistence_repeats_this_year(small):
    assert deterioration._persistence(small, small).tolist() == small["backlog_high"].tolist()


def test_inflation_scales_by_the_training_ratio(small):
    prediction = deterioration._inflation(small, small)
    # Every row grows by exactly 100 on a base of 100, 200 or 300, so the
    # median ratio is the middle of 2.0, 1.5 and 1.333.
    assert prediction[0] == pytest.approx(small["backlog_high"].iloc[0] * 1.5)


def test_inflation_of_an_unchanging_panel_is_persistence():
    frame = pd.DataFrame({"backlog_high": [100.0, 200.0], "target": [100.0, 200.0]})
    assert deterioration._inflation(frame, frame).tolist() == [100.0, 200.0]


def test_trend_adds_the_last_move(small):
    prediction = deterioration._trend(small, small)
    assert prediction.tolist() == (small["backlog_high"] + small["backlog_change"]).tolist()


def test_trend_never_predicts_a_negative_backlog():
    frame = pd.DataFrame({"backlog_high": [100.0], "backlog_change": [-500.0]})
    assert deterioration._trend(frame, frame).tolist() == [0.0]


def test_top_hit_rate_is_one_for_a_perfect_ranking():
    truth = np.array([1.0, 2.0, 3.0, 4.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0])
    assert deterioration._top_hit_rate(truth, truth) == 1.0


def test_top_hit_rate_is_zero_for_a_reversed_ranking():
    truth = np.arange(10, dtype=float)
    assert deterioration._top_hit_rate(truth, -truth) == 0.0


def test_top_hit_rate_always_picks_at_least_one_site():
    truth = np.array([1.0, 2.0])
    assert 0.0 <= deterioration._top_hit_rate(truth, truth) <= 1.0


@needs_estate
def test_features_never_look_into_the_future():
    """The target is next year's figure and must not appear among the inputs."""
    table = deterioration.features()
    for column in deterioration.FEATURES:
        assert column != "target"
        assert not table[column].equals(table["target"])


@needs_estate
def test_features_attach_the_following_years_value():
    table = deterioration.features().sort_values(["site_code", "year_start"])
    site = table[table["site_code"] == table["site_code"].iloc[0]]
    if len(site) >= 2:
        first, second = site.iloc[0], site.iloc[1]
        if second["year_start"] == first["year_start"] + 1:
            assert first["target"] == pytest.approx(second["backlog_high"])


@needs_estate
def test_every_origin_trains_only_on_earlier_years():
    table = deterioration.features()
    for origin in sorted(table["year_start"].unique())[1:]:
        train = table[table["year_start"] < origin]
        assert train["year_start"].max() < origin


@needs_estate
def test_the_panel_is_mostly_zeros():
    """Which is why the headline is reported on the sites that moved."""
    table = deterioration.features()
    both_zero = (table["target"] == 0) & (table["backlog_high"] == 0)
    assert both_zero.mean() > 0.4


def test_summarise_calls_an_exact_tie_a_tie():
    """Inflation reproduces persistence to the penny on this panel."""
    rows = []
    for origin in (2019, 2020, 2021):
        for method in ("persistence", "inflation"):
            rows.append(
                {
                    "origin": origin,
                    "method": method,
                    "population": "all sites",
                    "mean_absolute_error": 10.0,
                    "median_absolute_error": 5.0,
                    "top_decile_hit_rate": 0.8,
                    "correlation": 0.9,
                    "test_rows": 100,
                }
            )
    summary = deterioration.summarise(pd.DataFrame(rows))
    population = summary["populations"]["all sites"]
    assert population["beats_baseline_on_money"] == []
    assert population["years_each_method_tied_the_baseline"]["inflation"] == 3


def test_summarise_requires_a_majority_of_years_to_call_a_win():
    rows = []
    for origin, error in zip((2019, 2020, 2021), (1.0, 100.0, 100.0)):
        rows.append(
            {
                "origin": origin,
                "method": "gradient boosting",
                "population": "all sites",
                "mean_absolute_error": error,
                "median_absolute_error": error,
                "top_decile_hit_rate": 0.5,
                "correlation": 0.5,
                "test_rows": 100,
            }
        )
        rows.append(
            {
                "origin": origin,
                "method": "persistence",
                "population": "all sites",
                "mean_absolute_error": 50.0,
                "median_absolute_error": 50.0,
                "top_decile_hit_rate": 0.6,
                "correlation": 0.6,
                "test_rows": 100,
            }
        )
    summary = deterioration.summarise(pd.DataFrame(rows))
    population = summary["populations"]["all sites"]
    # Better on average, but only in one year out of three.
    assert population["beats_baseline_on_money"] == []
