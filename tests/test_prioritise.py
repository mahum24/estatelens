"""Budget allocation, the growth it is based on, and the simulator's own check."""

import numpy as np
import pandas as pd
import pytest

from estatelens import prioritise
from tests.conftest import needs_estate


@pytest.fixture
def estate_of_three():
    return prioritise.Estate(
        codes=np.array(["A", "B", "C"]),
        amounts=np.array(
            [[300.0, 0.0, 0.0, 0.0], [100.0, 50.0, 0.0, 0.0], [0.0, 0.0, 20.0, 10.0]]
        ),
        area=np.array([1000.0, 100.0, 50.0]),
    )


def test_weighted_backlog_uses_the_weights(estate_of_three):
    weights = {"high": 10.0, "significant": 4.0, "moderate": 2.0, "low": 1.0}
    expected = 400 * 10 + 50 * 4 + 20 * 2 + 10 * 1
    assert estate_of_three.weighted(weights) == pytest.approx(expected)


def test_total_adds_every_band(estate_of_three):
    assert estate_of_three.total() == pytest.approx(480.0)


def test_sites_with_high_counts_only_those_carrying_it(estate_of_three):
    assert estate_of_three.sites_with_high() == 2


def test_growth_is_one_when_nothing_changes():
    frame = pd.DataFrame(
        {
            "year_start": [2020, 2021, 2022],
            "backlog_high": [100.0, 100.0, 100.0],
            "backlog_significant": [10.0] * 3,
            "backlog_moderate": [10.0] * 3,
            "backlog_low": [10.0] * 3,
        }
    )
    assert prioritise.growth_rates(frame)["high"] == pytest.approx(1.0)


def test_growth_recovers_a_known_rate():
    frame = pd.DataFrame(
        {
            "year_start": [2020, 2021, 2022],
            "backlog_high": [100.0, 110.0, 121.0],
            "backlog_significant": [10.0] * 3,
            "backlog_moderate": [10.0] * 3,
            "backlog_low": [10.0] * 3,
        }
    )
    assert prioritise.growth_rates(frame)["high"] == pytest.approx(1.1)


def test_growth_can_be_fitted_to_early_years_only():
    frame = pd.DataFrame(
        {
            "year_start": [2020, 2021, 2022],
            "backlog_high": [100.0, 100.0, 1000.0],
            "backlog_significant": [10.0] * 3,
            "backlog_moderate": [10.0] * 3,
            "backlog_low": [10.0] * 3,
        }
    )
    assert prioritise.growth_rates(frame, upto=2021)["high"] == pytest.approx(1.0)


def test_spending_clears_the_cheapest_item_first(estate_of_three):
    order = prioritise._order_cheapest_first(estate_of_three, prioritise.WEIGHTS)
    spent, visits = prioritise._spend(estate_of_three, order, budget=10.0)
    assert spent == pytest.approx(10.0)
    assert estate_of_three.amounts[2, 3] == 0.0


def test_spending_stops_at_the_budget(estate_of_three):
    order = prioritise._order_worst_first(estate_of_three, prioritise.WEIGHTS)
    spent, _ = prioritise._spend(estate_of_three, order, budget=50.0)
    assert spent == pytest.approx(50.0)
    assert estate_of_three.amounts[0, 0] == pytest.approx(250.0)


def test_spending_never_leaves_a_negative_amount(estate_of_three):
    order = prioritise._order_worst_first(estate_of_three, prioritise.WEIGHTS)
    prioritise._spend(estate_of_three, order, budget=10_000.0)
    assert (estate_of_three.amounts >= 0).all()


def test_mobilisation_is_charged_once_per_site(estate_of_three):
    """Site B has two bands; getting to it should be paid for once."""
    order = np.array([4, 5])  # site B, high then significant
    spent, visits = prioritise._spend(estate_of_three, order, budget=1000.0, mobilisation=7.0)
    assert visits == 1
    assert spent == pytest.approx(150.0 + 7.0)


def test_mobilisation_can_price_a_site_out(estate_of_three):
    order = prioritise._order_worst_first(estate_of_three, prioritise.WEIGHTS)
    spent, visits = prioritise._spend(estate_of_three, order, budget=5.0, mobilisation=100.0)
    assert visits == 0
    assert spent == pytest.approx(0.0)


def test_growth_ordering_prefers_the_fastest_compounding_band(estate_of_three):
    rates = {"high": 1.2, "significant": 1.1, "moderate": 1.05, "low": 1.0}
    order = prioritise._order_avoided_growth(estate_of_three, prioritise.WEIGHTS, rates)
    first = order[0]
    assert first % 4 == 0  # a high-risk cell


def test_growth_ordering_skips_empty_cells(estate_of_three):
    rates = {band: 1.1 for band in prioritise.BANDS}
    order = prioritise._order_avoided_growth(estate_of_three, prioritise.WEIGHTS, rates)
    flat = estate_of_three.amounts.reshape(-1)
    assert flat[order[0]] > 0


def test_doing_nothing_spends_nothing(estate_of_three):
    rates = {band: 1.1 for band in prioritise.BANDS}
    result = prioritise.simulate(estate_of_three, "do nothing", rates, budget=1000.0, horizon=2)
    assert result["spent"] == 0.0
    assert result["site_visits"] == 0


def test_doing_nothing_lets_the_backlog_compound(estate_of_three):
    rates = {band: 1.1 for band in prioritise.BANDS}
    before = estate_of_three.total()
    result = prioritise.simulate(estate_of_three, "do nothing", rates, budget=0.0, horizon=2)
    assert result["total_backlog_left"] == pytest.approx(before * 1.1**2)


def test_simulating_does_not_alter_the_starting_estate(estate_of_three):
    before = estate_of_three.amounts.copy()
    rates = {band: 1.2 for band in prioritise.BANDS}
    prioritise.simulate(estate_of_three, "worst site first", rates, budget=100.0)
    assert np.array_equal(estate_of_three.amounts, before)


def test_any_spending_beats_doing_nothing(estate_of_three):
    rates = {band: 1.1 for band in prioritise.BANDS}
    nothing = prioritise.simulate(estate_of_three, "do nothing", rates, 100.0, horizon=3)
    spending = prioritise.simulate(estate_of_three, "worst site first", rates, 100.0, horizon=3)
    assert spending["weighted_backlog_left"] < nothing["weighted_backlog_left"]


def test_a_budget_covering_everything_clears_the_high_risk(estate_of_three):
    rates = {band: 1.0 for band in prioritise.BANDS}
    result = prioritise.simulate(estate_of_three, "by risk band", rates, 10_000.0, horizon=1)
    assert result["high_risk_left"] == pytest.approx(0.0)


@needs_estate
def test_the_growth_gradient_runs_the_right_way(clean):
    """Urgent work compounds faster than work that can wait. The whole argument."""
    rates = prioritise.growth_rates(clean)
    assert rates["high"] > rates["low"]


@needs_estate
def test_the_simulator_is_checked_against_what_happened():
    check = prioritise.validate()
    assert check["median_absolute_relative_error"] < 0.25
    assert check["cohort_sites"] > 500


@needs_estate
def test_the_validation_compares_like_with_like():
    """The panel doubles in 2021-22, so only sites present in both years count."""
    check = prioritise.validate()
    assert check["cohort_sites"] < 2000
