"""The shortlist a surveyor receives."""

import pandas as pd
import pytest

from estatelens import shortlist
from tests.conftest import needs_estate, needs_guidance


def test_provenance_reports_when_the_return_is_silent():
    row = pd.Series({"backlog_method": "", "surveyed_share": ""})
    assert "does not say" in shortlist._provenance(row)


def test_provenance_repeats_the_method_the_trust_stated():
    row = pd.Series({"backlog_method": "Formal 6 facet survey", "surveyed_share": "81 - 100%"})
    text = shortlist._provenance(row)
    assert "Formal 6 facet survey" in text
    assert "81 - 100%" in text


def test_every_band_has_an_action_and_a_question():
    for band, (action, question) in shortlist.ACTIONS.items():
        assert action.strip() and question.strip()
        assert question.endswith(tuple("abcdefghijklmnopqrstuvwxyz"))


@needs_estate
@needs_guidance
def test_the_shortlist_is_ranked_by_high_risk_backlog():
    table = shortlist.build(limit=20, progress=lambda message: None)
    assert table["high_risk_backlog"].is_monotonic_decreasing


@needs_estate
@needs_guidance
def test_every_row_carries_a_citation():
    table = shortlist.build(limit=20, progress=lambda message: None)
    assert (table["guidance_citation"].str.len() > 0).all()


@needs_estate
@needs_guidance
def test_every_row_says_how_its_figure_was_produced():
    table = shortlist.build(limit=20, progress=lambda message: None)
    assert (table["how_this_figure_was_produced"].str.len() > 0).all()


@needs_estate
@needs_guidance
def test_the_shortlist_carries_no_prediction():
    """The forecasting experiment found nothing worth shipping, so nothing ships."""
    table = shortlist.build(limit=5, progress=lambda message: None)
    assert not any("predict" in column or "forecast" in column for column in table.columns)


@needs_estate
@needs_guidance
def test_funding_stops_when_the_budget_runs_out():
    table = shortlist.build(limit=50, progress=lambda message: None)
    funded = table[table["funded_at_a_tenth_of_the_backlog"]]
    assert len(funded) < len(table)
