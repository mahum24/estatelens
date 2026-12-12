"""What a surveyor actually receives: a ranked list, the evidence, and a citation.

This is the part that makes the other four modules a product rather than four
experiments. It takes the most recent estate returns, applies the allocation
rule that won the simulation at a realistic budget, and writes one row per site
carrying the figures the ranking was based on, the band the money would clear,
and the guidance passage that supports the recommended action.

Three things are deliberate.

The output names its evidence. Every row carries the backlog figures it was
ranked on and a citation to published guidance, so a surveyor can disagree with
a specific number rather than with a score.

It records how the figure was produced. The returns say whether a site's
backlog was surveyed under the risk-adjusted guidance or estimated, and a row
resting on an estimate is labelled as one rather than ranked beside a surveyed
figure as though they were equivalent.

It carries no prediction. The forecasting experiment found nothing that beat
repeating last year's number, so the shortlist ranks on what was reported, not
on a model output that would have to be explained and could not be defended.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import advice
from .prioritise import BANDS, BUDGET_SHARE, COLUMNS, WEIGHTS, growth_rates
from .estate import sites

#: How many sites a surveying practice would work through in a planning round.
SHORTLIST = 50

#: What to recommend for each band, and the question asked of the guidance to
#: support it. The wording is the surveyor's; the citation comes from retrieval.
ACTIONS = {
    "high": (
        "Fund now. Risk of imminent failure or breach.",
        "how should urgent maintenance works be prioritised and funded",
    ),
    "significant": (
        "Schedule within the planned programme.",
        "what should a planned maintenance programme include",
    ),
    "moderate": (
        "Hold on the condition register and resurvey.",
        "how often should condition surveys be carried out",
    ),
    "low": (
        "Monitor. No action this cycle.",
        "how should the condition of the estate be recorded and monitored",
    ),
}


def _provenance(row: pd.Series) -> str:
    """Whether this site's figure was surveyed or estimated, in its own words."""
    method = str(row.get("backlog_method") or "").strip()
    surveyed = str(row.get("surveyed_share") or "").strip()
    if not method and not surveyed:
        return "the return does not say how this figure was produced"
    parts = []
    if method:
        parts.append(method)
    if surveyed:
        parts.append(f"{surveyed} of floor area surveyed under the risk-adjusted guidance")
    return "; ".join(parts)


def build(limit: int = SHORTLIST, progress=print) -> pd.DataFrame:
    frame = sites()
    latest = int(frame["year_start"].max())
    current = frame[frame["year_start"] == latest].copy()
    current = current.dropna(subset=[COLUMNS["high"]])

    rates = growth_rates(frame)
    budget = current[COLUMNS["high"]].sum() * BUDGET_SHARE

    # The rule that won the simulation at this budget: worst high-risk figure
    # first. At a tenth of the standing backlog it is not merely a convention,
    # it is the rule that leaves the least weighted work behind.
    current = current.sort_values(COLUMNS["high"], ascending=False)
    running = current[COLUMNS["high"]].cumsum()
    current["funded_this_round"] = running <= budget
    current["cumulative_cost"] = running

    retriever = advice.Retriever()
    threshold = advice.calibrate(retriever)["threshold"]
    cited: dict[str, dict] = {}
    for band, (_, question) in ACTIONS.items():
        answer = advice.advise(question, retriever, threshold=threshold)
        cited[band] = answer["lines"][0] if answer["answered"] and answer["lines"] else {}
        progress(f"  cited guidance for {band} risk: {'found' if cited[band] else 'none'}")

    rows = []
    for _, site in current.head(limit).iterrows():
        band = next(
            (b for b in BANDS if float(site.get(COLUMNS[b]) or 0) > 0), "low"
        )
        action, question = ACTIONS[band]
        citation = cited.get(band, {})
        rows.append(
            {
                "rank": len(rows) + 1,
                "site_code": site["site_code"],
                "site_name": site.get("site_name"),
                "trust": site.get("trust_name"),
                "site_type": site.get("site_type"),
                "year": site["year"],
                "floor_area_m2": site.get("floor_area"),
                "mean_build_year": round(float(site.get("mean_build_year") or np.nan), 1)
                if pd.notna(site.get("mean_build_year"))
                else None,
                "high_risk_backlog": site.get(COLUMNS["high"]),
                "significant_risk_backlog": site.get(COLUMNS["significant"]),
                "moderate_risk_backlog": site.get(COLUMNS["moderate"]),
                "low_risk_backlog": site.get(COLUMNS["low"]),
                "weighted_backlog": sum(
                    WEIGHTS[b] * float(site.get(COLUMNS[b]) or 0) for b in BANDS
                ),
                "worst_band_present": band,
                "recommended_action": action,
                "funded_at_a_tenth_of_the_backlog": bool(site["funded_this_round"]),
                "how_this_figure_was_produced": _provenance(site),
                "guidance_says": citation.get("sentence", ""),
                "guidance_citation": citation.get("citation", ""),
            }
        )
    return pd.DataFrame(rows)


def write(folder: Path, limit: int = SHORTLIST, progress=print) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    table = build(limit=limit, progress=progress)
    path = folder / "shortlist.csv"
    table.to_csv(path, index=False)
    return {
        "rows": len(table),
        "path": str(path.relative_to(folder.parent)),
        "funded_this_round": int(table["funded_at_a_tenth_of_the_backlog"].sum()),
        "high_risk_on_the_list": float(table["high_risk_backlog"].sum()),
        # The returns describe their own method in free text, and the words
        # that matter are the ones the trusts actually use: a "Formal 6 facet
        # survey" is a measurement, a "Desktop exercise" is an estimate, and
        # ranking the two as though they were the same figure is the mistake
        # this column exists to prevent.
        "rows_resting_on_an_estimate": int(
            table["how_this_figure_was_produced"]
            .str.contains(
                "desktop|internal|estimate|partial|does not say", case=False, regex=True
            )
            .sum()
        ),
        "rows_from_a_formal_survey": int(
            table["how_this_figure_was_produced"]
            .str.contains("formal", case=False, regex=True)
            .sum()
        ),
        "every_row_carries_a_citation": bool((table["guidance_citation"] != "").all()),
    }
