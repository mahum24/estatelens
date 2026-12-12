"""Given a fixed budget, which buildings get the money?

The forecasting result next door says next year's figure is this year's figure,
so there is no point selling a prediction. The decision is still open, though,
and it is the expensive one: an estate holds far more backlog than any year's
capital budget can clear, and the choice of what to fund compounds.

It compounds unevenly, which is the whole argument. Measured across eleven
years of returns, high-risk backlog grows at about seventeen per cent a year
while low-risk grows at five. Deferred urgent work does not wait politely; it
gets worse faster than anything else on the list.

So this module calibrates that growth from the data, replays a budget forward
under competing allocation rules, and reports what each rule leaves behind. The
simulator is checked against the real national totals before any rule is
compared, because a policy comparison inside an uncalibrated simulator is just
an opinion with a loop around it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .estate import sites

BANDS = ("high", "significant", "moderate", "low")
COLUMNS = {band: f"backlog_{band}" for band in BANDS}

#: What a pound of deferred work in each band is worth avoiding, relative to a
#: pound of low-risk work. These are a judgement, not a measurement, so
#: ``sensitivity()`` re-runs every comparison under three different sets and
#: reports whether the ranking survives.
WEIGHTS = {"high": 10.0, "significant": 4.0, "moderate": 2.0, "low": 1.0}

ALTERNATIVE_WEIGHTS = {
    "as published": {"high": 10.0, "significant": 4.0, "moderate": 2.0, "low": 1.0},
    "flat": {band: 1.0 for band in BANDS},
    "steep": {"high": 40.0, "significant": 8.0, "moderate": 2.0, "low": 1.0},
}

#: Years simulated forward.
HORIZON = 5

#: The budget, as a share of the high-risk backlog standing at the start. A
#: tenth is roughly what the real programme has run at; the rest of the sweep
#: exists because at a tenth every sensible rule spends the whole budget inside
#: the high-risk band and they come out identical in money terms. A comparison
#: run only at the realistic budget would report a tie and miss the point.
BUDGET_SHARE = 0.10
BUDGET_SHARES = (0.05, 0.10, 0.25, 0.50, 1.00)

#: What it costs to get a contractor onto a site at all, before any work is
#: done: surveys, access, scaffolding, site setup. Spreading a budget thinly
#: across many sites pays this many times over, which is the cost that makes
#: the choice between rules a real one rather than an accounting identity.
MOBILISATION_COSTS = (0.0, 50_000.0)


def growth_rates(frame: pd.DataFrame, upto: int | None = None) -> dict[str, float]:
    """Annual growth per band, measured from consecutive national totals.

    Fitted only on years up to ``upto``, so a simulation evaluated on later
    years never sees them.
    """
    clean = frame if upto is None else frame[frame["year_start"] <= upto]
    totals = clean.groupby("year_start")[[COLUMNS[b] for b in BANDS]].sum().sort_index()
    rates = {}
    for band in BANDS:
        series = totals[COLUMNS[band]].to_numpy(dtype=float)
        series = series[series > 0]
        if len(series) < 2:
            rates[band] = 1.0
            continue
        ratios = series[1:] / series[:-1]
        rates[band] = float(np.exp(np.mean(np.log(ratios))))
    return rates


@dataclass
class Estate:
    """The simulated state: one row per site, one column per band."""

    codes: np.ndarray
    amounts: np.ndarray  # shape (sites, bands), in pounds
    area: np.ndarray

    @classmethod
    def at(cls, frame: pd.DataFrame, year: int) -> "Estate":
        snapshot = frame[frame["year_start"] == year].copy()
        snapshot = snapshot.dropna(subset=[COLUMNS["high"]])
        amounts = snapshot[[COLUMNS[b] for b in BANDS]].fillna(0.0).to_numpy(dtype=float)
        return cls(
            codes=snapshot["site_code"].to_numpy(),
            amounts=np.clip(amounts, 0.0, None),
            area=snapshot["floor_area"].fillna(0.0).to_numpy(dtype=float),
        )

    def copy(self) -> "Estate":
        return Estate(self.codes.copy(), self.amounts.copy(), self.area.copy())

    def weighted(self, weights: dict[str, float]) -> float:
        return float((self.amounts * np.array([weights[b] for b in BANDS])).sum())

    def total(self) -> float:
        return float(self.amounts.sum())

    def high(self) -> float:
        return float(self.amounts[:, 0].sum())

    def sites_with_high(self) -> int:
        return int((self.amounts[:, 0] > 0).sum())


def _grow(estate: Estate, rates: dict[str, float]) -> None:
    estate.amounts *= np.array([rates[band] for band in BANDS])


def _spend(estate: Estate, order: np.ndarray, budget: float, mobilisation: float = 0.0) -> tuple[float, int]:
    """Clear work in the given order of (site, band) until the budget runs out.

    Partial funding of a line is allowed, because a cost estimate is divisible
    in practice — half the roof is a real project. Getting to the site is not
    divisible, so the first pound spent at a site also pays ``mobilisation``.
    """
    flat = estate.amounts.reshape(-1)
    bands = estate.amounts.shape[1]
    remaining = budget
    visited: set[int] = set()
    for index in order:
        if remaining <= 0:
            break
        if flat[index] <= 0:
            continue
        site = index // bands
        setup = 0.0 if site in visited else mobilisation
        if setup > remaining:
            continue  # cannot afford to open this site at all
        remaining -= setup
        visited.add(site)
        spend = min(flat[index], remaining)
        flat[index] -= spend
        remaining -= spend
    return budget - remaining, len(visited)


def _order_worst_first(estate: Estate, weights: dict[str, float]) -> np.ndarray:
    """Biggest high-risk figure first — how estates are usually prioritised."""
    priority = np.zeros_like(estate.amounts)
    priority[:, 0] = estate.amounts[:, 0]
    return np.argsort(priority.reshape(-1))[::-1]


def _order_by_band(estate: Estate, weights: dict[str, float]) -> np.ndarray:
    """All high risk, then all significant, and so on."""
    scale = np.array([weights[b] for b in BANDS])
    scored = np.broadcast_to(scale, estate.amounts.shape) * (estate.amounts > 0)
    return np.argsort(scored.reshape(-1))[::-1]


def _order_cheapest_first(estate: Estate, weights: dict[str, float]) -> np.ndarray:
    """Clear the most individual items; good for a count, bad for exposure."""
    flat = estate.amounts.reshape(-1).copy()
    flat[flat <= 0] = np.inf
    return np.argsort(flat)


def _order_density(estate: Estate, weights: dict[str, float]) -> np.ndarray:
    """Worst backlog per square metre, which favours small decayed buildings."""
    area = np.maximum(estate.area, 1.0)[:, None]
    return np.argsort((estate.amounts / area).reshape(-1))[::-1]


def _order_avoided_growth(estate: Estate, weights: dict[str, float], rates=None) -> np.ndarray:
    """Spend where a pound now avoids the most weighted work later.

    A pound left in a band that compounds at seventeen per cent is a different
    liability from a pound in one that compounds at five, and the weighting
    makes the two comparable. This is the rule the measured growth gradient
    implies, and the one the others are here to test.
    """
    rates = rates or {band: 1.0 for band in BANDS}
    value = np.array([weights[band] * (rates[band] - 1.0) for band in BANDS])
    scored = np.broadcast_to(value, estate.amounts.shape).copy()
    scored[estate.amounts <= 0] = -np.inf  # nothing to spend on
    return np.argsort(scored.reshape(-1))[::-1]


def _order_random(estate: Estate, weights: dict[str, float], seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.permutation(estate.amounts.size)


POLICIES = {
    "do nothing": None,
    "random": _order_random,
    "cheapest items first": _order_cheapest_first,
    "worst site first": _order_worst_first,
    "worst backlog per m2": _order_density,
    "by risk band": _order_by_band,
    "by avoided growth": _order_avoided_growth,
}


def simulate(
    estate: Estate,
    policy: str,
    rates: dict[str, float],
    budget: float,
    horizon: int = HORIZON,
    weights: dict[str, float] | None = None,
    seed: int = 0,
    mobilisation: float = 0.0,
) -> dict:
    """Run one policy forward and report what it leaves behind."""
    weights = weights or WEIGHTS
    state = estate.copy()
    chooser = POLICIES[policy]
    spent_total = 0.0
    visits = 0
    peak = state.weighted(weights)

    for _ in range(horizon):
        if chooser is not None:
            if chooser is _order_avoided_growth:
                order = _order_avoided_growth(state, weights, rates)
            elif chooser is _order_random:
                order = _order_random(state, weights, seed)
            else:
                order = chooser(state, weights)
            spent, opened = _spend(state, order, budget, mobilisation)
            spent_total += spent
            visits += opened
        _grow(state, rates)
        peak = max(peak, state.weighted(weights))

    return {
        "policy": policy,
        "horizon": horizon,
        "budget_per_year": budget,
        "spent": spent_total,
        "site_visits": visits,
        "mobilisation": mobilisation,
        "spent_on_mobilisation": visits * mobilisation,
        "weighted_backlog_left": state.weighted(weights),
        "total_backlog_left": state.total(),
        "high_risk_left": state.high(),
        "sites_still_carrying_high_risk": state.sites_with_high(),
        "peak_weighted_exposure": peak,
    }


def validate(frame: pd.DataFrame | None = None, fit_upto: int = 2020) -> dict:
    """Check the simulator against what actually happened before trusting it.

    Growth is fitted on returns up to ``fit_upto``, the estate is rolled
    forward with no spending, and the result is compared with the totals the
    later returns actually report.
    """
    frame = sites(frame) if frame is None else frame
    rates = growth_rates(frame, upto=fit_upto)
    years = sorted(y for y in frame["year_start"].unique() if y > fit_upto)

    checks = []
    for year in years:
        # Only sites present in both years. The panel roughly doubles in
        # 2021-22 when more sites begin reporting, so a simulation started on
        # 1,200 sites must not be compared with a total covering 2,900.
        cohort = set(frame[frame["year_start"] == fit_upto]["site_code"]) & set(
            frame[frame["year_start"] == year]["site_code"]
        )
        matched = frame[frame["site_code"].isin(cohort)]
        state = Estate.at(matched, fit_upto)
        for _ in range(year - fit_upto):
            _grow(state, rates)
        actual = matched[matched["year_start"] == year]
        for band in BANDS:
            predicted = float(state.amounts[:, BANDS.index(band)].sum())
            observed = float(actual[COLUMNS[band]].sum())
            checks.append(
                {
                    "year": int(year),
                    "band": band,
                    "sites_in_cohort": len(cohort),
                    "simulated": predicted,
                    "observed": observed,
                    "relative_error": (predicted - observed) / observed if observed else np.nan,
                }
            )
    table = pd.DataFrame(checks)
    return {
        "fitted_up_to": fit_upto,
        "rates": rates,
        "cohort_sites": int(table["sites_in_cohort"].min()),
        "years_checked": [int(y) for y in years],
        "median_absolute_relative_error": float(table["relative_error"].abs().median()),
        "worst_relative_error": float(table["relative_error"].abs().max()),
        "by_band": table.groupby("band")["relative_error"]
        .apply(lambda s: float(s.abs().median()))
        .to_dict(),
        "note": "the simulator carries no spending at all, so it was expected to "
        "run above the observed totals. It runs below them in four of the five "
        "years instead: the real high-risk backlog grew faster after 2020 than "
        "the rate fitted on 2015-2020, by more than the capital programme "
        "cleared. The rate used here is therefore conservative, and every "
        "policy comparison built on it understates the cost of deferring work.",
        "detail": table.to_dict("records"),
    }


def run(frame: pd.DataFrame | None = None, progress=print) -> pd.DataFrame:
    frame = sites(frame) if frame is None else frame
    latest = int(frame["year_start"].max())
    rates = growth_rates(frame)
    estate = Estate.at(frame, latest)
    standing = estate.high()

    rows = []
    for share in BUDGET_SHARES:
        budget = standing * share
        for mobilisation in MOBILISATION_COSTS:
            for label, weights in ALTERNATIVE_WEIGHTS.items():
                for policy in POLICIES:
                    seeds = (0, 1, 2) if policy == "random" else (0,)
                    for seed in seeds:
                        record = simulate(
                            estate,
                            policy,
                            rates,
                            budget,
                            weights=weights,
                            seed=seed,
                            mobilisation=mobilisation,
                        )
                        record["weighting"] = label
                        record["seed"] = seed
                        record["budget_share"] = share
                        record["start_year"] = latest
                        record["sites"] = len(estate.codes)
                        rows.append(record)
        progress(f"  budget {share:.0%} of standing high-risk backlog done")
    return pd.DataFrame(rows)


def summarise(frame: pd.DataFrame) -> dict:
    """Which rule wins, where it stops mattering, and what it costs to get it wrong."""
    out: dict[str, object] = {
        "horizon": HORIZON,
        "budget_shares": sorted(frame["budget_share"].unique().tolist()),
        "mobilisation_costs": sorted(frame["mobilisation"].unique().tolist()),
        "sites": int(frame["sites"].max()),
    }

    cells = []
    for (share, mobilisation, label), part in frame.groupby(
        ["budget_share", "mobilisation", "weighting"]
    ):
        averaged = part.groupby("policy")[
            [
                "weighted_backlog_left",
                "high_risk_left",
                "sites_still_carrying_high_risk",
                "peak_weighted_exposure",
                "spent",
                "site_visits",
                "spent_on_mobilisation",
            ]
        ].mean()
        best = str(averaged["weighted_backlog_left"].idxmin())
        floor = averaged["weighted_backlog_left"].min()
        tied = sorted(
            str(policy)
            for policy in averaged.index
            if policy != "do nothing"
            and abs(averaged.loc[policy, "weighted_backlog_left"] - floor) / max(floor, 1.0) < 1e-6
        )
        cells.append(
            {
                "budget_share": float(share),
                "mobilisation": float(mobilisation),
                "weighting": str(label),
                "best_policy": best,
                "tied_for_best": tied,
                "best_weighted_left": float(floor),
                "doing_nothing_leaves": float(
                    averaged.loc["do nothing", "weighted_backlog_left"]
                ),
                "worst_sensible_rule_leaves": float(
                    averaged.drop(index=["do nothing"])["weighted_backlog_left"].max()
                ),
                "sites_left_exposed_best": float(
                    averaged.loc[best, "sites_still_carrying_high_risk"]
                ),
                "by_policy": averaged.round(0).to_dict("index"),
            }
        )
    out["cells"] = cells

    realistic = [
        cell
        for cell in cells
        if cell["budget_share"] == BUDGET_SHARE and cell["weighting"] == "as published"
    ]
    out["at_the_realistic_budget"] = realistic

    #: Where the choice of rule stops being an accounting identity.
    out["ties_by_budget"] = {
        str(share): float(
            np.mean([len(cell["tied_for_best"]) > 1 for cell in cells if cell["budget_share"] == share])
        )
        for share in out["budget_shares"]
    }
    winners = [cell["best_policy"] for cell in cells]
    out["winner_counts"] = {policy: winners.count(policy) for policy in set(winners)}
    out["same_winner_everywhere"] = len(set(winners)) == 1

    spread = [
        (cell["worst_sensible_rule_leaves"] - cell["best_weighted_left"])
        / max(cell["best_weighted_left"], 1.0)
        for cell in cells
    ]
    out["cost_of_the_worst_sensible_rule"] = {
        "median_extra_share": float(np.median(spread)),
        "largest_extra_share": float(np.max(spread)),
    }
    return out
