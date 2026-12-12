"""Can next year's high-risk backlog be predicted from this year's return?

The evaluation is rolling origin: fit on every year up to T, predict T+1, step
forward, repeat. A site's future is never in its own training set and no year
is ever predicted from a later one. Random cross-validation on a panel like
this would score far better and mean nothing.

Three baselines are kept in the comparison, and the strongest of them is
deliberately a hard one. Backlog is sticky: a site with four million pounds of
high-risk work this year has roughly that next year, so simply repeating the
current figure is a strong forecast and any model that cannot beat it is not
worth deploying. The result is reported either way.

Two things are scored, because they are not the same question:

*How much?* Absolute error in pounds, which is what a finance director asks.

*Which ones?* How many of next year's genuinely worst sites appear in the
model's own worst list — which is what the product actually does.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .estate import panel, sites

#: Earliest year used as a forecast origin. Before this the panel covers only
#: about 1,200 sites a year and the field coverage is patchy.
FIRST_ORIGIN = 2019

#: The sites a prioritisation tool would actually put in front of a surveyor.
TOP_SHARE = 0.10

FEATURES = (
    "backlog_high",
    "backlog_high_previous",
    "backlog_high_two_back",
    "trust_backlog_high_median",
    "trust_sites",
    "site_volatility",
    "backlog_significant",
    "backlog_moderate",
    "backlog_low",
    "backlog_total",
    "floor_area",
    "mean_build_year",
    "unsuitable_share",
    "maintenance_spend",
    "backlog_per_m2",
    "high_share_of_total",
    "years_observed",
    "backlog_change",
)


def features(frame: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per site-year, with next year's high-risk backlog attached."""
    clean = sites(frame).copy()
    clean = clean.sort_values(["site_code", "year_start"])

    clean["backlog_per_m2"] = clean["backlog_total"] / clean["floor_area"].replace(0, np.nan)
    clean["high_share_of_total"] = clean["backlog_high"] / clean["backlog_total"].replace(0, np.nan)
    clean["years_observed"] = clean.groupby("site_code").cumcount() + 1
    clean["backlog_change"] = clean.groupby("site_code")["backlog_high"].diff()
    clean["backlog_high_previous"] = clean.groupby("site_code")["backlog_high"].shift(1)
    clean["backlog_high_two_back"] = clean.groupby("site_code")["backlog_high"].shift(2)
    clean["site_volatility"] = (
        clean.groupby("site_code")["backlog_high"].rolling(3, min_periods=2).std()
        .reset_index(level=0, drop=True)
    )
    # A site sits inside a trust whose other sites are surveyed on the same cycle,
    # so the trust is informative about whether this site's figure is about to move.
    grouped = clean.groupby(["trust_name", "year"])["backlog_high"]
    clean["trust_backlog_high_median"] = grouped.transform("median")
    clean["trust_sites"] = grouped.transform("size")

    nxt = clean[["site_code", "year_start", "backlog_high"]].rename(
        columns={"backlog_high": "target", "year_start": "next_year"}
    )
    nxt["year_start"] = nxt["next_year"] - 1
    merged = clean.merge(
        nxt[["site_code", "year_start", "target"]], on=["site_code", "year_start"], how="inner"
    )
    return merged.dropna(subset=["target", "backlog_high", "floor_area"])


def _persistence(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Next year is this year. The one to beat."""
    return test["backlog_high"].to_numpy(dtype=float)


def _inflation(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """This year, scaled by how the typical site moved in the training years."""
    current = train["backlog_high"].replace(0, np.nan)
    ratio = (train["target"] / current).replace([np.inf, -np.inf], np.nan).dropna()
    factor = float(np.median(ratio)) if len(ratio) else 1.0
    return test["backlog_high"].to_numpy(dtype=float) * factor


def _trend(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """This year plus the site's own last move, which is often an overshoot."""
    change = test["backlog_change"].fillna(0.0).to_numpy(dtype=float)
    return np.maximum(test["backlog_high"].to_numpy(dtype=float) + change, 0.0)


def _boosted(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Gradient boosting on the log of the money, which is heavily skewed.

    Site type is one-hot encoded from the training years only; a type first
    seen at prediction time becomes all zeros rather than a new column, which
    is what would happen in deployment.
    """
    from sklearn.ensemble import HistGradientBoostingRegressor

    types = sorted(train["site_type"].dropna().unique())

    def matrix(frame: pd.DataFrame) -> np.ndarray:
        numeric = frame[list(FEATURES)].to_numpy(dtype=float)
        categorical = np.stack(
            [(frame["site_type"] == kind).to_numpy(dtype=float) for kind in types], axis=1
        ) if types else np.zeros((len(frame), 0))
        return np.hstack([numeric, categorical])

    model = HistGradientBoostingRegressor(
        max_depth=6, max_iter=300, learning_rate=0.06, random_state=0
    )
    model.fit(matrix(train), np.log1p(train["target"].to_numpy(dtype=float)))
    return np.expm1(model.predict(matrix(test))).clip(min=0.0)


def _boosted_change(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Gradient boosting anchored to persistence.

    The same model, asked a different question: not *what will the figure be*
    but *how far from this year's figure will it land*, on a log scale. It
    starts from the baseline's answer and can only move away from it where the
    training years give it a reason, which is the fair way to ask whether a
    model adds anything to repeating last year's number.
    """
    from sklearn.ensemble import HistGradientBoostingRegressor

    types = sorted(train["site_type"].dropna().unique())

    def matrix(frame: pd.DataFrame) -> np.ndarray:
        numeric = frame[list(FEATURES)].to_numpy(dtype=float)
        categorical = (
            np.stack([(frame["site_type"] == kind).to_numpy(dtype=float) for kind in types], axis=1)
            if types
            else np.zeros((len(frame), 0))
        )
        return np.hstack([numeric, categorical])

    anchor_train = np.log1p(train["backlog_high"].to_numpy(dtype=float))
    shift = np.log1p(train["target"].to_numpy(dtype=float)) - anchor_train

    model = HistGradientBoostingRegressor(
        max_depth=6, max_iter=300, learning_rate=0.06, random_state=0
    )
    model.fit(matrix(train), shift)
    anchor_test = np.log1p(test["backlog_high"].to_numpy(dtype=float))
    return np.expm1(anchor_test + model.predict(matrix(test))).clip(min=0.0)


METHODS = {
    "persistence": _persistence,
    "inflation": _inflation,
    "trend": _trend,
    "gradient boosting": _boosted,
    "gradient boosting on the change": _boosted_change,
}


def _top_hit_rate(truth: np.ndarray, prediction: np.ndarray, share: float = TOP_SHARE) -> float:
    """Of the worst sites next year, how many did this method's own list contain?"""
    count = max(1, int(len(truth) * share))
    actual = set(np.argsort(truth)[::-1][:count].tolist())
    chosen = set(np.argsort(prediction)[::-1][:count].tolist())
    return len(actual & chosen) / count


def run(progress=print) -> pd.DataFrame:
    table = features()
    origins = sorted(y for y in table["year_start"].unique() if y >= FIRST_ORIGIN)
    rows = []
    for origin in origins:
        train = table[table["year_start"] < origin]
        test = table[table["year_start"] == origin]
        if len(train) < 200 or len(test) < 50:
            progress(f"  origin {origin}: skipped, {len(train)} train and {len(test)} test rows")
            continue
        truth = test["target"].to_numpy(dtype=float)
        current = test["backlog_high"].to_numpy(dtype=float)
        populations = {
            "all sites": np.ones(len(test), dtype=bool),
            "reporting a backlog": current > 0,
            "where the figure moved": truth != current,
        }
        for name, method in METHODS.items():
            prediction = method(train, test)
            for population, keep in populations.items():
                if keep.sum() < 30:
                    continue
                error = np.abs(prediction[keep] - truth[keep])
                rows.append(
                    {
                        "origin": int(origin),
                        "predicting": int(origin) + 1,
                        "method": name,
                        "population": population,
                        "train_rows": int(len(train)),
                        "test_rows": int(keep.sum()),
                        "mean_absolute_error": float(error.mean()),
                        "median_absolute_error": float(np.median(error)),
                        "top_decile_hit_rate": _top_hit_rate(truth[keep], prediction[keep]),
                        "correlation": float(np.corrcoef(prediction[keep], truth[keep])[0, 1])
                        if np.std(prediction[keep]) > 0
                        else 0.0,
                    }
                )
            progress(
                f"  {origin}->{origin + 1} {name}: "
                + ", ".join(
                    f"{r['population']} median £{r['median_absolute_error']:,.0f} "
                    f"hit {r['top_decile_hit_rate']:.2f}"
                    for r in rows[-sum(1 for k in populations.values() if k.sum() >= 30):]
                )
            )
    return pd.DataFrame(rows)


def summarise(frame: pd.DataFrame) -> dict:
    """What won, per population, with ties called ties.

    A method counts as beating the baseline only if it is strictly better, and
    only if it is better in most of the years tested. On this panel the
    inflation baseline fits a factor of exactly 1.0 and so reproduces
    persistence to the penny; reporting that as a win would be an artefact of
    which name sorts first.
    """
    baseline = "persistence"
    out: dict[str, object] = {
        "origins": sorted(frame["origin"].unique().tolist()),
        "years_tested": int(frame["origin"].nunique()),
        "populations": {},
    }

    for population, part in frame.groupby("population"):
        by_method = part.groupby("method")[
            [
                "mean_absolute_error",
                "median_absolute_error",
                "top_decile_hit_rate",
                "correlation",
                "test_rows",
            ]
        ].mean()

        money = by_method["median_absolute_error"]
        ranking = by_method["top_decile_hit_rate"]
        wins, ties = {}, {}
        for method in by_method.index:
            if method == baseline:
                continue
            pivot = part.pivot(index="origin", columns="method", values="median_absolute_error")
            wins[method] = int((pivot[method] < pivot[baseline]).sum())
            ties[method] = int((pivot[method] == pivot[baseline]).sum())

        better_on_money = [
            method
            for method in wins
            if money[method] < money[baseline] and wins[method] > out["years_tested"] / 2
        ]
        better_on_ranking = [
            method for method in ranking.index
            if method != baseline and ranking[method] > ranking[baseline]
        ]

        out["populations"][population] = {
            "mean_rows_per_year": float(by_method["test_rows"].mean()),
            "by_method": by_method.drop(columns=["test_rows"]).round(4).to_dict("index"),
            "baseline": baseline,
            "baseline_median_error": float(money[baseline]),
            "baseline_hit_rate": float(ranking[baseline]),
            "years_each_method_beat_the_baseline": wins,
            "years_each_method_tied_the_baseline": ties,
            "beats_baseline_on_money": better_on_money,
            "beats_baseline_on_ranking": better_on_ranking,
            "anything_beat_the_baseline": bool(better_on_money or better_on_ranking),
        }

        if part["method"].nunique() >= 3:
            from scipy.stats import friedmanchisquare

            pivot = part.pivot(
                index="origin", columns="method", values="median_absolute_error"
            )
            try:
                statistic, p_value = friedmanchisquare(*[pivot[c] for c in pivot.columns])
                out["populations"][population]["friedman"] = {
                    "statistic": float(statistic),
                    "p_value": float(p_value),
                }
            except ValueError as error:
                out["populations"][population]["friedman"] = {"note": str(error)}

    headline = out["populations"].get("where the figure moved", {})
    out["headline"] = {
        "question": "on the sites whose figure actually moved, did anything beat "
        "simply repeating last year's number?",
        "answer": headline.get("anything_beat_the_baseline"),
        "beat_it_on_money": headline.get("beats_baseline_on_money"),
        "beat_it_on_ranking": headline.get("beats_baseline_on_ranking"),
    }
    return out
