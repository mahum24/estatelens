"""Five figures, drawn from the result files and nothing else."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
REPORTS = ROOT / "reports"

INK = "#1d2b36"
MUTED = "#8a9aa6"
ACCENT = "#2f6f8f"
WARM = "#c08a3e"
ALERT = "#a8423f"
PALE = "#dfe6ea"

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "font.size": 9,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
    }
)


def _money(value, _=None):
    if abs(value) >= 1e9:
        return f"£{value / 1e9:.1f}bn"
    if abs(value) >= 1e6:
        return f"£{value / 1e6:.0f}m"
    return f"£{value:,.0f}"


def backlog_growth(report: dict) -> None:
    """Eleven years of national backlog, which is the reason for the project."""
    sys.path.insert(0, str(ROOT / "src"))
    from estatelens.estate import sites
    from estatelens.prioritise import BANDS, COLUMNS

    frame = sites()
    totals = frame.groupby("year")[[COLUMNS[b] for b in BANDS]].sum()

    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    colours = {"high": ALERT, "significant": WARM, "moderate": ACCENT, "low": MUTED}
    for band in BANDS:
        axes[0].plot(
            totals.index,
            totals[COLUMNS[band]],
            marker="o",
            markersize=3,
            color=colours[band],
            label=f"{band} risk",
            linewidth=1.8 if band == "high" else 1.2,
        )
    axes[0].set_title("What the estate owes, by risk band", loc="left", fontsize=10)
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(_money))
    axes[0].tick_params(axis="x", rotation=45)
    axes[0].legend(frameon=False, fontsize=8)

    rates = report["growth_rates"]
    bands = list(rates)
    values = [(rates[b] - 1) * 100 for b in bands]
    axes[1].bar(bands, values, color=[colours[b] for b in bands])
    axes[1].set_title("Annual growth, measured per band", loc="left", fontsize=10)
    axes[1].set_ylabel("per cent a year")
    for index, value in enumerate(values):
        axes[1].text(index, value + 0.3, f"{value:.1f}%", ha="center", fontsize=8, color=INK)
    axes[1].set_ylim(0, max(values) * 1.25)

    figure.tight_layout()
    figure.savefig(REPORTS / "backlog_growth.png")
    plt.close(figure)


def vision(report: dict) -> None:
    """Does either method travel between domains?"""
    frame = pd.read_csv(REPORTS / "vision_runs.csv")
    cells = frame.groupby(["method", "trained_on", "tested_on"])["dice"].mean().reset_index()
    methods = sorted(cells["method"].unique())
    domains = sorted(cells["tested_on"].unique())

    figure, axes = plt.subplots(1, len(methods) + 1, figsize=(3.4 * (len(methods) + 1), 3.4))
    for index, method in enumerate(methods):
        grid = np.zeros((len(domains), len(domains)))
        for row, trained in enumerate(domains):
            for column, tested in enumerate(domains):
                match = cells[
                    (cells["method"] == method)
                    & (cells["trained_on"] == trained)
                    & (cells["tested_on"] == tested)
                ]
                grid[row, column] = match["dice"].iloc[0] if len(match) else np.nan
        image = axes[index].imshow(grid, cmap="Blues", vmin=0, vmax=max(0.5, np.nanmax(grid)))
        axes[index].set_xticks(range(len(domains)), domains)
        axes[index].set_yticks(range(len(domains)), domains)
        axes[index].set_xlabel("tested on")
        if index == 0:
            axes[index].set_ylabel("trained on")
        axes[index].set_title(method, loc="left", fontsize=10)
        for row in range(len(domains)):
            for column in range(len(domains)):
                axes[index].text(
                    column,
                    row,
                    f"{grid[row, column]:.3f}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if grid[row, column] > np.nanmax(grid) * 0.6 else INK,
                )

    last = axes[-1]
    inside = report["vision"]["in_domain_dice"]
    across = report["vision"]["cross_domain_dice"]
    positions = np.arange(len(methods))
    last.bar(positions - 0.18, [inside[m] for m in methods], 0.34, color=ACCENT, label="same domain")
    last.bar(positions + 0.18, [across[m] for m in methods], 0.34, color=PALE, label="other domain")
    last.set_xticks(positions, methods)
    last.set_ylabel("dice")
    last.set_title("What crossing domains costs", loc="left", fontsize=10)
    last.legend(frameon=False, fontsize=8)

    figure.tight_layout()
    figure.savefig(REPORTS / "vision.png")
    plt.close(figure)


def forecasting(report: dict) -> None:
    """Nothing beat repeating last year's number."""
    frame = pd.read_csv(REPORTS / "deterioration_runs.csv")
    populations = ["all sites", "reporting a backlog", "where the figure moved"]
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8))

    pivot = (
        frame[frame["population"] == "where the figure moved"]
        .groupby("method")["median_absolute_error"]
        .mean()
        .sort_values()
    )
    colours = [ALERT if name == "persistence" else MUTED for name in pivot.index]
    # Persistence and inflation land on the same number to the penny, which is
    # itself the finding, so the baseline is drawn first wherever they tie.
    pivot = pivot.sort_values(kind="stable")
    axes[0].barh(range(len(pivot)), pivot.to_numpy(), color=colours)
    axes[0].set_yticks(range(len(pivot)), pivot.index)
    axes[0].invert_yaxis()
    axes[0].xaxis.set_major_formatter(plt.FuncFormatter(_money))
    axes[0].set_title(
        "Median error on the sites whose figure moved", loc="left", fontsize=10
    )

    hits = (
        frame[frame["population"].isin(populations)]
        .groupby(["population", "method"])["top_decile_hit_rate"]
        .mean()
        .unstack()
    )
    hits = hits.reindex(populations)
    methods = list(hits.columns)
    # The baseline is the one the eye should find first; everything else is a
    # challenger and is drawn in the same muted tone so the comparison is with
    # the baseline rather than between challengers.
    shades = {"persistence": ALERT}
    others = [ACCENT, WARM, MUTED, PALE]
    for method in methods:
        if method != "persistence":
            shades[method] = others[len(shades) - 1] if len(shades) - 1 < len(others) else MUTED
    width = 0.8 / len(methods)
    for index, method in enumerate(methods):
        axes[1].bar(
            np.arange(len(hits)) + index * width - 0.4 + width / 2,
            hits[method].to_numpy(),
            width,
            label=method,
            color=shades[method],
        )
    axes[1].set_xticks(range(len(hits)), [p.replace(" ", "\n") for p in hits.index], fontsize=8)
    axes[1].set_ylabel("share of next year's worst decile found")
    axes[1].set_title("Finding the sites that matter", loc="left", fontsize=10)
    axes[1].set_ylim(0, max(1.0, float(hits.to_numpy().max()) * 1.35))
    axes[1].legend(frameon=False, fontsize=7, ncol=2, loc="upper center")

    figure.tight_layout()
    figure.savefig(REPORTS / "forecasting.png")
    plt.close(figure)


def budget(report: dict) -> None:
    """Where the choice of allocation rule starts to matter."""
    frame = pd.read_csv(REPORTS / "prioritise_runs.csv")
    chosen = frame[(frame["weighting"] == "as published") & (frame["mobilisation"] > 0)]
    pivot = (
        chosen.groupby(["budget_share", "policy"])["weighted_backlog_left"].mean().unstack()
    )

    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for policy in pivot.columns:
        style = "-" if policy in {"by avoided growth", "worst site first"} else "--"
        axes[0].plot(
            pivot.index * 100,
            pivot[policy],
            style,
            marker="o",
            markersize=3,
            linewidth=1.8 if style == "-" else 1.0,
            label=policy,
        )
    axes[0].set_xlabel("annual budget, as a share of standing high-risk backlog (%)")
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(_money))
    axes[0].set_title("Weighted backlog left after five years", loc="left", fontsize=10)
    axes[0].legend(frameon=False, fontsize=7)

    exposure = (
        chosen.groupby(["budget_share", "policy"])["sites_still_carrying_high_risk"]
        .mean()
        .unstack()
    )
    for policy in exposure.columns:
        axes[1].plot(
            exposure.index * 100,
            exposure[policy],
            marker="o",
            markersize=3,
            linewidth=1.4,
            label=policy,
        )
    axes[1].set_xlabel("annual budget (%)")
    axes[1].set_ylabel("sites still carrying high risk")
    axes[1].set_title("How many sites are left exposed", loc="left", fontsize=10)
    axes[1].legend(frameon=False, fontsize=7)

    figure.tight_layout()
    figure.savefig(REPORTS / "budget.png")
    plt.close(figure)


def retrieval(report: dict) -> None:
    """Retrieval quality, and the gap abstention relies on."""
    from estatelens import advice

    retriever = advice.Retriever()
    inside = [
        retriever.confidence(query)
        for query in (advice._query_from(p) for p in retriever.rows)
        if query is not None
    ]
    outside = [retriever.confidence(query) for query in advice.OUT_OF_CORPUS]
    threshold = report["retrieval"]["calibration"]["threshold"]

    figure, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    methods = report["retrieval"]["by_method"]
    # The stronger retriever gets the stronger colour, whichever it turns out
    # to be. Colouring by alphabetical order put the winner in the pale tone.
    winner = report["retrieval"]["better_retriever"]
    names = sorted(methods, key=lambda name: name != winner)
    measures = ["recall_at_1", "recall_at_5", "mean_reciprocal_rank"]
    width = 0.35
    for index, method in enumerate(names):
        axes[0].bar(
            np.arange(len(measures)) + index * width - width / 2,
            [methods[method][m] for m in measures],
            width,
            label=method,
            color=ACCENT if method == winner else PALE,
        )
    axes[0].set_xticks(range(len(measures)), ["recall@1", "recall@5", "MRR"])
    axes[0].set_title("Finding the passage a question came from", loc="left", fontsize=10)
    axes[0].legend(frameon=False, fontsize=8)

    axes[1].hist(inside, bins=20, color=ACCENT, alpha=0.85, label="questions the guidance covers")
    axes[1].hist(outside, bins=20, color=ALERT, alpha=0.85, label="questions it does not")
    axes[1].axvline(threshold, color=INK, linestyle="--", linewidth=1.2)
    axes[1].text(threshold, axes[1].get_ylim()[1] * 0.9, f" threshold {threshold:.2f}", fontsize=8)
    axes[1].set_xlabel("confidence")
    axes[1].set_title("When to answer and when to decline", loc="left", fontsize=10)
    axes[1].legend(frameon=False, fontsize=8)

    figure.tight_layout()
    figure.savefig(REPORTS / "retrieval.png")
    plt.close(figure)


def main() -> None:
    report = json.loads((REPORTS / "report.json").read_text())
    backlog_growth(report)
    forecasting(report)
    budget(report)
    retrieval(report)
    if (REPORTS / "vision_runs.csv").exists():
        vision(report)
    print(f"charts written to {REPORTS}")


if __name__ == "__main__":
    main()
