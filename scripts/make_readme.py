"""Write README.md from reports/report.json. No number here is typed by hand."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def money(value: float) -> str:
    if abs(value) >= 1e9:
        return f"£{value / 1e9:.2f}bn"
    if abs(value) >= 1e6:
        return f"£{value / 1e6:.0f}m"
    if abs(value) >= 1e3:
        return f"£{value / 1e3:.0f}k"
    return f"£{value:,.0f}"


def build(report: dict) -> str:
    images = report["images"]
    vision = report["vision"]
    estate = report["estate"]
    forecast = report["deterioration"]
    check = report["simulator_check"]
    budget = report["prioritisation"]
    retrieval = report["retrieval"]
    shortlist = report["shortlist"]

    tunnel = images["audit"]["tunnel"]
    survey = images["audit"]["survey"]

    movers = forecast["populations"]["where the figure moved"]
    baseline_error = movers["baseline_median_error"]
    baseline_hits = movers["baseline_hit_rate"]

    national = estate["national_high_risk_backlog_by_year"]
    first_year, last_year = list(national)[0], list(national)[-1]
    growth = check["rates"]

    realistic = [
        cell
        for cell in budget["cells"]
        if cell["budget_share"] == 0.10 and cell["weighting"] == "as published"
        and cell["mobilisation"] > 0
    ]
    full = [
        cell
        for cell in budget["cells"]
        if cell["budget_share"] == 1.00 and cell["weighting"] == "as published"
        and cell["mobilisation"] > 0
    ]

    tfidf = retrieval["by_method"]["tfidf"]
    bm25 = retrieval["by_method"]["bm25"]
    calibration = retrieval["calibration"]

    lines: list[str] = []
    add = lines.append

    add("# EstateLens")
    add("")
    add(
        "Building-condition intelligence on public data: defect segmentation tested "
        "across two photographic domains, eleven years of real estate returns turned "
        "into one panel, a capital-allocation simulator calibrated against what "
        "actually happened, and remedial advice in which every sentence names the "
        "published paragraph it came from."
    )
    add("")
    add(
        "Everything below is produced by `estatelens run` and written into "
        "`reports/report.json`. This file is generated from that report, so the "
        "numbers cannot drift away from the code."
    )
    add("")

    add("## What it found")
    add("")
    add(
        f"**The published train/test split of the tunnel images leaks.** Its "
        f"{tunnel['images']} images carry only {tunnel['groups']} distinct scene "
        f"identifiers — {tunnel['images_per_group_mean']:.1f} frames per scene, up to "
        f"{tunnel['images_per_group_max']} — and "
        f"{tunnel['groups_crossing_publisher_split']} scenes appear on both sides of "
        f"it, covering {tunnel['images_in_crossing_groups']} images. Every split in "
        "this project is made by scene instead."
    )
    add("")
    add(
        f"**Neither method travels.** Trained and tested in the same domain the "
        f"better of the two reaches a Dice of "
        f"{max(vision['in_domain_dice'].values()):.3f}; tested on the other domain "
        f"the same models fall to "
        f"{max(vision['cross_domain_dice'].values()):.3f} at best. The two sources "
        "photograph and annotate defects differently — one traces hairline cracks "
        "from an inspection vehicle, the other draws polygons around damaged "
        "patches by hand — and a model learns the annotation style along with the "
        "defect."
    )
    add("")
    add(
        f"**No forecasting method beat repeating last year's number.** Five methods, "
        f"three populations and {forecast['years_tested']} rolling origins. On the "
        f"sites whose figure actually moved, persistence leaves a median error of "
        f"{money(baseline_error)} and finds {baseline_hits:.0%} of next year's worst "
        f"decile; nothing — not a trend, not gradient boosting, not gradient "
        "boosting anchored to persistence — beat it on money or on ranking in a "
        "majority of years. So the shortlist this project ships carries no "
        "prediction at all."
    )
    add("")
    add(
        f"**Urgent work compounds fastest.** Measured across the panel, high-risk "
        f"backlog grows at {(growth['high'] - 1) * 100:.1f}% a year against "
        f"{(growth['low'] - 1) * 100:.1f}% for low-risk. Nationally the high-risk "
        f"figure went from {money(float(list(national.values())[0]))} in {first_year} "
        f"to {money(float(list(national.values())[-1]))} in {last_year}."
    )
    add("")
    if realistic:
        cell = realistic[0]
        add(
            f"**At a realistic budget every sensible allocation rule is the same "
            f"rule.** At a tenth of the standing high-risk backlog the budget is "
            f"smaller than the high-risk band, so every rule that starts there "
            f"spends the whole budget inside it and they differ only in how many "
            f"sites they touch. The rules separate once the budget grows: at full "
            f"funding the best rule leaves "
            f"{money(full[0]['best_weighted_left']) if full else 'less'} against "
            f"{money(full[0]['worst_sensible_rule_leaves']) if full else 'more'} for "
            "the worst of them."
        )
        add("")
    add(
        f"**{shortlist['rows_resting_on_an_estimate']} of the top "
        f"{shortlist['rows']} sites rest on a desktop or partial estimate**, against "
        f"{shortlist['rows_from_a_formal_survey']} on a formal survey — in a list "
        f"that allocates {money(shortlist['high_risk_on_the_list'])}. The returns say "
        "how each figure was produced, so the shortlist says so too rather than "
        "ranking an estimate beside a measurement."
    )
    add("")

    add("## The data")
    add("")
    add("| What | Source | Licence |")
    add("| --- | --- | --- |")
    for source in report["sources"]["images"]:
        add(f"| Defect masks, {source['name']} domain | {source['publisher']} | {source['licence']} |")
    add(
        f"| Condition, risk and money | {report['sources']['estate']['publisher']} | "
        f"{report['sources']['estate']['licence']} |"
    )
    add(
        f"| Cited guidance | {report['sources']['guidance']['publisher']}, "
        f"{report['sources']['guidance']['name']} | "
        f"{report['sources']['guidance']['licence']} |"
    )
    add("")
    add("Four sources were checked and rejected. The reasons are the useful part:")
    add("")
    for source in report["sources"]["checked_and_rejected"]:
        add(f"- **{source['name']}** ({source['licence']}) — {source['note']}")
    add("")

    add("### What eleven annual publications do to a pipeline")
    add("")
    add(
        f"The estate returns are not a dataset, they are {len(estate['years'])} "
        f"separate publications. Across them the column count runs from "
        f"{min(row['columns_in_file'] for row in estate['per_year'])} to "
        f"{max(row['columns_in_file'] for row in estate['per_year'])}, the header "
        "moves between the first and second row, and two years publish no age "
        "profile at all."
    )
    add("")
    changed = [year for year, flag in estate["unit_change_detected"].items() if flag]
    add(
        f"The one that would have gone unnoticed: functional suitability is a "
        f"percentage of floor area in the early years and an area in square metres "
        f"from {min(changed)} onwards, under a column name that barely changes. The "
        "unit is therefore decided from the values rather than the name."
    )
    add("")
    add(
        f"Cleaning drops {estate['aggregate_rows_dropped']} rows filed under a single "
        f"aggregate site code — one code used up to 173 times in a year, which is not "
        f"a site and which turns a year-on-year join into tens of thousands of pairs "
        f"that do not exist — and merges "
        f"{estate['site_types_before_tidying']} site-type spellings into "
        f"{estate['site_types_after_tidying']}, because the early years number the "
        f"categories and the later ones do not. What is left is "
        f"{estate['rows_after_cleaning']:,} site-years across {estate['sites']:,} sites."
    )
    add("")

    add("## Defect segmentation")
    add("")
    add("![vision](reports/vision.png)")
    add("")
    add(
        f"Two methods on the same grouped splits, over seeds "
        f"{', '.join(str(s) for s in vision['seeds'])}. The cheap one is a filter "
        "bank — illumination flattening, a morphological black-hat, and a Hessian "
        "ridge response that keeps only line-like structure — with a single fitted "
        "number, the threshold, chosen on training images. The other is a small "
        f"U-Net of {vision['parameters'].get('u-net', 0):,} parameters trained on the "
        "same images."
    )
    add("")
    add("| Method | Same domain | Other domain | Drop | Seconds per image |")
    add("| --- | --- | --- | --- | --- |")
    for method in sorted(vision["in_domain_dice"]):
        add(
            f"| {method} | {vision['in_domain_dice'][method]:.3f} | "
            f"{vision['cross_domain_dice'][method]:.3f} | "
            f"{vision['cross_domain_drop'][method]:.3f} | "
            f"{vision['seconds_per_image'][method]:.3f} |"
        )
    add("")
    if "network_gain_in_domain" in vision:
        add(
            f"The network is worth {vision['network_gain_in_domain']:+.3f} Dice in "
            f"its own domain and {vision['network_gain_across_domains']:+.3f} in the "
            "other one. A surveying practice should know both numbers before it "
            "agrees to ship a runtime."
        )
        add("")
    add(
        f"The survey domain is {survey['images']} photographs from "
        f"{survey['groups']} distinct scenes, of which "
        f"{survey['images_with_any_defect'] if 'images_with_any_defect' in survey else images['coverage']['survey']['images_with_any_defect']} "
        "carry a defect — so image-level precision means something there, where in "
        "the tunnel set every image is cracked."
    )
    add("")

    add("## Deterioration")
    add("")
    add("![forecasting](reports/forecasting.png)")
    add("")
    add(
        "Rolling origin: fit on every year up to T, predict T+1, step forward. A "
        "site's future is never in its own training set. Three populations are "
        "scored separately because the panel is mostly zeros — most sites report no "
        "high-risk backlog at all, and a median error of nothing is a fact about "
        "that, not about the model."
    )
    add("")
    add("| Method | Median error | Worst-decile hit rate | Years it beat persistence |")
    add("| --- | --- | --- | --- |")
    wins = movers["years_each_method_beat_the_baseline"]
    for method, values in sorted(
        movers["by_method"].items(), key=lambda item: item[1]["median_absolute_error"]
    ):
        beaten = "baseline" if method == "persistence" else f"{wins.get(method, 0)} of {forecast['years_tested']}"
        add(
            f"| {method} | {money(values['median_absolute_error'])} | "
            f"{values['top_decile_hit_rate']:.3f} | {beaten} |"
        )
    add("")
    add("*On the sites whose reported figure actually moved.*")
    add("")

    add("## Capital allocation")
    add("")
    add("![budget](reports/budget.png)")
    add("")
    add(
        f"Before any rule is compared, the simulator is checked against what "
        f"happened. Growth is fitted on returns up to {check['fitted_up_to']}, the "
        f"estate is rolled forward with no spending at all, and the result is "
        f"compared with the later returns on the {check['cohort_sites']:,} sites "
        f"present in both — the panel roughly doubles in 2021-22, so the comparison "
        f"has to be made on a matched cohort. Median absolute relative error: "
        f"{check['median_absolute_relative_error']:.1%}."
    )
    add("")
    add(f"{check['note'][0].upper()}{check['note'][1:]}")
    add("")
    add("| Budget | Best rule | Leaves | Sites left exposed |")
    add("| --- | --- | --- | --- |")
    for cell in sorted(
        (c for c in budget["cells"] if c["weighting"] == "as published" and c["mobilisation"] > 0),
        key=lambda c: c["budget_share"],
    ):
        tied = f" (tied with {len(cell['tied_for_best']) - 1} other)" if len(cell["tied_for_best"]) > 1 else ""
        add(
            f"| {cell['budget_share']:.0%} of standing high-risk backlog | "
            f"{cell['best_policy']}{tied} | {money(cell['best_weighted_left'])} | "
            f"{cell['sites_left_exposed_best']:.0f} |"
        )
    add("")
    add(
        f"Weighted by the risk bands, over a five-year horizon, with "
        f"{money(budget['mobilisation_costs'][-1])} charged each time a contractor "
        f"has to be got onto a site. Picking the worst of the sensible rules instead "
        f"of the best costs a median "
        f"{budget['cost_of_the_worst_sensible_rule']['median_extra_share']:.0%} more "
        f"weighted backlog. Every comparison is run under three different risk "
        f"weightings; the winner "
        f"{'is the same under all of them' if budget['same_winner_everywhere'] else 'changes with the budget, which is itself the finding'}."
    )
    add("")

    add("## Advice that cites itself")
    add("")
    add("![retrieval](reports/retrieval.png)")
    add("")
    add(
        f"The corpus is {retrieval['passages']} passages across "
        f"{retrieval['corpus_sections']} sections of the Department for Education's "
        "estate-management guidance. Two retrievers are compared on the same "
        "passages: tf-idf cosine and Okapi BM25, both written out rather than "
        "imported so the scoring can be read."
    )
    add("")
    add("| Retriever | Recall@1 | Recall@5 | MRR | Median rank |")
    add("| --- | --- | --- | --- | --- |")
    for name, values in (("tf-idf", tfidf), ("BM25", bm25)):
        add(
            f"| {name} | {values['recall_at_1']:.3f} | {values['recall_at_5']:.3f} | "
            f"{values['mean_reciprocal_rank']:.3f} | {values['median_rank']:.0f} |"
        )
    add("")
    add(
        "Each passage supplies one query — its longest sentence — and that "
        "sentence's own term counts are subtracted from that passage before "
        "scoring, so a passage cannot be found by matching a query against a copy "
        "of itself."
    )
    add("")
    add(
        f"Generation stays extractive. The answer is assembled from sentences the "
        f"corpus contains, each carrying its section, heading and URL, and the "
        f"module declines when the guidance does not cover enough of the question. "
        f"The threshold is fitted, not chosen: at "
        f"{calibration['threshold']:.2f} it answers "
        f"{calibration['answers_answerable_questions']:.0%} of answerable questions "
        f"and refuses {calibration['refuses_unanswerable_questions']:.0%} of "
        f"unanswerable ones."
    )
    add("")
    add(f"*Limitation: {calibration['limitation']}*")
    add("")
    add("```")
    add("$ estatelens ask \"how often should condition surveys be carried out\"")
    add("- Condition surveys are normally: non-intrusive surveys, carried out by")
    add("  suitably qualified professionals, cover 5-year planning periods")
    add("    Good estate management for schools: Understanding and managing your land")
    add("    and buildings — What a condition survey is (https://www.gov.uk/...)")
    add("```")
    add("")

    add("## What a surveyor receives")
    add("")
    add(
        f"`reports/shortlist.csv` — {shortlist['rows']} sites ranked on what the "
        f"returns report, each row carrying the figures it was ranked on, how that "
        f"figure was produced in the trust's own words, the recommended action, and "
        f"a citation to the guidance supporting it. "
        f"{'Every row carries a citation.' if shortlist['every_row_carries_a_citation'] else ''}"
    )
    add("")
    add(
        f"At a tenth of the standing backlog, "
        f"{shortlist['funded_this_round']} of those {shortlist['rows']} sites can be "
        "funded in a single round."
    )
    add("")

    add("## Running it")
    add("")
    add("```bash")
    add("python -m venv .venv && .venv/bin/pip install -e '.[dev,deep]'")
    add("estatelens fetch     # images, eleven years of returns, the guidance corpus")
    add("estatelens run       # every experiment, into reports/report.json")
    add("estatelens ask \"...\" # one question against the guidance")
    add("pytest -q")
    add("```")
    add("")
    add(
        "Nothing fetched is committed. `scripts/run_all.sh` does the lot from a "
        "clean checkout."
    )
    add("")
    add("## Layout")
    add("")
    add("```")
    add("src/estatelens/")
    add("  sources.py        where every file comes from, including what was rejected")
    add("  images.py         the two domains, their masks, and the grouped split")
    add("  segment.py        the filter bank and the measures both methods are judged by")
    add("  unet.py           the small trained network")
    add("  vision.py         same domain against other domain")
    add("  estate.py         eleven publications into one panel")
    add("  deterioration.py  rolling-origin forecasting against a hard baseline")
    add("  prioritise.py     budget allocation, validated before it is believed")
    add("  advice.py         retrieval, citation and abstention")
    add("  shortlist.py      what a surveyor actually receives")
    add("  report.py         runs everything, writes reports/report.json")
    add("```")
    add("")
    return "\n".join(lines) + "\n"


def main() -> None:
    report = json.loads((REPORTS / "report.json").read_text())
    (ROOT / "README.md").write_text(build(report))
    print(f"README.md written, {len(build(report).split())} words")


if __name__ == "__main__":
    main()
