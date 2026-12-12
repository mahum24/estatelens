# EstateLens

Building-condition intelligence on public data: defect segmentation tested across two photographic domains, eleven years of real estate returns turned into one panel, a capital-allocation simulator calibrated against what actually happened, and remedial advice in which every sentence names the published paragraph it came from.

Everything below is produced by `estatelens run` and written into `reports/report.json`. This file is generated from that report, so the numbers cannot drift away from the code.

## What it found

**The published train/test split of the tunnel images leaks.** Its 292 images carry only 114 distinct scene identifiers — 2.6 frames per scene, up to 7 — and 14 scenes appear on both sides of it, covering 52 images. Every split in this project is made by scene instead.

**Neither method travels.** Trained and tested in the same domain the better of the two reaches a Dice of 0.443; tested on the other domain the same models fall to 0.201 at best. The two sources photograph and annotate defects differently — one traces hairline cracks from an inspection vehicle, the other draws polygons around damaged patches by hand — and a model learns the annotation style along with the defect.

**No forecasting method beat repeating last year's number.** Five methods, three populations and 6 rolling origins. On the sites whose figure actually moved, persistence leaves a median error of £68k and finds 79% of next year's worst decile; nothing — not a trend, not gradient boosting, not gradient boosting anchored to persistence — beat it on money or on ranking in a majority of years. So the shortlist this project ships carries no prediction at all.

**Urgent work compounds fastest.** Measured across the panel, high-risk backlog grows at 17.3% a year against 6.7% for low-risk. Nationally the high-risk figure went from £755m in 2015-16 to £3.71bn in 2025-26.

**At a realistic budget every sensible allocation rule is the same rule.** At a tenth of the standing high-risk backlog the budget is smaller than the high-risk band, so every rule that starts there spends the whole budget inside it and they differ only in how many sites they touch. The rules separate once the budget grows: at full funding the best rule leaves £7.23bn against £40.99bn for the worst of them.

**33 of the top 50 sites rest on a desktop or partial estimate**, against 18 on a formal survey — in a list that allocates £2.87bn. The returns say how each figure was produced, so the shortlist says so too rather than ranking an estimate beside a measurement.

## The data

| What | Source | Licence |
| --- | --- | --- |
| Defect masks, tunnel domain | Complex Tunnel Crack Dataset (CTCD), introduced in the CraSAM paper, Structural Control and Health Monitoring, 2025, doi 10.1155/stc/6269747 | CC BY 4.0 |
| Defect masks, survey domain | Crack_detection_experiment, exported from Roboflow Universe, universe.roboflow.com/palmdetection-1cjxw/crack_detection_experiment | CC BY 4.0 |
| Condition, risk and money | NHS England Digital, Estates Returns Information Collection | Open Government Licence v3.0 |
| Cited guidance | Department for Education, good-estate-management-for-schools | Open Government Licence v3.0 |

Four sources were checked and rejected. The reasons are the useful part:

- **dfe-condition-data-collection** (not open) — The obvious source for school estates, and the right market. Schools can download only their own data from the CDC portal; there is no bulk element-level release. Rejected because a reader cannot reproduce it.
- **codebrim** (non-commercial) — Multi-target defect labels on real bridge imagery, which is exactly the right shape. Rejected on the licence, and the archives are 8 to 12 GB.
- **bd3** (unclear) — Seven classes in a surveyor's own vocabulary — algae, spalling, peeling, staining, cracking — and the best fit of anything found. The source repository states no licence, the authoritative copy is behind a Kaggle account whose licence field could not be read, and the public mirror asserts CC BY 4.0 while its own text defers to the original. Rejected on the chain of title, not on the data.
- **sdnet2018** (CC BY 4.0) — 56,092 labelled crops of decks, walls and pavements, and properly licensed. Rejected because the download returns 403 to anything that is not a browser, so `estatelens fetch` could not reproduce it.

### What eleven annual publications do to a pipeline

The estate returns are not a dataset, they are 11 separate publications. Across them the column count runs from 98 to 231, the header moves between the first and second row, and two years publish no age profile at all.

The one that would have gone unnoticed: functional suitability is a percentage of floor area in the early years and an area in square metres from 2023-24 onwards, under a column name that barely changes. The unit is therefore decided from the values rather than the name.

Cleaning drops 514 rows filed under a single aggregate site code — one code used up to 173 times in a year, which is not a site and which turns a year-on-year join into tens of thousands of pairs that do not exist — and merges 23 site-type spellings into 14, because the early years number the categories and the later ones do not. What is left is 21,106 site-years across 3,677 sites.

## Defect segmentation

![vision](reports/vision.png)

Two methods on the same grouped splits, over seeds 0, 1, 2. The cheap one is a filter bank — illumination flattening, a morphological black-hat, and a Hessian ridge response that keeps only line-like structure — with a single fitted number, the threshold, chosen on training images. The other is a small U-Net of 271,693 parameters trained on the same images.

| Method | Same domain | Other domain | Drop | Seconds per image |
| --- | --- | --- | --- | --- |
| filter bank | 0.211 | 0.201 | 0.010 | 0.029 |
| u-net | 0.443 | 0.128 | 0.315 | 0.038 |

The network is worth +0.232 Dice in its own domain and -0.073 in the other one. A surveying practice should know both numbers before it agrees to ship a runtime.

The survey domain is 363 photographs from 363 distinct scenes, of which 198 carry a defect — so image-level precision means something there, where in the tunnel set every image is cracked.

## Deterioration

![forecasting](reports/forecasting.png)

Rolling origin: fit on every year up to T, predict T+1, step forward. A site's future is never in its own training set. Three populations are scored separately because the panel is mostly zeros — most sites report no high-risk backlog at all, and a median error of nothing is a fact about that, not about the model.

| Method | Median error | Worst-decile hit rate | Years it beat persistence |
| --- | --- | --- | --- |
| inflation | £68k | 0.786 | 0 of 6 |
| persistence | £68k | 0.786 | baseline |
| trend | £91k | 0.735 | 0 of 6 |
| gradient boosting | £101k | 0.669 | 0 of 6 |
| gradient boosting on the change | £102k | 0.669 | 1 of 6 |

*On the sites whose reported figure actually moved.*

## Capital allocation

![budget](reports/budget.png)

Before any rule is compared, the simulator is checked against what happened. Growth is fitted on returns up to 2020, the estate is rolled forward with no spending at all, and the result is compared with the later returns on the 1,088 sites present in both — the panel roughly doubles in 2021-22, so the comparison has to be made on a matched cohort. Median absolute relative error: 9.7%.

The simulator carries no spending at all, so it was expected to run above the observed totals. It runs below them in four of the five years instead: the real high-risk backlog grew faster after 2020 than the rate fitted on 2015-2020, by more than the capital programme cleared. The rate used here is therefore conservative, and every policy comparison built on it understates the cost of deferring work.

| Budget | Best rule | Leaves | Sites left exposed |
| --- | --- | --- | --- |
| 5% of standing high-risk backlog | worst site first | £139.95bn | 750 |
| 10% of standing high-risk backlog | worst site first | £124.63bn | 741 |
| 25% of standing high-risk backlog | worst site first | £78.73bn | 624 |
| 50% of standing high-risk backlog | by avoided growth (tied with 1 other) | £46.32bn | 0 |
| 100% of standing high-risk backlog | by avoided growth (tied with 1 other) | £7.23bn | 0 |

Weighted by the risk bands, over a five-year horizon, with £50k charged each time a contractor has to be got onto a site. Picking the worst of the sensible rules instead of the best costs a median 30% more weighted backlog. Every comparison is run under three different risk weightings; the winner changes with the budget, which is itself the finding.

## Advice that cites itself

![retrieval](reports/retrieval.png)

The corpus is 257 passages across 11 sections of the Department for Education's estate-management guidance. Two retrievers are compared on the same passages: tf-idf cosine and Okapi BM25, both written out rather than imported so the scoring can be read.

| Retriever | Recall@1 | Recall@5 | MRR | Median rank |
| --- | --- | --- | --- | --- |
| tf-idf | 0.272 | 0.572 | 0.410 | 4 |
| BM25 | 0.171 | 0.401 | 0.285 | 10 |

Each passage supplies one query — its longest sentence — and that sentence's own term counts are subtracted from that passage before scoring, so a passage cannot be found by matching a query against a copy of itself.

Generation stays extractive. The answer is assembled from sentences the corpus contains, each carrying its section, heading and URL, and the module declines when the guidance does not cover enough of the question. The threshold is fitted, not chosen: at 0.14 it answers 100% of answerable questions and refuses 100% of unanswerable ones.

*Limitation: the out-of-corpus set is twelve questions written by hand, and every in-corpus question is one sentence lifted from a single passage. Both are easier than a surveyor typing a real question that spans several sections, so this threshold is calibrated on a gentler distribution than it will meet in use.*

```
$ estatelens ask "how often should condition surveys be carried out"
- Condition surveys are normally: non-intrusive surveys, carried out by
  suitably qualified professionals, cover 5-year planning periods
    Good estate management for schools: Understanding and managing your land
    and buildings — What a condition survey is (https://www.gov.uk/...)
```

## What a surveyor receives

`reports/shortlist.csv` — 50 sites ranked on what the returns report, each row carrying the figures it was ranked on, how that figure was produced in the trust's own words, the recommended action, and a citation to the guidance supporting it. Every row carries a citation.

At a tenth of the standing backlog, 1 of those 50 sites can be funded in a single round.

## Running it

```bash
python -m venv .venv && .venv/bin/pip install -e '.[dev,deep]'
estatelens fetch     # images, eleven years of returns, the guidance corpus
estatelens run       # every experiment, into reports/report.json
estatelens ask "..." # one question against the guidance
pytest -q
```

Nothing fetched is committed. `scripts/run_all.sh` does the lot from a clean checkout.

## Layout

```
src/estatelens/
  sources.py        where every file comes from, including what was rejected
  images.py         the two domains, their masks, and the grouped split
  segment.py        the filter bank and the measures both methods are judged by
  unet.py           the small trained network
  vision.py         same domain against other domain
  estate.py         eleven publications into one panel
  deterioration.py  rolling-origin forecasting against a hard baseline
  prioritise.py     budget allocation, validated before it is believed
  advice.py         retrieval, citation and abstention
  shortlist.py      what a surveyor actually receives
  report.py         runs everything, writes reports/report.json
```

