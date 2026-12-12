"""Where every number and every pixel in this project comes from.

Four sources, all public, all fetched on demand, none committed. Each one is
recorded here with its licence and the date it was checked, because a project
that recommends spending money on a building has to be able to say where its
evidence came from.

Two of them were rejected after being checked, and that is recorded too — a
source list that only shows what was used tells you nothing about what was
considered.

Checked 11 December 2026.
"""

from __future__ import annotations

import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"

USER_AGENT = "estatelens/0.1 (research prototype; contact via repository)"


@dataclass(frozen=True)
class Source:
    name: str
    url: str
    publisher: str
    licence: str
    note: str


#: Pixel-level crack masks, two separate domains. Keeping them apart is the
#: point: a model trained on one and tested on the other is the only honest way
#: to find out whether it learned cracks or learned one camera.
IMAGE_SOURCES = (
    Source(
        name="tunnel",
        url="https://huggingface.co/datasets/shiweiluo99/tunnel-crack-segmentation-dataset",
        publisher="Complex Tunnel Crack Dataset (CTCD), introduced in the CraSAM paper, "
        "Structural Control and Health Monitoring, 2025, doi 10.1155/stc/6269747",
        licence="CC BY 4.0",
        note="292 tunnel-lining images at 256x256 with hand-annotated pixel masks, "
        "collected from 52 highway tunnels by inspection vehicle.",
    ),
    Source(
        name="survey",
        url="https://huggingface.co/datasets/fcakyon/crack-instance-segmentation",
        publisher="Crack_detection_experiment, exported from Roboflow Universe, "
        "universe.roboflow.com/palmdetection-1cjxw/crack_detection_experiment",
        licence="CC BY 4.0",
        note="433 photographs with instance polygons, handheld rather than "
        "vehicle-mounted, which is what makes it a second domain.",
    ),
)

#: NHS estate returns: the only openly published, site-level, multi-year record
#: of building condition and what it costs to put right that exists in the UK.
#: The schools equivalent is not open — see REJECTED below.
ESTATE_SOURCE = Source(
    name="eric",
    url="https://digital.nhs.uk/data-and-information/publications/statistical/"
    "estates-returns-information-collection",
    publisher="NHS England Digital, Estates Returns Information Collection",
    licence="Open Government Licence v3.0",
    note="Site-level returns, 231 columns, roughly 2,900 sites a year, nine years "
    "published. Carries cost to eradicate backlog by risk band, a ten-decade age "
    "profile, functional suitability, and fields stating how each figure was produced.",
)

ESTATE_INDEX = ESTATE_SOURCE.url

#: Earliest year to pull. Everything published from here on is taken, however
#: many years that turns out to be, because a deterioration model needs a panel
#: and not a cross-section with a story attached.
ESTATE_FROM = "2014-15"

#: Sources checked and not used. Kept because the reasons are the useful part.
REJECTED = (
    Source(
        name="dfe-condition-data-collection",
        url="https://www.gov.uk/guidance/condition-data-collection-2-cdc2-programme",
        publisher="Department for Education",
        licence="not open",
        note="The obvious source for school estates, and the right market. Schools "
        "can download only their own data from the CDC portal; there is no bulk "
        "element-level release. Rejected because a reader cannot reproduce it.",
    ),
    Source(
        name="codebrim",
        url="https://zenodo.org/records/2620293",
        publisher="CODEBRIM: COncrete DEfect BRidge IMage Dataset",
        licence="non-commercial",
        note="Multi-target defect labels on real bridge imagery, which is exactly "
        "the right shape. Rejected on the licence, and the archives are 8 to 12 GB.",
    ),
    Source(
        name="bd3",
        url="https://github.com/Praveenkottari/BD3-Dataset",
        publisher="BD3 Building Defect Dataset, BuildSys '24, doi 10.1145/3671127.3698789",
        licence="unclear",
        note="Seven classes in a surveyor's own vocabulary — algae, spalling, "
        "peeling, staining, cracking — and the best fit of anything found. The "
        "source repository states no licence, the authoritative copy is behind a "
        "Kaggle account whose licence field could not be read, and the public "
        "mirror asserts CC BY 4.0 while its own text defers to the original. "
        "Rejected on the chain of title, not on the data.",
    ),
    Source(
        name="sdnet2018",
        url="https://digitalcommons.usu.edu/all_datasets/48",
        publisher="Utah State University, doi 10.15142/T3TD19",
        licence="CC BY 4.0",
        note="56,092 labelled crops of decks, walls and pavements, and properly "
        "licensed. Rejected because the download returns 403 to anything that is "
        "not a browser, so `estatelens fetch` could not reproduce it.",
    ),
)


def _get(url: str, timeout: int = 180, attempts: int = 5) -> bytes:
    delay = 2.0
    for attempt in range(1, attempts + 1):
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError):
            if attempt == attempts:
                raise
            time.sleep(delay)
            delay *= 2
    raise RuntimeError(f"unreachable: {url}")


def _hf_files(repo: str) -> list[dict]:
    payload = _get(f"https://huggingface.co/api/datasets/{repo}")
    return json.loads(payload).get("siblings", [])


def _hf_download(repo: str, path: str) -> bytes:
    quoted = urllib.parse.quote(path)
    return _get(f"https://huggingface.co/datasets/{repo}/resolve/main/{quoted}")


def fetch_images(progress=print) -> dict[str, int]:
    """Pull both image domains into ``data/raw/images/<domain>/``."""
    counts: dict[str, int] = {}

    tunnel = RAW / "images" / "tunnel"
    tunnel.mkdir(parents=True, exist_ok=True)
    repo = "shiweiluo99/tunnel-crack-segmentation-dataset"
    wanted = [
        entry["rfilename"]
        for entry in _hf_files(repo)
        if entry["rfilename"].lower().endswith((".bmp", ".png", ".jpg"))
    ]
    for index, name in enumerate(wanted, start=1):
        target = tunnel / name.replace("/", "__")
        if not target.exists():
            target.write_bytes(_hf_download(repo, name))
        if index % 100 == 0:
            progress(f"  tunnel {index}/{len(wanted)}")
    counts["tunnel_files"] = len(list(tunnel.glob("*")))

    survey = RAW / "images" / "survey"
    survey.mkdir(parents=True, exist_ok=True)
    repo = "fcakyon/crack-instance-segmentation"
    for archive in ("data/train.zip", "data/test.zip", "data/valid-mini.zip"):
        marker = survey / f".{Path(archive).stem}.done"
        if marker.exists():
            continue
        blob = _hf_download(repo, archive)
        with zipfile.ZipFile(io.BytesIO(blob)) as bundle:
            for member in bundle.namelist():
                if member.endswith("/"):
                    continue
                destination = survey / Path(archive).stem / Path(member).name
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(bundle.read(member))
        marker.write_text("done")
        progress(f"  survey {archive} unpacked")
    counts["survey_files"] = len(list(survey.glob("*/*")))
    return counts


def estate_year_pages() -> dict[str, str]:
    """Every published year, found by reading the index rather than guessing.

    NHS England has used at least four different URL shapes for these pages over
    the years — ``england-2019-20``, ``summary-page-and-dataset-for-eric-2023-24``
    and two older variants. Constructing the URL from the year works for whichever
    pattern you happened to look at and fails silently for the rest, which is how
    a nine-year panel quietly becomes a three-year one. So the index is read and
    the year is taken out of whatever slug is there.
    """
    import re

    page = _get(ESTATE_INDEX).decode("utf-8", errors="ignore")
    found: dict[str, str] = {}
    base = "/data-and-information/publications/statistical/estates-returns-information-collection/"
    for href in set(re.findall(rf'href="({re.escape(base)}[^"]+)"', page)):
        years = re.findall(r"(\d{4}-\d{2})", href)
        if len(years) != 1:
            continue  # historical bundles spanning many years
        year = years[0]
        if year < ESTATE_FROM:
            continue
        if "provisional" in href or "management-information" in href:
            continue  # provisional summaries, superseded by the full release
        found[year] = "https://digital.nhs.uk" + href
    return dict(sorted(found.items()))


def estate_csv_url(page_url: str) -> str | None:
    """That year's site-level CSV.

    The file names carry a content hash, so they cannot be constructed; and
    NHS England republishes corrected files, so some years are on version 3.
    Both reasons to read the page rather than guess the link.
    """
    import re

    page = _get(page_url).decode("utf-8", errors="ignore")
    links = re.findall(r'href="(https://files\.digital\.nhs\.uk/[^"]+\.csv)"', page)
    named = [link for link in links if "site" in urllib.parse.unquote(link).lower()]
    if not named:
        return None
    # Prefer the highest revision when a year has been reissued.
    return sorted(named)[-1]


def fetch_estate(progress=print) -> dict[str, int]:
    """Pull every published year of site-level estate returns."""
    target = RAW / "estate"
    target.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for year, page in estate_year_pages().items():
        path = target / f"site-{year}.csv"
        if path.exists() and path.stat().st_size > 0:
            counts[year] = path.stat().st_size
            continue
        url = estate_csv_url(page)
        if url is None:
            progress(f"  {year}: no site-level CSV on {page}")
            continue
        path.write_bytes(_get(url))
        counts[year] = path.stat().st_size
        progress(f"  {year}: {counts[year] // 1024} KB")
    return counts


def fetch_all(progress=print) -> dict[str, dict]:
    RAW.mkdir(parents=True, exist_ok=True)
    progress("images")
    images = fetch_images(progress)
    progress("estate returns")
    estate = fetch_estate(progress)
    return {"images": images, "estate": estate}


def require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run `estatelens fetch` first.")
    return path
