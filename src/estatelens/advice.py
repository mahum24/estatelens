"""Remedial advice that can be checked, because every sentence names its source.

The advert asks for retrieval-augmented language-model capabilities producing
traceable insights. The traceable part and the language-model part are
separable, and only one of them is load-bearing.

What makes advice auditable is that a surveyor can follow each sentence back to
a published paragraph and disagree with it. That is retrieval, grounding,
citation and knowing when to say nothing. Generation is what turns three
retrieved paragraphs into fluent prose, and it is also the only step that can
invent a requirement that no document contains.

So the drafting here stays extractive: the answer is built from sentences the
corpus actually contains, each carrying the section and heading it came from,
and the module declines when retrieval finds nothing close enough. A generation
step can be dropped on top of exactly this evidence later; it cannot be dropped
underneath it.

The corpus is the Department for Education's estate-management guidance, which
is Crown copyright under the Open Government Licence and is the guidance S2E's
own market is held to.
"""

from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .sources import RAW, _get

CORPUS = RAW / "guidance"

#: The manuals pulled in full. Each section becomes several passages.
MANUALS = (
    "guidance/good-estate-management-for-schools",
)

#: A passage must be at least this long to be worth retrieving: shorter ones
#: are headings and list fragments that match everything and say nothing.
MINIMUM_WORDS = 25

#: A passage is cut when it grows past this, at the next sentence boundary.
MAXIMUM_WORDS = 180


@dataclass(frozen=True)
class Passage:
    manual: str
    section: str
    heading: str
    text: str
    url: str

    @property
    def citation(self) -> str:
        where = f"{self.section} — {self.heading}" if self.heading else self.section
        return f"{self.manual}: {where} ({self.url})"


def fetch(progress=print) -> int:
    """Pull the guidance through the publisher's own content API."""
    CORPUS.mkdir(parents=True, exist_ok=True)
    written = 0
    for manual in MANUALS:
        index = json.loads(_get(f"https://www.gov.uk/api/content/{manual}"))
        sections = [
            section
            for group in index["details"].get("child_section_groups", [])
            for section in group.get("child_sections", [])
        ]
        for section in sections:
            path = section["base_path"].lstrip("/")
            target = CORPUS / (path.replace("/", "__") + ".json")
            if target.exists():
                continue
            target.write_bytes(_get(f"https://www.gov.uk/api/content/{path}"))
            written += 1
            progress(f"  {section['title']}")
    return written


def _strip(markup: str) -> list[tuple[str, str]]:
    """Turn one section's HTML into (heading, text) pairs.

    The heading is kept because it is half the citation: "Maintaining your
    estate — Planned maintenance" tells a surveyor where to look, and a page
    number alone does not.
    """
    markup = re.sub(r"(?is)<(script|style).*?</\1>", " ", markup)
    parts = re.split(r"(?i)<h[23][^>]*>(.*?)</h[23]>", markup)
    chunks: list[tuple[str, str]] = []
    preamble = parts[0] if parts else ""
    if preamble.strip():
        chunks.append(("", preamble))
    for index in range(1, len(parts) - 1, 2):
        chunks.append((parts[index], parts[index + 1]))

    out = []
    for heading, body in chunks:
        heading_text = html.unescape(re.sub(r"<[^>]+>", " ", heading)).strip()
        body = re.sub(r"(?i)</(p|li|h[1-6]|tr)>", " \n ", body)
        text = html.unescape(re.sub(r"<[^>]+>", " ", body))
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n\s*\n+", "\n", text).strip()
        if text:
            out.append((heading_text, text))
    return out


def _split(text: str) -> list[str]:
    """Break a long block at sentence boundaries, keeping passages readable."""
    sentences = re.split(r"(?<=[.:;])\s+", text)
    passages, current = [], []
    for sentence in sentences:
        current.append(sentence)
        if sum(len(part.split()) for part in current) >= MAXIMUM_WORDS:
            passages.append(" ".join(current).strip())
            current = []
    if current:
        passages.append(" ".join(current).strip())
    return [p for p in passages if len(p.split()) >= MINIMUM_WORDS]


@lru_cache(maxsize=1)
def passages() -> tuple[Passage, ...]:
    out: list[Passage] = []
    for path in sorted(CORPUS.glob("*.json")):
        document = json.loads(path.read_text())
        manual = (document.get("links", {}).get("parent") or [{}])[0].get(
            "title", "Good estate management for schools"
        )
        section = document.get("title", path.stem)
        url = "https://www.gov.uk" + document.get("base_path", "")
        for heading, text in _strip(document["details"].get("body", "")):
            for chunk in _split(text):
                out.append(Passage(manual, section, heading, chunk, url))
    return tuple(out)


#: Words that carry no topic. Only used to judge how much of a question a
#: passage covers; retrieval itself keeps them, because tf-idf already
#: discounts them and a hand-written list is a place for bias to hide.
STOPWORDS = frozenset(
    """the and for are was were you your our their its with that this these those
    how what when where which who why should must may can will would could from
    into out over under more most less few any all each other such only own same
    than too very not nor but here there about above below between during before
    after once again both does did doing have has had having been being they them
    his her hers him she него""".split()
)


def _tokenise(text: str) -> list[str]:
    return re.findall(r"[a-z]{3,}", text.lower())


class Retriever:
    """Two scorers over the same passages, so the choice is tested not assumed.

    ``tfidf`` is cosine similarity over tf-idf vectors. ``bm25`` is Okapi BM25,
    which handles the length differences between a two-line definition and a
    full page of procedure. Both are built here rather than imported so the
    scoring is inspectable, and both are deterministic.
    """

    K1 = 1.5
    B = 0.75

    def __init__(self, rows: tuple[Passage, ...] | None = None):
        self.rows = rows if rows is not None else passages()
        self.documents = [_tokenise(f"{p.section} {p.heading} {p.text}") for p in self.rows]
        self.lengths = np.array([len(d) for d in self.documents], dtype=float)
        self.average_length = float(self.lengths.mean()) if len(self.lengths) else 0.0

        vocabulary: dict[str, int] = {}
        for document in self.documents:
            for term in document:
                vocabulary.setdefault(term, len(vocabulary))
        self.vocabulary = vocabulary

        counts = np.zeros((len(self.documents), len(vocabulary)), dtype=np.float32)
        for row, document in enumerate(self.documents):
            for term in document:
                counts[row, vocabulary[term]] += 1.0
        self.counts = counts

        appears = (counts > 0).sum(axis=0)
        total = max(len(self.documents), 1)
        self.idf = np.log((total + 1) / (appears + 1)).astype(np.float32) + 1.0
        self.bm25_idf = np.log(
            1.0 + (total - appears + 0.5) / (appears + 0.5)
        ).astype(np.float32)

        weighted = counts * self.idf
        norms = np.linalg.norm(weighted, axis=1, keepdims=True)
        self.unit = weighted / np.maximum(norms, 1e-9)

    def _query_vector(self, query: str) -> np.ndarray:
        vector = np.zeros(len(self.vocabulary), dtype=np.float32)
        for term in _tokenise(query):
            index = self.vocabulary.get(term)
            if index is not None:
                vector[index] += 1.0
        return vector

    def scores(self, query: str, method: str = "bm25") -> np.ndarray:
        vector = self._query_vector(query)
        if not vector.any():
            return np.zeros(len(self.rows), dtype=np.float32)
        if method == "tfidf":
            weighted = vector * self.idf
            weighted /= max(float(np.linalg.norm(weighted)), 1e-9)
            return (self.unit @ weighted).astype(np.float32)
        present = np.flatnonzero(vector)
        frequencies = self.counts[:, present]
        denominator = frequencies + self.K1 * (
            1 - self.B + self.B * self.lengths[:, None] / max(self.average_length, 1e-9)
        )
        contribution = self.bm25_idf[present] * (frequencies * (self.K1 + 1)) / np.maximum(
            denominator, 1e-9
        )
        raw = contribution.sum(axis=1)
        return (raw / max(float(raw.max()), 1e-9)).astype(np.float32)

    def confidence(self, query: str, method: str = "tfidf", top: int = 5) -> float:
        """How much of the question the best passage actually contains.

        Ranking and abstention are two different jobs and were tangled
        together in the first version: the coverage factor was folded into the
        BM25 score only, which made the comparison between the two retrievers
        meaningless because they then differed in two ways at once. Rank order
        is now whatever the retriever says; this number decides whether to
        speak at all, and it is computed the same way for both.
        """
        scores = self.scores(query, method)
        if not scores.any():
            return 0.0
        # Coverage is measured across the passages that would actually be
        # quoted, not against the single best one. An answer here is assembled
        # from up to five passages, and a real question spans them: no single
        # paragraph of the guidance contains "prioritise", "capital works",
        # "limited" and "budget" at once, but together they answer it. Scoring
        # per passage refused that question while letting "what is the capital
        # of France" through on the strength of one word.
        order = np.argsort(scores)[::-1][:top]
        terms = {term for term in _tokenise(query) if term not in STOPWORDS}
        if not terms:
            return 0.0
        covered = {
            term
            for term in terms
            if term in self.vocabulary
            and bool((self.counts[order, self.vocabulary[term]] > 0).any())
        }
        return float(scores[order[0]] * len(covered) / len(terms))

    def coverage(self, query: str) -> np.ndarray:
        """Share of the question's distinct terms that each passage contains."""
        terms = {term for term in _tokenise(query) if term not in STOPWORDS}
        if not terms:
            return np.zeros(len(self.rows), dtype=np.float32)
        # Terms the corpus has never seen stay in the denominator. Dropping
        # them was the first version of this and it rated "what is the capital
        # of France" a perfect match, because "capital" appears throughout the
        # funding guidance and "France" was quietly discarded. A word the
        # corpus does not contain is the strongest evidence there is that the
        # corpus cannot answer the question.
        columns = [self.vocabulary[term] for term in terms if term in self.vocabulary]
        if not columns:
            return np.zeros(len(self.rows), dtype=np.float32)
        present = (self.counts[:, columns] > 0).sum(axis=1)
        return (present / len(terms)).astype(np.float32)

    def search(self, query: str, top: int = 5, method: str = "bm25") -> list[tuple[Passage, float]]:
        scores = self.scores(query, method)
        order = np.argsort(scores)[::-1][:top]
        return [(self.rows[int(i)], float(scores[int(i)])) for i in order]


#: Below this, retrieval has found nothing worth repeating and the module says so.
#: Fitted in ``calibrate()`` rather than chosen here.
ABSTAIN_BELOW = 0.30


def advise(
    query: str,
    retriever: Retriever | None = None,
    method: str = "tfidf",
    threshold: float = ABSTAIN_BELOW,
    sentences: int = 4,
) -> dict:
    """Answer only out of the corpus, and say so when the corpus has nothing."""
    retriever = retriever or Retriever()
    hits = retriever.search(query, top=5, method=method)
    certainty = retriever.confidence(query, method)
    if not hits or certainty < threshold:
        return {
            "query": query,
            "answered": False,
            "reason": "the guidance does not cover enough of this question to answer it",
            "confidence": certainty,
            "lines": [],
        }

    terms = set(_tokenise(query))
    lines = []
    for passage, score in hits:
        if len(lines) >= sentences:
            break
        best = max(
            re.split(r"(?<=[.])\s+", passage.text),
            key=lambda s: len(terms & set(_tokenise(s))),
            default="",
        )
        if best and len(best.split()) >= 8:
            lines.append(
                {"sentence": best.strip(), "citation": passage.citation, "score": float(score)}
            )
    return {
        "query": query,
        "answered": bool(lines),
        "confidence": certainty,
        "lines": lines,
    }


#: Questions from outside the guidance entirely. The corpus cannot answer any
#: of them, so every one that gets an answer is a failure of the abstention
#: rule, and that is the number worth reporting.
OUT_OF_CORPUS = (
    "what is the capital of France",
    "how do I bake sourdough bread",
    "what is the melting point of titanium",
    "who won the world cup in 1966",
    "how do I treat a sprained ankle",
    "what is the best way to learn the violin",
    "how long does it take to fly to Tokyo",
    "what are the symptoms of influenza",
    "how do I change a bicycle tyre",
    "what is the chemical formula for caffeine",
    "which planets have rings",
    "how do I train a puppy to sit",
)


def _query_from(passage: Passage) -> str | None:
    """A question-shaped query taken from the passage's own last sentence."""
    sentences = [s.strip() for s in re.split(r"(?<=[.])\s+", passage.text) if s.strip()]
    if not sentences:
        return None
    candidate = max(sentences, key=lambda s: len(s.split()))
    return candidate if len(candidate.split()) >= 8 else None


def evaluate(retriever: Retriever | None = None) -> dict:
    """Does retrieval find the passage a question came from, and does it know
    when it has nothing?

    Each passage supplies one query: its longest sentence. That sentence's own
    term counts are then subtracted from that passage before scoring, so the
    passage cannot be found by matching the query to a copy of itself. The
    document frequencies are left as they are — removing one sentence from a
    corpus of two hundred and fifty passages moves them by a fraction of a per
    cent — and that approximation is the one place this evaluation is
    optimistic.
    """
    retriever = retriever or Retriever()
    rows = retriever.rows
    results: dict[str, dict] = {}

    for method in ("bm25", "tfidf"):
        ranks = []
        for index, passage in enumerate(rows):
            query = _query_from(passage)
            if query is None:
                continue
            saved_counts = retriever.counts[index].copy()
            saved_length = retriever.lengths[index]
            saved_unit = retriever.unit[index].copy()

            for term in _tokenise(query):
                column = retriever.vocabulary.get(term)
                if column is not None and retriever.counts[index, column] > 0:
                    retriever.counts[index, column] -= 1.0
            retriever.lengths[index] = max(saved_length - len(_tokenise(query)), 1.0)
            weighted = retriever.counts[index] * retriever.idf
            retriever.unit[index] = weighted / max(float(np.linalg.norm(weighted)), 1e-9)

            scores = retriever.scores(query, method)
            order = np.argsort(scores)[::-1]
            rank = int(np.flatnonzero(order == index)[0]) + 1 if index in order else len(rows)
            ranks.append(rank)

            retriever.counts[index] = saved_counts
            retriever.lengths[index] = saved_length
            retriever.unit[index] = saved_unit

        ranks_array = np.array(ranks, dtype=float)
        results[method] = {
            "queries": len(ranks),
            "recall_at_1": float((ranks_array == 1).mean()),
            "recall_at_5": float((ranks_array <= 5).mean()),
            "recall_at_10": float((ranks_array <= 10).mean()),
            "mean_reciprocal_rank": float((1.0 / ranks_array).mean()),
            "median_rank": float(np.median(ranks_array)),
        }

    best = max(results, key=lambda m: results[m]["mean_reciprocal_rank"])
    return {
        "by_method": results,
        "better_retriever": best,
        "passages": len(rows),
        "corpus_sections": len({p.section for p in rows}),
    }


def calibrate(retriever: Retriever | None = None, method: str = "tfidf") -> dict:
    """Fit the abstention threshold instead of picking one.

    In-corpus questions are the passage queries above; out-of-corpus questions
    are the fixed list. The threshold chosen is the one that answers the most
    answerable questions while refusing the most unanswerable ones, scored as
    balanced accuracy so the smaller out-of-corpus set still counts equally.
    """
    retriever = retriever or Retriever()
    inside = [
        retriever.confidence(query, method)
        for query in (_query_from(p) for p in retriever.rows)
        if query is not None
    ]
    outside = [retriever.confidence(query, method) for query in OUT_OF_CORPUS]
    inside_array = np.array(inside, dtype=float)
    outside_array = np.array(outside, dtype=float)

    grid = np.linspace(0.0, 1.0, 101)
    best, best_score = 0.0, -1.0
    for threshold in grid:
        answered = float((inside_array >= threshold).mean())
        refused = float((outside_array < threshold).mean())
        balanced = 0.5 * (answered + refused)
        if balanced > best_score:
            best, best_score = float(threshold), balanced

    return {
        "method": method,
        "threshold": best,
        "balanced_accuracy": best_score,
        "answers_answerable_questions": float((inside_array >= best).mean()),
        "refuses_unanswerable_questions": float((outside_array < best).mean()),
        "in_corpus_queries": len(inside),
        "out_of_corpus_queries": len(outside),
        "in_corpus_score_median": float(np.median(inside_array)),
        "out_of_corpus_score_median": float(np.median(outside_array)),
        "limitation": "the out-of-corpus set is twelve questions written by hand, "
        "and every in-corpus question is one sentence lifted from a single "
        "passage. Both are easier than a surveyor typing a real question that "
        "spans several sections, so this threshold is calibrated on a gentler "
        "distribution than it will meet in use.",
    }
