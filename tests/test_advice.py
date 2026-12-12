"""Retrieval, citation, and knowing when to say nothing."""

import numpy as np
import pytest

from estatelens import advice
from tests.conftest import needs_guidance


@pytest.fixture
def tiny():
    rows = (
        advice.Passage(
            "Manual", "Maintaining your estate", "Planned maintenance",
            "A planned maintenance programme should schedule works across a three to "
            "five year period and set out the cost of each item of work in turn.",
            "https://example.gov.uk/a",
        ),
        advice.Passage(
            "Manual", "Health and safety", "Asbestos",
            "An asbestos management plan must record the location and condition of "
            "any asbestos containing materials found anywhere in the building.",
            "https://example.gov.uk/b",
        ),
        advice.Passage(
            "Manual", "Strategic estate management", "Vision",
            "The estate vision should be produced by an executive leader and should "
            "explain how the estate supports the educational aims of the organisation.",
            "https://example.gov.uk/c",
        ),
    )
    return advice.Retriever(rows)


def test_citation_names_section_heading_and_url(tiny):
    citation = tiny.rows[0].citation
    assert "Maintaining your estate" in citation
    assert "Planned maintenance" in citation
    assert "https://example.gov.uk/a" in citation


def test_citation_copes_with_a_missing_heading():
    passage = advice.Passage("M", "Section", "", "text", "https://example.gov.uk/x")
    assert "Section" in passage.citation
    assert "—" not in passage.citation


def test_tokenise_keeps_words_and_drops_punctuation():
    assert advice._tokenise("Asbestos, and the roof!") == ["asbestos", "and", "the", "roof"]


def test_tokenise_ignores_very_short_words():
    assert "of" not in advice._tokenise("cost of works")


def test_split_drops_fragments_too_short_to_cite():
    assert advice._split("Too short.") == []


def test_split_keeps_a_long_passage_whole():
    text = " ".join(["word"] * 60) + "."
    assert len(advice._split(text)) == 1


def test_split_breaks_a_very_long_passage():
    sentence = " ".join(["word"] * 50) + "."
    assert len(advice._split(" ".join([sentence] * 6))) > 1


def test_strip_pairs_headings_with_their_text():
    markup = "<h2>Planned maintenance</h2><p>Schedule the works.</p><h2>Costs</h2><p>Record them.</p>"
    pairs = advice._strip(markup)
    assert ("Planned maintenance", "Schedule the works.") in [(h, t.strip()) for h, t in pairs]


def test_strip_removes_scripts():
    markup = "<h2>A</h2><script>alert(1)</script><p>Real text.</p>"
    assert "alert" not in " ".join(text for _, text in advice._strip(markup))


def test_strip_unescapes_entities():
    markup = "<h2>A</h2><p>cost &amp; condition</p>"
    assert "cost & condition" in " ".join(text for _, text in advice._strip(markup))


def test_retrieval_finds_the_obvious_passage(tiny):
    best = tiny.search("asbestos management plan location condition", top=1)[0][0]
    assert best.heading == "Asbestos"


def test_both_retrievers_agree_on_an_easy_question(tiny):
    for method in ("bm25", "tfidf"):
        best = tiny.search("planned maintenance programme schedule works", top=1, method=method)[0][0]
        assert best.heading == "Planned maintenance"


def test_a_query_of_unknown_words_scores_nothing(tiny):
    assert not tiny.scores("zzzzz qqqqq", "tfidf").any()


def test_coverage_counts_words_the_corpus_has_never_seen(tiny):
    """Dropping them was the bug that let a question about France through."""
    assert tiny.coverage("asbestos").max() == pytest.approx(1.0)
    assert tiny.coverage("asbestos sourdough").max() == pytest.approx(0.5)


def test_coverage_is_zero_for_a_wholly_unknown_query(tiny):
    assert tiny.coverage("sourdough violin").max() == 0.0


def test_confidence_is_high_for_a_question_the_corpus_answers(tiny):
    assert tiny.confidence("asbestos management plan condition") > 0.5


def test_confidence_is_low_for_a_question_it_does_not(tiny):
    assert tiny.confidence("how do I bake sourdough bread") < 0.2


def test_confidence_spans_the_retrieved_set(tiny):
    """A real question draws on several passages, so coverage is measured across them."""
    spread = tiny.confidence("asbestos condition and the estate vision", top=3)
    narrow = tiny.confidence("asbestos condition and the estate vision", top=1)
    assert spread >= narrow


def test_advise_refuses_when_nothing_is_close(tiny):
    answer = advice.advise("how do I bake sourdough bread", tiny, threshold=0.3)
    assert answer["answered"] is False
    assert answer["lines"] == []
    assert "does not cover" in answer["reason"]


def test_advise_answers_a_question_the_corpus_covers(tiny):
    answer = advice.advise("asbestos management plan", tiny, threshold=0.1)
    assert answer["answered"] is True
    assert answer["lines"]


def test_every_line_of_an_answer_carries_a_citation(tiny):
    answer = advice.advise("planned maintenance programme", tiny, threshold=0.1)
    assert all(line["citation"] for line in answer["lines"])


def test_every_quoted_sentence_really_appears_in_the_corpus(tiny):
    answer = advice.advise("asbestos management plan", tiny, threshold=0.1)
    corpus = " ".join(passage.text for passage in tiny.rows)
    for line in answer["lines"]:
        assert line["sentence"].strip(" .") in corpus


def test_a_higher_threshold_refuses_more(tiny):
    question = "estate vision executive leader"
    assert advice.advise(question, tiny, threshold=0.1)["answered"]
    assert not advice.advise(question, tiny, threshold=0.99)["answered"]


@needs_guidance
def test_the_corpus_has_several_sections():
    passages = advice.passages()
    assert len(passages) > 100
    assert len({passage.section for passage in passages}) >= 5


@needs_guidance
def test_every_passage_is_long_enough_to_be_worth_citing():
    assert all(len(p.text.split()) >= advice.MINIMUM_WORDS for p in advice.passages())


@needs_guidance
def test_every_passage_points_at_a_real_page():
    assert all(p.url.startswith("https://www.gov.uk/") for p in advice.passages())


@needs_guidance
def test_retrieval_beats_picking_a_passage_at_random(retriever):
    result = advice.evaluate(retriever)
    chance = 5 / result["passages"]
    assert result["by_method"]["tfidf"]["recall_at_5"] > chance * 20


@needs_guidance
def test_the_evaluation_removes_the_query_from_its_own_passage(retriever):
    """Otherwise every query would find itself and recall would be meaningless."""
    result = advice.evaluate(retriever)
    assert result["by_method"]["tfidf"]["recall_at_1"] < 0.9


@needs_guidance
def test_calibration_separates_answerable_from_unanswerable(retriever):
    calibration = advice.calibrate(retriever)
    assert calibration["in_corpus_score_median"] > calibration["out_of_corpus_score_median"]
    assert calibration["refuses_unanswerable_questions"] > 0.8


@needs_guidance
def test_the_calibrated_threshold_refuses_every_out_of_corpus_question(retriever):
    calibration = advice.calibrate(retriever)
    for question in advice.OUT_OF_CORPUS:
        answer = advice.advise(question, retriever, threshold=calibration["threshold"])
        assert answer["answered"] is False, question


@needs_guidance
def test_the_calibrated_threshold_still_answers_real_questions(retriever):
    calibration = advice.calibrate(retriever)
    for question in (
        "how often should condition surveys be carried out",
        "what should a planned maintenance programme include",
        "how should urgent maintenance works be prioritised and funded",
    ):
        assert advice.advise(question, retriever, threshold=calibration["threshold"])["answered"]
