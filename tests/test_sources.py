"""The source list is part of the result, so it is tested like one."""

import pytest

from estatelens import sources


def test_every_used_source_states_a_licence():
    for source in sources.IMAGE_SOURCES + (sources.ESTATE_SOURCE,):
        assert source.licence.strip()
        assert source.licence.lower() not in {"unknown", "none", "unclear"}


def test_no_used_source_is_non_commercial_or_unclear():
    """A source whose terms cannot be checked does not belong in the pipeline."""
    for source in sources.IMAGE_SOURCES + (sources.ESTATE_SOURCE,):
        assert "non-commercial" not in source.licence.lower()
        assert "unclear" not in source.licence.lower()


def test_rejected_sources_each_give_a_reason():
    assert len(sources.REJECTED) >= 4
    for source in sources.REJECTED:
        assert len(source.note.split()) > 10, source.name


def test_rejected_sources_are_not_also_used():
    used = {source.name for source in sources.IMAGE_SOURCES} | {sources.ESTATE_SOURCE.name}
    for source in sources.REJECTED:
        assert source.name not in used


def test_the_two_image_domains_are_distinct():
    names = [source.name for source in sources.IMAGE_SOURCES]
    assert len(names) == len(set(names)) == 2


def test_estate_years_start_where_the_constant_says():
    assert sources.ESTATE_FROM == "2014-15"


@pytest.mark.parametrize("source", sources.REJECTED, ids=lambda s: s.name)
def test_rejected_sources_name_their_publisher(source):
    assert source.publisher.strip()
