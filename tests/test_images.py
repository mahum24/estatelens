"""Images, masks, and the grouping that keeps the split honest."""

import numpy as np
import pytest

from estatelens import images
from tests.conftest import needs_images


def test_tunnel_key_groups_frames_of_one_scene():
    assert images.tunnel_key("1011-1.bmp") == images.tunnel_key("1011-3.bmp") == "1011"


def test_tunnel_key_separates_different_scenes():
    assert images.tunnel_key("1011-1.bmp") != images.tunnel_key("1012-1.bmp")


def test_survey_key_strips_the_roboflow_suffix():
    name = "wall_crack_jpg.rf.ae3bb279e39c6e10c1d755721dc494a7.jpg"
    assert images.survey_key(name) == "wall_crack"


def test_survey_key_is_case_insensitive():
    assert images.survey_key("Wall_JPG.rf.abc123.jpg") == images.survey_key("wall_jpg.rf.def456.jpg")


def test_unknown_domain_is_rejected():
    with pytest.raises(ValueError, match="unknown domain"):
        images.samples("bridges")


@needs_images
def test_both_domains_have_images(tunnel, survey):
    assert len(tunnel) > 200
    assert len(survey) > 300


@needs_images
def test_images_load_at_the_working_size(tunnel):
    picture = images.load_image(tunnel[0])
    assert picture.shape == (images.SIZE, images.SIZE)
    assert picture.min() >= 0.0 and picture.max() <= 1.0


@needs_images
def test_masks_are_boolean_and_match_the_image(tunnel):
    mask = images.load_mask(tunnel[0])
    assert mask.dtype == bool
    assert mask.shape == (images.SIZE, images.SIZE)


@needs_images
def test_every_tunnel_image_has_a_mask_with_something_in_it(tunnel):
    assert all(images.load_mask(sample).any() for sample in tunnel[:20])


@needs_images
def test_survey_masks_rasterise_the_polygons(survey):
    """Some survey photographs carry no defect at all, which is the point of them."""
    masks = [images.load_mask(sample) for sample in survey[:40]]
    assert any(mask.any() for mask in masks)
    assert any(not mask.any() for mask in masks)


@needs_images
def test_the_publishers_tunnel_split_leaks(tunnel):
    """The reason this project does not use the split as given."""
    report = images.leak_report("tunnel")
    assert report["groups_crossing_publisher_split"] > 0
    assert report["images_in_crossing_groups"] > 20


@needs_images
def test_the_tunnel_set_has_far_fewer_scenes_than_images():
    report = images.leak_report("tunnel")
    assert report["groups"] < report["images"] / 2


@needs_images
def test_grouped_split_never_puts_one_scene_on_both_sides():
    for domain in images.DOMAINS:
        split = images.grouped_split(domain, seed=0)
        assert not {s.group for s in split["train"]} & {s.group for s in split["test"]}


@needs_images
def test_grouped_split_holds_out_roughly_the_share_asked_for():
    split = images.grouped_split("tunnel", holdout=0.3, seed=0)
    total = len(split["train"]) + len(split["test"])
    assert 0.2 < len(split["test"]) / total < 0.45


@needs_images
def test_grouped_split_uses_every_image_exactly_once():
    split = images.grouped_split("survey", seed=1)
    paths = [s.image for s in split["train"]] + [s.image for s in split["test"]]
    assert len(paths) == len(set(paths)) == len(images.samples("survey"))


@needs_images
def test_different_seeds_give_different_splits():
    first = {s.image for s in images.grouped_split("tunnel", seed=0)["test"]}
    second = {s.image for s in images.grouped_split("tunnel", seed=1)["test"]}
    assert first != second


@needs_images
def test_coverage_reports_a_small_defect_share():
    """Cracks are thin. A model that predicts nothing scores well on pixels."""
    report = images.coverage("tunnel")
    assert 0.0 < report["defect_pixel_share_mean"] < 0.1
