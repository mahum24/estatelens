"""The filter bank, its scoring, and the measures both methods are judged by."""

import numpy as np
import pytest

from estatelens import segment
from estatelens.images import SIZE


@pytest.fixture
def cracked():
    """A pale surface with one dark line down it."""
    image = np.full((SIZE, SIZE), 0.7, dtype=np.float32)
    image[:, 120:123] = 0.15
    return image


@pytest.fixture
def blank():
    return np.full((SIZE, SIZE), 0.7, dtype=np.float32)


def test_dice_is_one_for_a_perfect_match():
    mask = np.zeros((8, 8), dtype=bool)
    mask[2:5, 2:5] = True
    assert segment._dice(mask, mask) == 1.0


def test_dice_is_one_when_both_are_empty():
    empty = np.zeros((8, 8), dtype=bool)
    assert segment._dice(empty, empty) == 1.0


def test_dice_is_zero_when_they_do_not_overlap():
    first = np.zeros((8, 8), dtype=bool)
    second = np.zeros((8, 8), dtype=bool)
    first[0:2] = True
    second[6:8] = True
    assert segment._dice(first, second) == 0.0


def test_dice_of_a_half_overlap():
    truth = np.zeros((4, 4), dtype=bool)
    truth[:2] = True
    prediction = np.zeros((4, 4), dtype=bool)
    prediction[1:3] = True
    assert segment._dice(prediction, truth) == pytest.approx(0.5)


def test_iou_is_stricter_than_dice():
    truth = np.zeros((4, 4), dtype=bool)
    truth[:2] = True
    prediction = np.zeros((4, 4), dtype=bool)
    prediction[1:3] = True
    assert segment._iou(prediction, truth) < segment._dice(prediction, truth)


def test_clean_removes_speckle():
    mask = np.zeros((32, 32), dtype=bool)
    mask[0, 0] = True
    mask[10:20, 10:20] = True
    cleaned = segment.clean(mask, minimum=12)
    assert not cleaned[0, 0]
    assert cleaned[15, 15]


def test_clean_leaves_an_empty_mask_alone():
    empty = np.zeros((8, 8), dtype=bool)
    assert not segment.clean(empty).any()


def test_flatten_removes_a_lighting_gradient():
    gradient = np.linspace(0.2, 0.9, SIZE, dtype=np.float32)
    image = np.tile(gradient, (SIZE, 1))
    flattened = segment._flatten(image)
    assert abs(float(flattened.mean())) < 0.05
    assert flattened.std() < image.std()


def test_blackhat_responds_to_dark_lines_not_pale_ones(cracked):
    response = segment._blackhat(cracked)
    assert response[:, 121].mean() > response[:, 10].mean()


def test_ridge_prefers_a_dark_line_to_a_dark_blob():
    """A crack is a dark valley, so the filter is fed dark structures, not bright ones."""
    line = np.ones((SIZE, SIZE), dtype=np.float32)
    line[:, 120:123] = 0.0
    blob = np.ones((SIZE, SIZE), dtype=np.float32)
    blob[100:140, 100:140] = 0.0
    assert segment._ridge(line, 2.0).max() > segment._ridge(blob, 2.0).max()


def test_ridge_responds_on_the_line_itself_not_beside_it():
    line = np.ones((SIZE, SIZE), dtype=np.float32)
    line[:, 120:123] = 0.0
    response = segment._ridge(line, 2.0)
    assert response[:, 119:124].mean() > response[:, 110:115].mean()


def test_ridge_ignores_a_flat_surface():
    assert segment._ridge(np.ones((SIZE, SIZE), dtype=np.float32), 2.0).max() == pytest.approx(0.0, abs=1e-5)


def test_classical_score_is_bounded(cracked):
    score = segment.classical_score(cracked)
    assert score.min() >= 0.0 and score.max() <= 1.0


def test_classical_score_is_highest_on_the_crack(cracked):
    score = segment.classical_score(cracked)
    assert score[:, 119:124].mean() > score[:, 10:60].mean()


def test_classical_score_of_a_blank_surface_is_flat(blank):
    score = segment.classical_score(blank)
    assert score.std() < 0.3


def test_classical_score_of_a_constant_image_is_all_zero():
    score = segment.classical_score(np.zeros((SIZE, SIZE), dtype=np.float32))
    assert not score.any()


def test_binarise_respects_the_threshold():
    model = segment.Classical(threshold=0.5)
    score = np.linspace(0, 1, SIZE * SIZE, dtype=np.float32).reshape(SIZE, SIZE)
    assert model.binarise(score).sum() < score.size


def test_evaluate_scores_a_perfect_model(monkeypatch):
    """A model that returns the truth should score one everywhere."""
    from estatelens import images as image_data

    class Sample:
        domain = "toy"

    truth = np.zeros((SIZE, SIZE), dtype=bool)
    truth[20:60, 20:60] = True

    class Perfect:
        def predict(self, sample):
            return truth.astype(float)

        def binarise(self, score):
            return score > 0.5

    monkeypatch.setattr(image_data, "load_mask", lambda sample: truth)
    monkeypatch.setattr(segment, "load_mask", lambda sample: truth)
    scores = segment.evaluate(Perfect(), [Sample()], "perfect", "toy", "toy")
    assert scores.dice == pytest.approx(1.0)
    assert scores.iou == pytest.approx(1.0)
    assert scores.image_recall == pytest.approx(1.0)


def test_evaluate_punishes_a_model_that_sees_nothing(monkeypatch):
    class Sample:
        domain = "toy"

    truth = np.zeros((SIZE, SIZE), dtype=bool)
    truth[20:60, 20:60] = True

    class Blind:
        def predict(self, sample):
            return np.zeros((SIZE, SIZE))

        def binarise(self, score):
            return score > 0.5

    monkeypatch.setattr(segment, "load_mask", lambda sample: truth)
    scores = segment.evaluate(Blind(), [Sample()], "blind", "toy", "toy")
    assert scores.dice == 0.0
    assert scores.image_recall == 0.0


def test_flag_threshold_ignores_a_handful_of_pixels(monkeypatch):
    """One stray pixel is not a reason to send someone up a ladder."""
    class Sample:
        domain = "toy"

    truth = np.zeros((SIZE, SIZE), dtype=bool)

    class Twitchy:
        def predict(self, sample):
            out = np.zeros((SIZE, SIZE))
            out[0, 0] = 1.0
            return out

        def binarise(self, score):
            return score > 0.5

    monkeypatch.setattr(segment, "load_mask", lambda sample: truth)
    scores = segment.evaluate(Twitchy(), [Sample()], "twitchy", "toy", "toy")
    assert scores.image_precision == 0.0
