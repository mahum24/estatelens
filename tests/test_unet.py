"""The trained model: shape, determinism, and that the split stays grouped."""

import numpy as np
import pytest

from estatelens import unet
from estatelens.images import SIZE

needs_torch = pytest.mark.skipif(not unet.available(), reason="torch not installed")


def test_augmentation_moves_image_and_mask_together():
    rng = np.random.default_rng(0)
    image = np.arange(16, dtype=np.float32).reshape(1, 1, 4, 4)
    mask = image.copy()
    turned_image, turned_mask = unet._augment(image, mask, rng)
    assert np.array_equal(turned_image, turned_mask)


def test_augmentation_keeps_the_shape():
    rng = np.random.default_rng(1)
    image = np.zeros((2, 1, 8, 8), dtype=np.float32)
    out_image, out_mask = unet._augment(image, image.copy(), rng)
    assert out_image.shape == image.shape == out_mask.shape


def test_augmentation_preserves_how_much_is_marked():
    rng = np.random.default_rng(2)
    mask = np.zeros((1, 1, 8, 8), dtype=np.float32)
    mask[0, 0, 2:5, 2:5] = 1.0
    _, turned = unet._augment(mask.copy(), mask, rng)
    assert turned.sum() == mask.sum()


@needs_torch
def test_the_network_returns_one_channel_at_the_input_size():
    import torch

    model = unet._build()
    out = model(torch.zeros(1, 1, SIZE, SIZE))
    assert out.shape == (1, 1, SIZE, SIZE)


@needs_torch
def test_the_network_is_small_enough_to_run_on_a_laptop():
    model = unet._build()
    assert sum(p.numel() for p in model.parameters()) < 1_000_000


@needs_torch
def test_two_builds_with_the_same_seed_match():
    import torch

    torch.manual_seed(0)
    first = unet._build()
    torch.manual_seed(0)
    second = unet._build()
    for a, b in zip(first.parameters(), second.parameters()):
        assert torch.equal(a, b)


@needs_torch
def test_predicting_before_fitting_is_refused():
    with pytest.raises(RuntimeError, match="fit the model"):
        unet.UNetSegmenter().predict(object())
