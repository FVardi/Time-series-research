"""Tests for the FEI adapter. Skipped if the submodule external/fei is missing."""

import os

import numpy as np
import pytest
import torch

from harness.methods.external import EXTERNAL

pytestmark = pytest.mark.skipif(not os.path.isdir(os.path.join(EXTERNAL, "fei", "models")),
                                reason="external/fei not present")


def settings():
    """Small settings for fast tests (not the experiment's settings: encoder 'tiny', 2 epochs)."""
    return {"epochs": 2, "batch_size": 16, "drop_last": False, "encoder_size": "tiny", "stride": 2,
            "feature_fusion": "mean", "ema_momentum": 0.995, "mask_ratio": [0.0, 0.7], "lr_gamma": 0.9,
            "optimizer": {"lr": 2e-4, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.01},
            "encode_batch_size": 7}


@pytest.mark.parametrize("channels", [1, 3])
def test_pretrain_and_encode(channels):
    from harness.methods import fei
    torch.manual_seed(0)
    X = np.random.default_rng(0).normal(size=(40, 100, channels))
    model, log = fei.pretrain(X, settings(), "cpu")
    assert len(log) == 2 and np.all(np.isfinite(log))
    Z = fei.encode(model, X)
    assert Z.shape == (40, 128)  # 'tiny' ResNet: 128 channels
    Z_one = np.concatenate([fei.encode(model, X[i:i + 1]) for i in range(40)])
    assert np.allclose(Z, Z_one, atol=1e-5)  # a series' vector does not depend on its batch


def test_masks_match_official_distribution():
    """draw_masks: the number of removed bins and the chance of each bin being removed as the official pool."""
    from harness.methods import fei
    torch.manual_seed(0)
    ours = fei.draw_masks(4000, 178, [0.0, 0.7], "cpu")
    theirs = fei.official.tool.get_batch_discrete_freq_mask(4000, 178, [0.0, 0.7], 1)
    assert ours.shape == theirs.shape == (4000, 1, 90)
    for m in (ours, theirs):
        k = (1 - m).sum(-1).flatten()
        assert k.min() >= 0 and k.max() <= 63  # round(0.7 * 90) = 63
        assert abs(k.mean().item() - 31.5) < 1.0  # uniform on 0..63
        assert np.allclose((1 - m).mean(0).flatten().numpy(), 0.35, atol=0.04)  # every bin equally likely


def test_one_channel_is_the_official_model():
    """With one channel the input embedding is the official one (no layer replaced)."""
    from harness.methods import fei
    model, _ = fei.pretrain(np.zeros((8, 100, 1)), settings(), "cpu", train=False)
    assert model.input_embedding.embedding[1].in_channels == 1


def test_placeholders_and_odd_length():
    from harness.methods import fei
    s = settings()
    s["batch_size"] = None
    with pytest.raises(ValueError, match="placeholder"):
        fei.pretrain(np.zeros((10, 100, 1)), s, "cpu")
    with pytest.raises(ValueError, match="even"):
        fei.pretrain(np.zeros((10, 101, 1)), settings(), "cpu")
