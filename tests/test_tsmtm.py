"""Tests for the TS-MTM adapter. Skipped if the submodule external/tsmtm is missing."""

import os

import numpy as np
import pytest
import torch

from harness.methods.external import EXTERNAL

pytestmark = pytest.mark.skipif(not os.path.isdir(os.path.join(EXTERNAL, "tsmtm", "models")),
                                reason="external/tsmtm not present")


def settings():
    """Small settings for fast tests (not the experiment's settings: 2 epochs)."""
    return {"epochs": 2, "batch_size": 16, "encode_batch_size": 7,
            "model": {"d_model": 16, "e_layers": 3, "num_kernels": 5, "topk": 3, "mask_rate": 0.5, "dropout": 0.1,
                      "head_dropout": 0.1, "embed": "timeF", "freq": "h", "tau": 0.2},
            "optimizer": {"lr": 1e-3, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0}}


def series(n, length, channels, seed=0):
    t = np.arange(length)
    return np.sin(2 * np.pi * t / 37)[None, :, None] + 0.3 * np.random.default_rng(seed).normal(size=(n, length, channels))


@pytest.mark.parametrize("channels,length", [(1, 100), (3, 206)])
def test_pretrain_and_encode(channels, length):
    from harness.methods import tsmtm
    torch.manual_seed(0)
    X = series(40, length, channels)
    model, log = tsmtm.pretrain(X, settings(), "cpu")
    assert len(log) == 2 and np.all(np.isfinite(log))
    Z = tsmtm.encode(model, X)
    assert Z.shape == (40, 16 * channels)
    Z_one = np.concatenate([tsmtm.encode(model, X[i:i + 1]) for i in range(40)])
    assert np.allclose(Z, Z_one, atol=1e-5)  # a series' vector does not depend on its batch


def test_encode_matches_official_forecast():
    """encode() = the input of the official forecasting head, averaged over time, for one series at a time
    (the official test's batch size)."""
    from harness.methods import tsmtm
    torch.manual_seed(0)
    s = settings()
    X = series(6, 128, 2, seed=1)
    model, _ = tsmtm.pretrain(X, s, "cpu")
    args = tsmtm.model_args(s, 128, 16)
    args.task_name = "finetune"
    forecaster = tsmtm.official_model.Model(args).float()
    forecaster.load_state_dict(model.state_dict(), strict=False)  # embedding and encoder; the head stays new
    forecaster.eval()
    seen = {}
    forecaster.pred_head.register_forward_hook(lambda module, inputs, output: seen.__setitem__("x", inputs[0]))
    expected = []
    with torch.no_grad():
        for i in range(len(X)):
            forecaster.forecast(torch.from_numpy(X[i:i + 1].astype(np.float32)), None)
            expected.append(seen["x"].mean(dim=2).reshape(1, -1).numpy())  # (1, channels, time, d) -> mean over time
    assert np.allclose(tsmtm.encode(model, X), np.concatenate(expected), atol=1e-5)


def test_long_series_positions():
    """Windows longer than the official 5,000 positions: the same sinusoids, continued."""
    from harness.methods import tsmtm
    short = tsmtm.official_embed.PositionalEmbedding(16)  # official max_len 5,000
    long = tsmtm.official_embed.PositionalEmbedding(16, max_len=5120)  # what build() uses at 5,120 samples
    assert long.pe.shape[1] == 5120 and torch.equal(long.pe[:, :5000], short.pe)


def test_placeholders():
    from harness.methods import tsmtm
    s = settings()
    s["batch_size"] = None
    with pytest.raises(ValueError, match="placeholder"):
        tsmtm.pretrain(np.zeros((20, 100, 1)), s, "cpu")
