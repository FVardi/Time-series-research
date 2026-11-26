"""Tests for the Series2Vec adapter. Skipped if the submodule external/series2vec is missing."""

import os

import numpy as np
import pytest
import torch

from harness.methods.external import EXTERNAL

pytestmark = pytest.mark.skipif(not os.path.isdir(os.path.join(EXTERNAL, "series2vec", "models")),
                                reason="external/series2vec not present")


def settings():
    """Small settings for fast tests (not the experiment's settings: 2 epochs)."""
    return {"epochs": 2, "batch_size": 16, "sdtw_gamma": 0.1, "clip_norm": 4.0, "encode_batch_size": 7,
            "model": {"emb_size": 16, "num_heads": 8, "dim_ff": 256, "rep_size": 320, "dropout": 0.01, "num_class": 2},
            "optimizer": {"lr": 1e-3, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0}}


@pytest.mark.parametrize("channels,length,n", [(1, 100, 33), (3, 206, 40)])  # 33: a last batch of one is dropped
def test_pretrain_and_encode(channels, length, n):
    from harness.methods import series2vec as s2v
    torch.manual_seed(0)
    X = np.random.default_rng(0).normal(size=(n, length, channels))
    model, log = s2v.pretrain(X, settings(), "cpu")
    assert len(log) == 2 and np.all(np.isfinite(log))
    Z = s2v.encode(model, X)
    assert Z.shape == (n, 640)
    Z_one = np.concatenate([s2v.encode(model, X[i:i + 1]) for i in range(n)])  # batches of one take the workaround
    assert np.allclose(Z, Z_one, atol=1e-5)


def test_encode_is_linear_prob():
    from harness.methods import series2vec as s2v
    torch.manual_seed(0)
    X = np.random.default_rng(1).normal(size=(10, 120, 2))
    model, _ = s2v.pretrain(X, settings(), "cpu", train=False)
    model.eval()
    with torch.no_grad():
        expected = model.linear_prob(s2v.as_input(X)).numpy()
    assert np.allclose(s2v.encode(model, X), expected, atol=1e-6)


def test_pairs_in_official_order():
    """The pair list matches the lower-triangle order the official loss compares them in (torch.tril mask)."""
    from harness.methods import series2vec as s2v
    x = torch.arange(5.0)[:, None, None]
    a, b = s2v.pair_distances(None, x, "cpu")
    rows, cols = torch.tril_indices(5, 5, offset=-1)
    assert torch.equal(a.flatten(), rows.float()) and torch.equal(b.flatten(), cols.float())


def test_soft_dtw_as_the_code_calls_it():
    """Documents the code's layout (D293): on (batch, channels, time) with one channel, soft-DTW = squared Euclidean."""
    from harness.methods import series2vec as s2v
    sdtw = s2v.official_sdtw.SoftDTW(use_cuda=False, gamma=0.1)
    a, b = torch.randn(5, 1, 50), torch.randn(5, 1, 50)
    assert torch.allclose(sdtw(a, b), ((a - b) ** 2).sum(dim=(1, 2)))


def test_placeholders():
    from harness.methods import series2vec as s2v
    s = settings()
    s["sdtw_gamma"] = None
    with pytest.raises(ValueError, match="placeholder"):
        s2v.pretrain(np.zeros((10, 100, 1)), s, "cpu")
