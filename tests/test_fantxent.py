"""Tests for the FA-NT-Xent adapter. Skipped if the submodule external/fantxent is missing."""

import os

import numpy as np
import pytest
import torch

from harness.methods.external import EXTERNAL, import_official

pytestmark = pytest.mark.skipif(not os.path.isdir(os.path.join(EXTERNAL, "fantxent", "src")),
                                reason="external/fantxent not present")


def settings():
    """Small settings for fast tests (batch 32 instead of 64)."""
    return {"epochs": 2, "batch_size": 32, "temperature": 0.7, "alpha": 3.0, "k_hard": 20, "fs": 128,
            "encode_batch_size": 7,
            "model": {"hidden_size": 128, "lstm_hidden_size": 64, "lstm_layers": 2, "attention_heads": 4, "dropout": 0.25},
            "optimizer": {"lr": 1e-3, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0}}


@pytest.mark.parametrize("channels,length,n", [(1, 100, 70), (3, 206, 40)])
def test_pretrain_and_encode(channels, length, n):
    from harness.methods import fantxent as fa
    torch.manual_seed(0)
    np.random.seed(0)
    X = np.random.default_rng(0).normal(size=(n, length, channels))
    model, log = fa.pretrain(X, settings(), "cpu")
    assert len(log) == 2 and np.all(np.isfinite(log))
    Z = fa.encode(model, X)
    assert Z.shape == (n, 128)
    Z_one = np.concatenate([fa.encode(model, X[i:i + 1]) for i in range(n)])
    assert np.allclose(Z, Z_one, atol=1e-5)


def test_run_matches_official_train_ssl(tmp_path, monkeypatch):
    """pretrain() gives the weights of the official train_ssl (same model, loader, loss, optimiser, seeds)."""
    from harness.methods import fantxent as fa
    s = settings()
    X = np.random.default_rng(1).normal(size=(64, 128, 2))
    torch.manual_seed(0)
    np.random.seed(0)
    ours, _ = fa.pretrain(X, s, "cpu")

    deterministic = torch.are_deterministic_algorithms_enabled()
    script = import_official("fantxent/src", "ssl_chb_mit_full_exp",
                             local_names=("models", "loss", "data_loaders", "utils", "ssl_chb_mit_full_exp"))
    torch.use_deterministic_algorithms(deterministic)  # the script switches it on when imported
    torch.manual_seed(0)
    np.random.seed(0)
    model, _ = fa.pretrain(X, s, "cpu", train=False)  # the same initial weights
    data = fa.official_data.CHBMITContrastiveDataset_v2(fa.as_input(X), np.zeros(len(X)))
    loader = torch.utils.data.DataLoader(data, batch_size=32, shuffle=True, drop_last=True)
    criterion = fa.official_loss.FrequencyAwareNTXentLoss("cpu", batch_size=32, temperature=0.7, alpha=3.0, k_hard=20, fs=128)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    monkeypatch.chdir(tmp_path)  # train_ssl saves a checkpoint under ./models/
    script.train_ssl(model, loader, "cpu", 2, opt, criterion, "test")
    for a, b in zip(ours.parameters(), model.parameters()):
        assert torch.allclose(a, b, atol=1e-6)


def test_placeholders_and_batch():
    from harness.methods import fantxent as fa
    s = settings()
    s["fs"] = None
    with pytest.raises(ValueError, match="placeholder"):
        fa.pretrain(np.zeros((40, 100, 1)), s, "cpu")
    with pytest.raises(ValueError, match="k_hard"):
        fa.pretrain(np.zeros((10, 100, 1)), settings(), "cpu")
