"""Tests for the CRT adapter. Skipped if the submodule external/crt is missing."""

import os

import numpy as np
import pytest
import torch

from harness.methods.external import EXTERNAL, import_official

pytestmark = pytest.mark.skipif(not os.path.isfile(os.path.join(EXTERNAL, "crt", "CRT.py")),
                                reason="external/crt not present")


def settings():
    """Small settings for fast tests (not the experiment's settings: width 32, 2 epochs)."""
    return {"epochs": 2, "batch_size": 16, "patch_len": 8, "dim": 32, "num_class": 2, "min_ratio": 0.3,
            "max_ratio": 0.8, "encode_batch_size": 7,
            "optimizer": {"lr": 1e-3, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0,
                          "plateau_factor": 0.9, "plateau_patience": 20}}


@pytest.mark.parametrize("channels,length", [(1, 100), (3, 206)])
def test_pretrain_and_encode(channels, length):
    from harness.methods import crt
    torch.manual_seed(0)
    X = np.random.default_rng(0).normal(size=(40, length, channels))
    model, log = crt.pretrain(X, settings(), "cpu")
    assert len(log) == 2 and np.all(np.isfinite(log))
    assert model.length == length - length % 16  # cut to a multiple of 2 x patch_len
    Z = crt.encode(model, X)
    assert Z.shape == (40, 32)
    Z_one = np.concatenate([crt.encode(model, X[i:i + 1]) for i in range(40)])
    assert np.allclose(Z, Z_one, atol=1e-5)  # a series' vector does not depend on its batch (the fix)


def test_encode_is_official_forward_up_to_type_embeddings():
    """With the type embeddings at zero (the only place the fix differs), encode() = the official TFR.forward."""
    from harness.methods import crt
    torch.manual_seed(0)
    X = np.random.default_rng(1).normal(size=(9, 128, 2))
    model, _ = crt.pretrain(X, settings(), "cpu", train=False)
    model.eval()
    with torch.no_grad():
        model.encoder.modal_embedding.zero_()
        expected = model.encoder(torch.from_numpy(crt.time_freq(X, model.length))).numpy()
    assert np.allclose(crt.encode(model, X), expected, atol=1e-6)


def test_one_run_matches_official_loop(tmp_path, monkeypatch):
    """pretrain() gives the weights of the official main.py:self_supervised_learning (same data, seed, settings)."""
    from harness.methods import crt
    s = settings()
    X = np.random.default_rng(2).normal(size=(24, 64, 1))
    torch.manual_seed(0)
    ours, _ = crt.pretrain(X, s, "cpu")

    official_main = import_official("crt", "main", local_names=("CRT", "base_models", "main"))
    torch.manual_seed(0)
    model, _ = crt.pretrain(X, s, "cpu", train=False)  # the same initial weights
    monkeypatch.chdir(tmp_path)
    # The official function pickles the whole model at the end; the classes imported by import_official cannot be
    # pickled by name, and the file is not needed: torch.save is skipped inside it.
    monkeypatch.setattr(official_main.torch, "save", lambda *args, **kwargs: None)
    official_main.self_supervised_learning(model, crt.time_freq(X, model.length), s["epochs"], s["optimizer"]["lr"],
                                           s["batch_size"], "cpu")
    for a, b in zip(ours.parameters(), model.parameters()):
        assert torch.allclose(a, b, atol=1e-6)


def test_time_freq_layout():
    from harness.methods import crt
    X = np.random.default_rng(3).normal(size=(2, 32, 1))
    out = crt.time_freq(X, 32)
    assert out.shape == (2, 1, 64)
    assert np.allclose(out[:, 0, :32], X[:, :, 0])
    assert np.allclose(out[:, 0, 32:48], np.abs(np.fft.fft(X[:, :, 0]))[:, :16], atol=1e-5)


def test_placeholders_and_length():
    from harness.methods import crt
    s = settings()
    s["patch_len"] = None
    with pytest.raises(ValueError, match="placeholder"):
        crt.pretrain(np.zeros((10, 100, 1)), s, "cpu")
    with pytest.raises(ValueError, match="shorter"):
        crt.usable_length(10, 8)
