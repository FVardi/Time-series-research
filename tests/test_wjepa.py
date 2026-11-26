"""Tests for the W-JEPA adapter. Skipped if the submodule external/wjepa is missing."""

import copy
import os

import numpy as np
import pytest
import torch

from harness.methods.external import EXTERNAL

pytestmark = pytest.mark.skipif(not os.path.isdir(os.path.join(EXTERNAL, "wjepa", "util")),
                                reason="external/wjepa not present")


def settings():
    """Small settings for fast tests (not the experiment's settings: a tiny encoder, 2 epochs)."""
    return {"epochs": 2, "batch_size": 16, "budget": 34000, "mask_ratio": 0.65, "reg_coeff": 0.0625,
            "ema": {"start": 0.998, "end": 1.0, "scale_factor": 1.25},
            "encoder": {"embed_dim": 32, "depth": 2, "num_heads": 2, "mlp_ratio": 4.0},
            "predictor": {"predictor_embed_dim": 16, "predictor_depth": 1, "predictor_num_heads": 2},
            "wavelet": {"wavelet": "db4", "wavelet_level": 4, "wavelet_tokens_per_level": 2},
            "optimizer": {"lr": 2e-4, "min_lr": 1e-6, "warmup_epochs": 1, "betas": [0.9, 0.999], "eps": 1e-8,
                          "weight_decay": 0.05},
            "encode_batch_size": 7}


@pytest.mark.parametrize("channels", [1, 3])
def test_pretrain_and_encode(channels):
    from harness.methods import wjepa
    torch.manual_seed(0)
    X = np.random.default_rng(0).normal(size=(40, 100, channels))
    model, log = wjepa.pretrain(X, settings(), "cpu")
    assert len(log) == 2 and np.all(np.isfinite(log))
    Z = wjepa.encode(model, X)
    assert Z.shape == (40, 10 * channels * 32)  # 10 tokens per channel, flattened
    Z_one = np.concatenate([wjepa.encode(model, X[i:i + 1]) for i in range(40)])
    assert np.allclose(Z, Z_one, atol=1e-5)  # a series' vector does not depend on its batch


def test_one_epoch_matches_official(monkeypatch):
    """One epoch of the adapter gives the weights of the official train_one_epoch (same batch, same RNG)."""
    from harness.methods import wjepa
    s = settings()
    s["epochs"] = 1
    X = np.random.default_rng(1).normal(size=(16, 128, 2))  # one batch
    monkeypatch.setattr(wjepa, "epoch_indices", lambda sources, budget, rng: np.arange(len(sources)))
    torch.manual_seed(0)
    ours, _ = wjepa.pretrain(X, s, "cpu")

    # Official: the same initial weights, the same optimiser and learning rate, train_one_epoch without logging.
    torch.manual_seed(0)
    model, _ = wjepa.pretrain(X, s, "cpu", train=False)
    target = copy.deepcopy(model.context_encoder).requires_grad_(False)
    o = s["optimizer"]
    opt = torch.optim.AdamW(list(model.context_encoder.parameters()) + list(model.predictor.parameters()),
                            lr=wjepa.official_engine.cosine_scheduler(o["lr"], o["min_lr"], 1, o["warmup_epochs"])[0],
                            betas=tuple(o["betas"]), eps=o["eps"], weight_decay=o["weight_decay"])
    class NoBar(list):  # tqdm stand-in: iterates, ignores progress output
        def set_postfix(self, *args, **kwargs):
            pass
    monkeypatch.setattr(wjepa.official_engine, "tqdm", lambda it, **kwargs: NoBar(it))
    monkeypatch.setattr(wjepa.official_engine.wandb, "log", lambda *a, **k: None, raising=False)
    loader = [wjepa.as_input(X)]  # the one batch; a DataLoader would draw from torch's RNG before the masks
    masking = wjepa.official_masking.RandomTubeMasking1D(num_patches=model.context_encoder.num_patches, mask_ratio=0.65)
    np.random.randint(2**31)  # the adapter draws its epoch seed here; keep the RNG streams aligned
    wjepa.official_engine.train_one_epoch(model, target, loader, opt, "cpu", 0, masking, 0.998, 1.0, 1)
    for a, b in zip(ours.context_encoder.parameters(), model.context_encoder.parameters()):
        assert torch.allclose(a, b, atol=1e-6)
    for a, b in zip(ours.target_encoder.parameters(), target.parameters()):
        assert torch.allclose(a, b, atol=1e-6)


def test_epoch_indices_budget():
    from harness.methods import wjepa
    rng = np.random.default_rng(0)
    sources = np.repeat([0, 1, 2], [10, 100, 5000])
    idx = wjepa.epoch_indices(sources, 3000, rng)
    assert np.array_equal(np.bincount(sources[idx]), [1000, 1000, 1000])  # balanced, with replacement where needed
    assert np.array_equal(np.sort(wjepa.epoch_indices(np.zeros(50, int), 3000, rng)), np.arange(50))  # all, once


def test_placeholders():
    from harness.methods import wjepa
    s = settings()
    s["budget"] = None
    with pytest.raises(ValueError, match="placeholder"):
        wjepa.pretrain(np.zeros((10, 100, 1)), s, "cpu")
