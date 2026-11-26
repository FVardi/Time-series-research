"""Tests for the SleepGPT adapter. Skipped if the submodule external/sleepgpt is missing."""

import copy
import os
import random

import numpy as np
import pytest
import torch

from harness.methods.external import EXTERNAL

pytestmark = pytest.mark.skipif(not os.path.isfile(os.path.join(EXTERNAL, "sleepgpt", "main", "config.py")),
                                reason="external/sleepgpt not present")


def settings():
    """Small settings for fast tests (not the experiment's: the 'base' model, 1 epoch per stage, batch 4)."""
    stage = {"batch_size": 4, "accum_iter": 2, "min_lr": 1e-6, "warmup_lr": 2.5e-7, "weight_decay": 0.05}
    return {"model_arch": "backbone_base_patch200", "activation_checkpointing": False, "mask_ratio": 0.75, "drop_path_rate": 0.1, "loss_function": "l1",
            "optimizer": "adamw", "lr_policy": "cosine", "mixed_precision": True, "encode_batch_size": 5,
            "stage1": dict(stage, epochs=1, losses=["mtm", "itc", "itm"], lr=1e-4, warmup_steps=1,
                           mask_strategies="patches", augmentations=[0, 1, 2, 3, 4]),
            "stage2": dict(stage, epochs=1, losses=["mtm"], lr=2.5e-4, warmup_steps=0.1,
                           mask_strategies="all", augmentations=[1, 4, 6, 7])}


@pytest.mark.parametrize("channels,length", [(1, 100), (3, 206)])
def test_pretrain_and_encode(channels, length):
    from harness.methods import sleepgpt
    torch.manual_seed(0)
    X = np.random.default_rng(0).normal(size=(9, length, channels)).astype(np.float32)
    model, log = sleepgpt.pretrain(X, settings(), "cpu")
    assert len(log) == 2 and np.all(np.isfinite(log))
    assert model.length == 15 * 2 * (length // 30)  # 15 patches of an even length
    Z = sleepgpt.encode(model, X)
    assert Z.shape == (9, 2 * 384)  # time [CLS] + frequency [CLS] of the base model
    Z_one = np.concatenate([sleepgpt.encode(model, X[i:i + 1]) for i in range(9)])
    assert np.allclose(Z, Z_one, atol=1e-4)  # a series' vector does not depend on its batch


@pytest.mark.parametrize("length", [1500, 300])
def test_spectrogram_is_official_get_fft(length):
    """spectrogram() = the official get_fft wherever that runs (patch <= 256, window longer than 128 samples)."""
    from harness.methods import sleepgpt
    model = sleepgpt.build(settings(), 2, length)  # patch 100 / 20
    x = torch.randn(3, 2, model.length)
    ones = torch.ones(3, 2)
    expected, _ = model.transformer.official_get_fft(x, ones)
    got, _ = model.transformer.get_fft(x, ones)
    assert torch.allclose(got, expected, atol=1e-5)


@pytest.mark.parametrize("length", [100, 16000])
def test_spectrogram_where_official_fails(length):
    """Short windows (reflect pad) and patches > 256 (n_fft): 30 frames x 100 bins per channel, finite."""
    from harness.methods import sleepgpt
    model = sleepgpt.build(settings(), 1, length)
    spec, _ = model.transformer.get_fft(torch.randn(2, 1, model.length), torch.ones(2, 1))
    assert spec.shape == (2, 1, 30, 100) and torch.isfinite(spec).all()


def test_batch_is_official_collate():
    """make_batch() = the official Aug_BaseDataset.collate (3000-sample epochs, every channel present, no
    normalisation), same random state: mask draw, then the augmentations, per sample."""
    from harness.methods import sleepgpt
    channels, n = 2, 5
    x = torch.randn(n, channels, 3000)
    ds = sleepgpt.mask_drawer(channels, 0.75, None)
    ds.random_choose_channels, ds.select_channels = channels, np.arange(channels)
    ds.all_time, ds.need_normalize, ds.ods = False, False, False
    ds.transforms = sleepgpt.augmentations([0, 1, 2, 3, 4], 200)
    items = [{"x": (x[i], np.arange(channels)), "norms": False, "index": torch.tensor(i)} for i in range(n)]
    torch.manual_seed(3), random.seed(3)  # the augmentations draw from torch and from Python's random
    expected = ds.collate(items)
    torch.manual_seed(3), random.seed(3)
    got = sleepgpt.make_batch(x, sleepgpt.augmentations([0, 1, 2, 3, 4], 200), ds)
    assert torch.allclose(got["epochs"][0], expected["epochs"][0])
    assert torch.equal(got["random_mask"][0], expected["random_mask"][0])
    assert torch.equal(got["mask"][0], expected["mask"][0])


def test_stage_matches_lightning_trainer(monkeypatch):
    """run_stage() gives the weights Lightning's Trainer gives the official Model_Pre (training_step,
    configure_optimizers = get_optm.set_schedule, lr_scheduler_step), same batches, seed and settings (CPU, 32-bit)."""
    import lightning
    from harness.methods import sleepgpt
    s = settings()
    s["stage1"].update(epochs=2, warmup_steps=2)
    X = np.random.default_rng(2).normal(size=(12, 120, 2)).astype(np.float32)  # 3 batches of 4 per epoch
    torch.manual_seed(0)
    model = sleepgpt.build(s, 2, 120)
    twin = copy.deepcopy(model)
    data = torch.from_numpy(np.transpose(X, (0, 2, 1))).float()
    torch.manual_seed(1)
    batches = [sleepgpt.make_batch(data[i:i + 4], sleepgpt.augmentations([0], 8),
                                   sleepgpt.mask_drawer(2, 0.75, None)) for i in (0, 4, 8)] * 2
    monkeypatch.setattr(torch, "randperm", lambda n, **k: torch.arange(n))  # fixed order on both sides
    queue = list(batches)
    monkeypatch.setattr(sleepgpt, "make_batch", lambda *a: queue.pop(0))
    torch.manual_seed(5)
    sleepgpt.run_stage(model, X, s, "stage1", torch.device("cpu"),
                       [torch.Generator().manual_seed(0).get_state()])

    twin.hparams.config.update(sleepgpt.model_config(s, 2, 8, "stage1"))
    class Loader:  # a plain iterable: a DataLoader would draw a worker seed from the global stream per epoch
        __iter__ = lambda self: iter(batches[:3])
        __len__ = lambda self: 3

    class Data(lightning.LightningDataModule):  # set_schedule reads the steps from trainer.datamodule (max_steps -1)
        train_dataloader = lambda self: Loader()

    trainer = lightning.Trainer(max_epochs=2, accumulate_grad_batches=2, accelerator="cpu", precision="32",
                                logger=False, enable_checkpointing=False, enable_progress_bar=False,
                                enable_model_summary=False)
    torch.manual_seed(5)
    with sleepgpt.cpu_device_index():  # the code's .get_device() on CPU, as in run_stage
        trainer.fit(twin, datamodule=Data())
    assert trainer.global_step == 4
    for (name, a), (_, b) in zip(model.named_parameters(), twin.named_parameters()):
        assert torch.allclose(a, b, atol=1e-6), name


def test_checkpointing_gives_the_same_weights():
    """Activation checkpointing (D295) changes memory only: a run with it gives the weights of a run without it."""
    from harness.methods import sleepgpt
    s = settings()
    X = np.random.default_rng(4).normal(size=(9, 120, 2)).astype(np.float32)
    weights = []
    for checkpointing in (False, True):
        s["activation_checkpointing"] = checkpointing
        torch.manual_seed(0), random.seed(0)  # the augmentations also draw from Python's random
        model, log = sleepgpt.pretrain(X, s, "cpu")
        weights.append(dict(model.named_parameters()))
    for name, a in weights[0].items():
        assert torch.allclose(a, weights[1][name], atol=1e-6), name


def test_placeholder_raises():
    from harness.methods import sleepgpt
    s = settings()
    s["stage2"]["lr"] = None
    with pytest.raises(ValueError, match="stage2.lr"):
        sleepgpt.pretrain(np.zeros((4, 100, 1), np.float32), s, "cpu")
