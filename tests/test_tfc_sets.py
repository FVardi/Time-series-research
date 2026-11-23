"""Checks of the TF-C sets conversion (D272) on small synthetic files in the distributed layout:
values arrive unchanged through HDF5, labels and official splits are on the captures table,
float labels are stored as integers, and non-integer labels stop the conversion."""

import numpy as np
import pytest
import torch

from harness.data import canonical, tfc_sets
from scripts.convert_tfc_sets import convert


def _files(folder, n_channels, length, float_labels=False, label_value=1.0):
    """Write train/val/test.pt like the TF-C files; returns {split: (samples, labels)}."""
    folder.mkdir(parents=True)
    rng = np.random.default_rng(0)
    out = {}
    for split, n in (("train", 4), ("val", 2), ("test", 3)):
        x = rng.standard_normal((n, n_channels, length))
        y = np.full(n, label_value) if float_labels else np.arange(n) % 2
        torch.save({"samples": torch.tensor(x), "labels": torch.tensor(y)}, folder / f"{split}.pt")
        out[split] = (x, y)
    return out


def test_conversion_is_exact(tmp_path):
    one = _files(tmp_path / "raw" / "tfc_epilepsy", 1, 178)
    three = _files(tmp_path / "raw" / "tfc_gesture", 3, 206, float_labels=True)
    convert(str(tmp_path / "raw"), str(tmp_path / "canonical"), ["epilepsy", "gesture"])
    meta = canonical.load_metadata(str(tmp_path / "canonical"), tfc_sets.DATASET)
    caps = meta["captures"].set_index(["run_id", "capture_id"])
    assert len(caps) == 2 * 9
    assert (caps.loc[("epilepsy", "test_000002")].label, caps.loc[("epilepsy", "test_000002")].official_split) == (0, "test")
    assert caps.loc[("gesture", "val_000001")].label == 1 and caps.label.dtype.kind == "i"
    rates = meta["channels"].set_index(["run_id", "channel"]).sample_rate_hz
    assert rates[("epilepsy", "x")] == 178.0 and rates[("gesture", "ch2")] == 100.0
    for run, files, names in (("epilepsy", one, ["x"]), ("gesture", three, ["ch0", "ch1", "ch2"])):
        for split, (x, _) in files.items():
            for i in range(len(x)):
                for c, name in enumerate(names):
                    y = canonical.load_signal(str(tmp_path / "canonical"), tfc_sets.DATASET, run, f"{split}_{i:06d}", name)
                    assert np.array_equal(y, x[i, c])


def test_non_integer_labels_stop(tmp_path):
    _files(tmp_path / "tfc_emg", 1, 1500, float_labels=True, label_value=0.5)
    with pytest.raises(AssertionError, match="non-integer"):
        tfc_sets.read(str(tmp_path / "tfc_emg"), "emg")
