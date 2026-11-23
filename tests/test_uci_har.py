"""Checks of the UCI HAR conversion (D273) on a small synthetic copy of the distributed layout:
values arrive unchanged through HDF5, and label, activity, subject and official split are on the
captures table; a signal file with a wrong row length stops the conversion."""

import numpy as np
import pytest

from harness.data import canonical, uci_har
from scripts.convert_uci_har import convert


def _dataset(folder, length=128):
    """Write a two-part copy of the layout with 3 / 2 windows; returns {part: {channel: values}}."""
    rng = np.random.default_rng(0)
    (folder).mkdir(parents=True)
    (folder / "activity_labels.txt").write_text("1 WALKING\n2 WALKING_UPSTAIRS\n3 WALKING_DOWNSTAIRS\n"
                                                "4 SITTING\n5 STANDING\n6 LAYING\n")
    out = {}
    for part, labels, subjects in (("train", [1, 6, 4], [1, 1, 3]), ("test", [2, 5], [2, 9])):
        (folder / part / "Inertial Signals").mkdir(parents=True)
        np.savetxt(folder / part / f"y_{part}.txt", labels, fmt="%d")
        np.savetxt(folder / part / f"subject_{part}.txt", subjects, fmt="%d")
        out[part] = {}
        for name in uci_har.CHANNELS:
            x = rng.standard_normal((len(labels), length))
            np.savetxt(folder / part / "Inertial Signals" / f"{name}_{part}.txt", x, fmt="%.7e")
            out[part][name] = np.loadtxt(folder / part / "Inertial Signals" / f"{name}_{part}.txt")
    return out


def test_conversion_is_exact(tmp_path):
    values = _dataset(tmp_path / "UCI HAR Dataset")
    convert(str(tmp_path / "UCI HAR Dataset"), str(tmp_path / "canonical"))
    meta = canonical.load_metadata(str(tmp_path / "canonical"), uci_har.DATASET)
    caps = meta["captures"].set_index("capture_id")
    c = caps.loc["train_00001"]
    assert (c.label, c.activity, c.subject, c.official_split) == (6, "LAYING", 1, "train")
    assert caps.loc["test_00001"].subject == 9
    assert set(meta["channels"].units) == {"g", "rad/s"} and set(meta["channels"].sample_rate_hz) == {50.0}
    for part, chans in values.items():
        for name, x in chans.items():
            for i in range(len(x)):
                y = canonical.load_signal(str(tmp_path / "canonical"), uci_har.DATASET, uci_har.RUN_ID, f"{part}_{i:05d}", name)
                assert np.array_equal(y, x[i])


def test_wrong_row_length_stops(tmp_path):
    _dataset(tmp_path / "UCI HAR Dataset", length=127)
    with pytest.raises(AssertionError, match="unexpected shape"):
        uci_har.read(str(tmp_path / "UCI HAR Dataset"))


def test_labels_are_activity_and_subject(tmp_path):
    from harness.labels import LABELS
    _dataset(tmp_path / "UCI HAR Dataset")
    tables, _ = uci_har.read(str(tmp_path / "UCI HAR Dataset"))
    labels, groups = LABELS["uci_har"](tables["captures"])
    assert labels == ["WALKING", "LAYING", "SITTING", "WALKING_UPSTAIRS", "STANDING"] and groups == [1, 1, 3, 2, 9]
