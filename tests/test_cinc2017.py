"""Checks of the PhysioNet/CinC 2017 conversion and split (D298) on a small synthetic copy of the distributed
layout: values arrive unchanged through HDF5 with the header's gain as scale, label and record are on the captures
table, mismatched files stop the conversion, and the stratified random split keeps each recording on one side."""

import numpy as np
import pandas as pd
import pytest
from scipy.io import savemat

from harness import windows
from harness.data import canonical, cinc2017
from harness.labels import LABELS
from scripts.convert_cinc2017 import convert

RECORDS = {"A00001": ("N", 2700), "A00002": ("A", 4500), "A00003": ("O", 9000), "A00004": ("~", 3000)}


def _dataset(folder, records=RECORDS, gain="1000/mV"):
    """Write .hea/.mat pairs and REFERENCE-v3.csv; returns {record: values}."""
    rng = np.random.default_rng(0)
    (folder / "training2017").mkdir(parents=True)
    out = {}
    for r, (label, n) in records.items():
        x = rng.integers(-500, 500, size=(1, n)).astype(np.int16)
        savemat(folder / "training2017" / f"{r}.mat", {"val": x}, format="4")
        (folder / "training2017" / f"{r}.hea").write_text(
            f"{r} 1 300 {n} 05:00:00 01/01/2000\n{r}.mat 16+24 {gain} 16 0 -127 0 0 ECG\n")
        out[r] = x[0]
    pd.DataFrame([(r, lab) for r, (lab, _) in records.items()]).to_csv(folder / "REFERENCE-v3.csv",
                                                                         header=False, index=False)
    return out


def test_conversion_is_exact(tmp_path):
    values = _dataset(tmp_path / "raw")
    convert(str(tmp_path / "raw"), str(tmp_path / "canonical"))
    meta = canonical.load_metadata(str(tmp_path / "canonical"), cinc2017.DATASET)
    caps = meta["captures"].set_index("capture_id")
    assert (caps.loc["A00002", "label"], caps.loc["A00002", "record"], caps.loc["A00002", "n_samples"]) == ("A", "A00002", 4500)
    ch = meta["channels"].iloc[0]
    assert (ch.sample_rate_hz, ch.units, ch.scale, ch.offset) == (300.0, "mV", 1e-3, 0.0)
    for r, x in values.items():
        y = canonical.load_signal(str(tmp_path / "canonical"), cinc2017.DATASET, cinc2017.RUN_ID, r, "ecg")
        assert np.allclose(y, x / 1000.0)  # physical value = code / gain (mV)


def test_header_with_baseline():
    import tempfile, os
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "x.hea")
        open(p, "w").write("x 1 300 100\nx.mat 16+24 1000(5)/mV 16 0 0 0 0 ECG\n")
        assert cinc2017.header(p) == (300.0, 100, 1000.0, 5.0, "mV")


def test_missing_label_stops(tmp_path):
    _dataset(tmp_path / "raw")
    (tmp_path / "raw" / "REFERENCE-v3.csv").write_text("A00001,N\nA00002,A\nA00003,O\n")
    with pytest.raises(ValueError, match="only one of"):
        cinc2017.read(str(tmp_path / "raw"))


def test_stratified_random_split_keeps_recordings_and_classes():
    caps = pd.DataFrame({"record": [f"r{i}" for i in range(100)], "label": ["N"] * 60 + ["A"] * 20 + ["O"] * 15 + ["~"] * 5})
    caps["label"], caps["group"] = LABELS["cinc2017"](caps)
    parts = windows.random_parts(caps, 0.2, 0, stratify=True)
    train, test = parts["train"], parts["test"]
    assert len(test) == 20 and not set(train.record) & set(test.record)
    assert test.label.value_counts().to_dict() == {"N": 12, "A": 4, "O": 3, "~": 1}  # 20 % of every class
    assert windows.random_parts(caps, 0.2, 0, stratify=True)["test"].record.tolist() == test.record.tolist()  # fixed by the seed
