"""Checks of the decimated MSSP statistics (harness/features/mssp_decimated.py) and of reading one
sensor's columns from a stored file (windows.cut_stored, D316)."""

import numpy as np
import pandas as pd

from harness import windows
from harness.features import mssp_decimated as m
from harness.features import stored_features

FS = 5e6


def test_bands():
    assert m.BANDS["AE"] == [(31250.0, 62500.0), (62500.0, 125000.0), (125000.0, 250000.0), (250000.0, 500000.0)]
    assert m.BANDS["UL"][0] == (625.0, 1250.0) and m.BANDS["UL"][-1] == (10000.0, 20000.0)
    assert m.BROADBAND == {"AE": (31250.0, 500000.0), "UL": (0.0, 20000.0)}


def test_shape_names_and_a_tone_lands_in_its_band():
    t = np.arange(50_000) / FS  # 10 ms is enough here
    X = np.stack([np.sin(2 * np.pi * 100e3 * t), np.sin(2 * np.pi * 5.6e3 * t)], axis=1)[None]  # AE 100 kHz, UL 5.6 kHz
    F = m.compute(X, ["AE", "UL"], FS)
    names = m.names(["AE", "UL"])
    assert F.shape == (1, 1, 154) == (1, 1, len(names)) and np.isfinite(F).all()
    value = dict(zip(names, F[0, 0]))
    assert abs(value["AE 62.5-125 kHz dominant_frequency"] - 100e3) < 2e3
    assert value["AE 62.5-125 kHz rms"] > 10 * value["AE 250-500 kHz rms"]
    assert abs(value["UL 5-10 kHz dominant_frequency"] - 5.6e3) < 200


def test_cut_stored_keeps_one_sensors_columns(tmp_path):
    path = str(tmp_path / "f.h5")
    names = m.names(["AE", "UL"])
    values = np.arange(3 * len(names), dtype=float).reshape(3, 1, len(names))
    with stored_features.create(path, 3, (1, len(names)), m.settings(["AE", "UL"], FS), names) as f:
        f["features"][:] = values
        f["run_id"][:] = ["r"] * 3
        f["capture_id"][:] = ["c0", "c1", "c2"]
    caps = pd.DataFrame({"run_id": "r", "capture_id": ["c2", "c0"], "n_samples": 500_000, "sample_rate_hz": FS})
    n_ae = len(m.names(["AE"]))
    X_ae, _ = windows.cut_stored(path, "mssp_decimated", caps, ["AE"], 500_000, FS)
    X_ul, _ = windows.cut_stored(path, "mssp_decimated", caps, ["UL"], 500_000, FS)
    X_both, _ = windows.cut_stored(path, "mssp_decimated", caps, ["AE", "UL"], 500_000, FS)
    assert np.array_equal(X_both, values[[2, 0]])
    assert np.array_equal(X_ae, values[[2, 0]][..., :n_ae]) and np.array_equal(X_ul, values[[2, 0]][..., n_ae:])
