"""derive_features.py --update (D330): rows already stored are copied, only new captures are computed."""

import types

import numpy as np
import pandas as pd

from harness.data import canonical
from harness.features import stored_features
from scripts import derive_features

CALLS = []


def fake_set():
    """A feature set that records which captures it computes: the mean of each channel, as one window."""
    def compute(X, channels, fs):
        CALLS.append(float(X[0, 0, 0]))
        return X.mean(axis=1)[:, None, :]
    return types.SimpleNamespace(compute=compute, settings=lambda ch, fs: {"channels": list(ch), "fs": float(fs)},
                                 names=lambda ch: list(ch))


def write_run(root, run_id, start_value):
    """One run of two captures, one channel, int16 codes = start_value + capture number."""
    caps = pd.DataFrame({"run_id": run_id, "capture_id": ["c0", "c1"], "stream": "s", "n_samples": 8})
    tables = {"runs": pd.DataFrame([{"dataset": "d", "run_id": run_id, "lubricant": "x", "extras": "{}"}]),
              "captures": caps,
              "channels": pd.DataFrame([{"run_id": run_id, "stream": "s", "channel": "x", "sample_rate_hz": 1.0}]),
              "telemetry": caps[["run_id", "capture_id"]]}
    signals = [(c, "x", np.full(8, start_value + i, dtype=np.int16), 1.0, 0.0, "V") for i, c in enumerate(["c0", "c1"])]
    canonical.write_run(root, "d", run_id, tables, signals)


def test_update_copies_old_rows_and_computes_new(tmp_path, monkeypatch):
    monkeypatch.setitem(derive_features.FEATURE_SETS, "fake", fake_set())
    root, path = str(tmp_path / "canonical"), str(tmp_path / "derived" / "f.h5")
    write_run(root, "r1", 10)
    derive_features.main(root, "d", "fake", path)
    assert CALLS[1:] == [10.0, 11.0]  # CALLS[0]: the first capture, computed once for the row shape

    write_run(root, "r2", 20)  # a new run arrives
    CALLS.clear()
    derive_features.main(root, "d", "fake", path, update=True)
    assert CALLS[1:] == [20.0, 21.0]  # only the new run is computed (after the shape probe)
    X = stored_features.load(path, ["r1", "r1", "r2", "r2"], ["c0", "c1", "c0", "c1"], {"channels": ["x"], "fs": 1.0})
    assert X[:, 0, 0].tolist() == [10.0, 11.0, 20.0, 21.0]
