"""Check that the Herning conversion reproduces the source values exactly.

Converts the first 20 sweeps of a source file into a temporary folder and
compares every sample with the source. The source is the file named by the environment variable
HERNING_SOURCE (e.g. a file of the November campaign); skipped if it is not set or not present.
"""

import json
import os

import h5py
import numpy as np
import pytest

from harness.data import canonical, herning
from scripts.convert_herning import convert

SOURCE = os.environ.get("HERNING_SOURCE", "")  # the September source file was deleted (D285)
DATASET = "herning_lubricant"
N = 20


@pytest.mark.skipif(not os.path.exists(SOURCE), reason="source file not available")
def test_conversion_is_exact(tmp_path):
    convert(SOURCE, tmp_path, DATASET, "provisional", max_captures=N)
    meta = canonical.load_metadata(tmp_path, DATASET)
    assert meta["runs"].dataset[0] == DATASET and meta["runs"].status[0] == "provisional"
    assert "note" not in json.loads(meta["runs"].extras[0])  # the September note only on that run

    # Four tables, N captures, one telemetry row per capture, two channels.
    assert len(meta["captures"]) == N
    assert len(meta["telemetry"]) == N
    assert list(meta["channels"].channel) == ["AE", "UL"]
    # Captures are in time order.
    assert meta["captures"].tick_s.is_monotonic_increasing

    run_id = meta["runs"].run_id[0]
    with h5py.File(SOURCE, "r") as f:
        for row in meta["captures"].itertuples():
            for ch in herning.CHANNELS:
                source = f["sweeps"][row.source_name][ch]["voltage"][:]
                loaded = canonical.load_signal(tmp_path, DATASET, run_id, row.capture_id, ch)
                # Same values up to floating-point rounding (far below one code step).
                assert np.allclose(loaded, source, rtol=0, atol=1e-9)
                # A slice gives the same samples as the full signal.
                part = canonical.load_signal(tmp_path, DATASET, run_id, row.capture_id, ch, 1000, 5000)
                assert np.array_equal(part, loaded[1000:5000])
