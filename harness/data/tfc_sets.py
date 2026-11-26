"""Reader for the six TF-C datasets as distributed by the TF-C authors (D272).

Zhang et al. (2022), "Self-Supervised Contrastive Pre-Training for Time Series via
Time-Frequency Consistency", github.com/mims-harvard/TFC-pretraining. Figshare articles:
SleepEEG 19930178, Epilepsy 19930199 (version 2, the January 2023 re-split), HAR 19930244,
Gesture 19930247, ECG 19930253, EMG 19930250. FD-A/FD-B, the seventh and eighth TF-C sets,
are dataset 'fd' (D39).

Each folder holds train.pt, val.pt and test.pt: a dict with 'samples' (n, channels, length)
and 'labels' (n,). Converted exactly as distributed, as FD-A/FD-B (D39): one capture per
window, class label and official split as columns, values stored as they are. Quirks of the
files are recorded in docs/datasets/tfc_sets.md, not fixed (P4).
"""

import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch

DATASET = "tfc_sets"
STREAM = "window"
SPLITS = ("train", "val", "test")

# Per run (one per TF-C dataset): channel names, in the files' order, and the sampling rate from
# the TF-C README. The README does not name the channels of HAR and Gesture beyond "three body
# linear acceleration channels" (HAR) and "three linear acceleration channels" (Gesture).
SETS = {
    "sleepeeg": {"channels": ["x"], "sample_rate_hz": 100.0},  # README table: 100 Hz
    "epilepsy": {"channels": ["x"], "sample_rate_hz": 178.0},  # README text: 178 Hz (its table says 174)
    "har": {"channels": ["ch0", "ch1", "ch2"], "sample_rate_hz": 50.0},  # README table: 50 Hz
    "gesture": {"channels": ["ch0", "ch1", "ch2"], "sample_rate_hz": 100.0},  # README: 100 Hz "presumed"
    "ecg": {"channels": ["x"], "sample_rate_hz": 300.0},  # README table: 300 Hz
    "emg": {"channels": ["x"], "sample_rate_hz": 4000.0},  # README table: 4,000 Hz
}


def read(folder, run_id):
    """Return (tables, signals) for the canonical writer.

    folder: the folder with train.pt, val.pt and test.pt (e.g. C:/Users/au808956/Documents/Data/raw/tfc_epilepsy).
    run_id: one of SETS (one run per TF-C dataset).
    """
    channel_names = SETS[run_id]["channels"]
    captures, signals, files = [], [], {}
    for split in SPLITS:
        path = os.path.join(folder, f"{split}.pt")
        stat = os.stat(path)
        files[os.path.basename(path)] = {
            "size_bytes": stat.st_size,
            "mtime_utc": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
        }
        data = torch.load(path, weights_only=True)  # plain tensors only, no code is run
        samples = data["samples"].numpy()
        labels = data["labels"].numpy()
        assert samples.ndim == 3 and samples.shape[1] == len(channel_names), f"unexpected shape {samples.shape} in {path}"
        assert len(labels) == len(samples), f"{len(labels)} labels for {len(samples)} windows in {path}"
        # Some files store the labels as floats (HAR, Gesture); they must be whole numbers.
        assert np.array_equal(labels, np.round(labels)), f"non-integer labels in {path}"
        for i in range(len(samples)):
            capture_id = f"{split}_{i:06d}"
            captures.append({
                "run_id": run_id,
                "capture_id": capture_id,
                "stream": STREAM,
                "source_name": f"{os.path.basename(path)}:row {i}",
                "start_s": np.nan,  # position in the original recording is not given
                "n_samples": samples.shape[2],
                "timing_accuracy": "not applicable",
                # Class label as in the file and the official split, on the captures table (D31, D39).
                "label": int(labels[i]),
                "official_split": split,
            })
            # Values are floats in the files, so they are stored as floats (D6): scale 1, offset 0.
            for c, name in enumerate(channel_names):
                signals.append((capture_id, name, samples[i, c], 1.0, 0.0, "unknown (as distributed)"))

    runs = pd.DataFrame([{
        "dataset": DATASET,
        "run_id": run_id,
        "status": "final",  # public benchmark (D7)
        "bearing": None,
        "lubricant": None,
        "source_name": "; ".join(files),  # D24, per file in extras
        "source_size_bytes": sum(f["size_bytes"] for f in files.values()),
        "source_mtime_utc": max(f["mtime_utc"] for f in files.values()),
        "extras": json.dumps({"files": files, "note": "TF-C preprocessing; recording and subject per window "
                              "not given. Quirks: docs/datasets/tfc_sets.md (D272)."}),
    }])
    channels = pd.DataFrame([{
        "run_id": run_id,
        "stream": STREAM,
        "channel": name,
        "sensor_type": "unknown (as distributed)",
        "sample_rate_hz": SETS[run_id]["sample_rate_hz"],
        "units": "unknown (as distributed)",
        "scale": 1.0,
        "offset": 0.0,
        "x_origin_s": np.nan,
        "dtype": str(samples.dtype),
    } for name in channel_names])
    telemetry = pd.DataFrame(columns=["run_id", "capture_id"])  # no telemetry
    tables = {"runs": runs, "captures": pd.DataFrame(captures), "channels": channels, "telemetry": telemetry}
    return tables, signals
