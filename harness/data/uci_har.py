"""Reader for UCI HAR, "Human Activity Recognition Using Smartphones" (Reyes-Ortiz et al., 2013;
UCI repository id 240, doi 10.24432/C54S4K), as distributed (D273).

30 volunteers, a smartphone on the waist, 6 activities. The folder 'UCI HAR Dataset' holds train/
and test/ (the official split: 21 / 9 volunteers), each with y_<part>.txt (activity 1-6),
subject_<part>.txt (1-30) and 'Inertial Signals/' with nine files, one per signal: every row is
one window of 128 samples (2.56 s at 50 Hz, 50 % overlap between consecutive windows, README).
The 561-feature vectors (X_<part>.txt) are derived features, not signals, and are not converted.

Converted as distributed: one capture per window, label, activity name, subject and official split
as columns, values stored as they are (floats in the text files, D6).
"""

import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd

DATASET = "uci_har"
RUN_ID = "uci_har"
STREAM = "window"
PARTS = ("train", "test")
SAMPLE_RATE_HZ = 50.0  # README: "a constant rate of 50Hz"

# The nine signal files, in the files' alphabetical order, with units and sensor from the README.
CHANNELS = {
    "body_acc_x": ("g", "accelerometer, body part (total minus gravity, 0.3 Hz Butterworth low-pass)"),
    "body_acc_y": ("g", "accelerometer, body part (total minus gravity, 0.3 Hz Butterworth low-pass)"),
    "body_acc_z": ("g", "accelerometer, body part (total minus gravity, 0.3 Hz Butterworth low-pass)"),
    "body_gyro_x": ("rad/s", "gyroscope"),
    "body_gyro_y": ("rad/s", "gyroscope"),
    "body_gyro_z": ("rad/s", "gyroscope"),
    "total_acc_x": ("g", "accelerometer, total"),
    "total_acc_y": ("g", "accelerometer, total"),
    "total_acc_z": ("g", "accelerometer, total"),
}


def _file_info(path):
    stat = os.stat(path)
    return {"size_bytes": stat.st_size,
            "mtime_utc": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat()}


def read(folder):
    """Return (tables, signals) for the canonical writer. folder: the 'UCI HAR Dataset' folder."""
    activities = dict(np.loadtxt(os.path.join(folder, "activity_labels.txt"), dtype=str))  # '1' -> 'WALKING'
    captures, signals, files = [], [], {}
    for part in PARTS:
        y_path = os.path.join(folder, part, f"y_{part}.txt")
        s_path = os.path.join(folder, part, f"subject_{part}.txt")
        labels = np.loadtxt(y_path, dtype=int)
        subjects = np.loadtxt(s_path, dtype=int)
        values = {}
        for name in CHANNELS:
            path = os.path.join(folder, part, "Inertial Signals", f"{name}_{part}.txt")
            values[name] = np.loadtxt(path, dtype=np.float64)  # one row per window
            files[f"{part}/Inertial Signals/{name}_{part}.txt"] = _file_info(path)
            assert values[name].shape == (len(labels), 128), f"unexpected shape {values[name].shape} in {path}"
        files[f"{part}/y_{part}.txt"] = _file_info(y_path)
        files[f"{part}/subject_{part}.txt"] = _file_info(s_path)
        assert len(subjects) == len(labels), f"{len(subjects)} subjects for {len(labels)} windows in {part}"
        for i in range(len(labels)):
            capture_id = f"{part}_{i:05d}"
            captures.append({
                "run_id": RUN_ID,
                "capture_id": capture_id,
                "stream": STREAM,
                "source_name": f"{part}/Inertial Signals/*_{part}.txt:row {i}",
                "start_s": np.nan,  # position in the recording is not given
                "n_samples": 128,
                "timing_accuracy": "not applicable",
                # Label and activity as in the files, subject, official split (D31).
                "label": int(labels[i]),
                "activity": activities[str(labels[i])],
                "subject": int(subjects[i]),
                "official_split": part,
            })
            for name in CHANNELS:
                signals.append((capture_id, name, values[name][i], 1.0, 0.0, CHANNELS[name][0]))

    runs = pd.DataFrame([{
        "dataset": DATASET,
        "run_id": RUN_ID,
        "status": "final",  # public benchmark (D7)
        "bearing": None,
        "lubricant": None,
        "source_name": "UCI HAR Dataset (train/, test/)",  # D24, per file in extras
        "source_size_bytes": sum(f["size_bytes"] for f in files.values()),
        "source_mtime_utc": max(f["mtime_utc"] for f in files.values()),
        "extras": json.dumps({"files": files, "note": "Windows of 128 samples, 50 % overlap within a recording; "
                              "recording boundaries not given. 561-feature vectors not converted (D273)."}),
    }])
    channels = pd.DataFrame([{
        "run_id": RUN_ID,
        "stream": STREAM,
        "channel": name,
        "sensor_type": sensor,
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "units": units,
        "scale": 1.0,
        "offset": 0.0,
        "x_origin_s": np.nan,
        "dtype": "float64",
    } for name, (units, sensor) in CHANNELS.items()])
    telemetry = pd.DataFrame(columns=["run_id", "capture_id"])  # no telemetry
    tables = {"runs": runs, "captures": pd.DataFrame(captures), "channels": channels, "telemetry": telemetry}
    return tables, signals
