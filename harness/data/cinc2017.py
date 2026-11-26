"""Reader for the PhysioNet/Computing in Cardiology Challenge 2017 training set (Clifford et al., 2017;
physionet.org/content/challenge-2017/1.0.0), as distributed (D298).

8,528 single-lead ECG recordings (AliveCor device) at 300 Hz, 9-61 s long, one class per recording: N (normal
sinus rhythm), A (atrial fibrillation), O (other rhythm), ~ (too noisy to classify). training2017/ holds one
WFDB record per recording: <name>.hea (header) and <name>.mat (MATLAB v4, variable 'val', the ADC values).
Labels: REFERENCE-v3.csv, the last revision of the labels on the challenge page (v0-v3; 'record,label' lines).
The challenge's test set is hidden, so the data have no official split (see configs/datasets/cinc2017.yaml).

One run, one capture per recording, one channel, stored as the integer ADC values exactly as in the file with
the header's gain as scale (1000 per mV: scale 1/1000, offset = baseline), at the recording's length (D6, D20).
Columns: label (from REFERENCE-v3.csv) and record (the recording's name).
"""

import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.io import loadmat

DATASET = "cinc2017"
RUN_ID = "training2017"
STREAM = "ecg"
CHANNEL = "ecg"
LABELS_FILE = "REFERENCE-v3.csv"
CLASSES = {"N", "A", "O", "~"}  # challenge page: normal, AF, other rhythm, noisy


def header(path):
    """(sampling rate, number of samples, gain per mV, baseline, units) of a single-signal WFDB header.
    Line 1: '<record> <signals> <rate> <samples> ...'; line 2: '<file> <format> <gain>[(<baseline>)]/<units> ...'."""
    with open(path) as f:
        lines = [ln.split() for ln in f if ln.strip() and not ln.startswith("#")]
    _, n_signals, rate, n_samples = lines[0][:4]
    if int(n_signals) != 1:
        raise ValueError(f"{path}: {n_signals} signals, expected 1")
    gain_field = lines[1][2]  # e.g. '1000/mV' or '1000(0)/mV'
    gain_part, units = gain_field.split("/")
    baseline = 0.0
    if "(" in gain_part:
        gain_part, base = gain_part.rstrip(")").split("(")
        baseline = float(base)
    return float(rate), int(n_samples), float(gain_part), baseline, units


def read_labels(folder):
    """{record: label} from REFERENCE-v3.csv; stops on an unknown class."""
    labels = dict(pd.read_csv(os.path.join(folder, LABELS_FILE), header=None, names=["record", "label"]).values)
    unknown = set(labels.values()) - CLASSES
    if unknown:
        raise ValueError(f"unknown classes {unknown} in {LABELS_FILE}")
    return labels


def read(folder):
    """Return (tables, signals) for the canonical writer; signals is a generator.
    folder: holds REFERENCE-v3.csv and training2017/ (the unzipped training2017.zip)."""
    labels = read_labels(folder)
    data = os.path.join(folder, "training2017")
    records = sorted(f[:-4] for f in os.listdir(data) if f.endswith(".hea"))
    if set(records) != set(labels):
        raise ValueError(f"{len(set(records) ^ set(labels))} records in only one of {LABELS_FILE} and training2017/")
    captures, info = [], {}
    for r in records:
        rate, n, gain, baseline, units = header(os.path.join(data, f"{r}.hea"))
        info[r] = (rate, gain, baseline, units)
        captures.append({"run_id": RUN_ID, "capture_id": r, "stream": STREAM, "source_name": f"training2017/{r}.mat",
                         "start_s": np.nan, "n_samples": n, "timing_accuracy": "not applicable",
                         "label": labels[r], "record": r})
    rates = {v[0] for v in info.values()}
    gains = {(v[1], v[2], v[3]) for v in info.values()}
    if len(rates) != 1 or len(gains) != 1:  # one channel row per run needs one rate and one scale
        raise ValueError(f"recordings differ in rate {rates} or gain/baseline/units {gains}")
    rate, (gain, baseline, units) = rates.pop(), gains.pop()

    def signals():
        for c in captures:
            x = loadmat(os.path.join(data, f"{c['capture_id']}.mat"))["val"]
            if x.shape != (1, c["n_samples"]):
                raise ValueError(f"{c['capture_id']}: shape {x.shape}, header says {c['n_samples']} samples")
            # stored as in the file; physical value = (code - baseline) / gain mV = code * scale + offset
            yield c["capture_id"], CHANNEL, x[0], 1.0 / gain, -baseline / gain, units

    files = [os.path.join(data, f"{r}.{e}") for r in records for e in ("hea", "mat")] + [os.path.join(folder, LABELS_FILE)]
    counts = pd.Series([c["label"] for c in captures]).value_counts().to_dict()
    runs = pd.DataFrame([{
        "dataset": DATASET, "run_id": RUN_ID,
        "status": "final",  # public benchmark (D7)
        "bearing": None, "lubricant": None,
        "source_name": f"training2017/*.mat, *.hea; {LABELS_FILE}",  # D24 for a run of many files
        "source_size_bytes": sum(os.path.getsize(p) for p in files),
        "source_mtime_utc": datetime.fromtimestamp(max(os.path.getmtime(p) for p in files), timezone.utc).isoformat(),
        "extras": json.dumps({"source": "physionet.org/content/challenge-2017/1.0.0", "labels": LABELS_FILE,
                              "recordings_per_class": counts}),
    }])
    channels = pd.DataFrame([{
        "run_id": RUN_ID, "stream": STREAM, "channel": CHANNEL, "sensor_type": "single-lead ECG (AliveCor)",
        "sample_rate_hz": rate, "units": units, "scale": 1.0 / gain, "offset": -baseline / gain,
        "x_origin_s": np.nan, "dtype": "int16",
    }])
    telemetry = pd.DataFrame(columns=["run_id", "capture_id"])  # no telemetry
    tables = {"runs": runs, "captures": pd.DataFrame(captures), "channels": channels, "telemetry": telemetry}
    return tables, signals()
