"""Reader for datasets of the UCR (univariate) and UEA (multivariate) classification archives in the .ts
format, as distributed (D275). FordA keeps its own reader (harness/data/forda.py, D27).

Files: <name>/<name>_TRAIN.ts and <name>_TEST.ts (timeseriesclassification.com/aeon-toolkit archives,
C:/Users/au808956/Documents/Data/raw/ucr_archive/Univariate_ts, C:/Users/au808956/Documents/Data/raw/uea_archive/Multivariate_ts). Lines starting with '#' describe the
dataset, '@' lines are the header, then one case per line after '@data': the channels separated by ':', the
values of a channel by ',', the class label last.

Converted as distributed: dataset and run '<archive>_<name>' in lower case (e.g. 'ucr_fordb', 'uea_epilepsy'),
one capture per case, label (as the file's string) and official split as columns, floats as they are (D6);
series of unequal length are stored at their own length. The archives give no sampling rate (NaN).
"""

import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd

STREAM = "series"
FOLDERS = {"UCR": "ucr_archive/Univariate_ts", "UEA": "uea_archive/Multivariate_ts"}


def dataset_id(archive, name):
    return f"{archive.lower()}_{name.lower()}"


def find(raw_root, name):
    """(archive, folder of the dataset) for a dataset name; stops if it is in neither archive."""
    for archive, sub in FOLDERS.items():
        folder = os.path.join(raw_root, sub, name)
        if os.path.isdir(folder):
            return archive, folder
    raise FileNotFoundError(f"{name} is in neither archive under {raw_root}")


def read_ts(path):
    """(description lines, header dict, cases): cases is a list of (list of 1-D arrays, label string)."""
    description, header, cases, in_data = [], {}, [], False
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if not in_data:
                if line.startswith("#"):
                    description.append(line[1:].strip())
                elif line.lower() == "@data":
                    in_data = True
                elif line.startswith("@"):
                    key, _, value = line[1:].partition(" ")
                    header[key.lower()] = value
                continue
            *dims, label = line.split(":")
            if "?" in line:
                raise ValueError(f"{path}: missing values, not handled (none in the D275 datasets)")
            cases.append(([np.array(d.split(","), dtype=np.float64) for d in dims], label.strip()))
    return description, header, cases


def read(folder, archive, name):
    """Return (tables, signals) for the canonical writer."""
    ds = dataset_id(archive, name)
    captures, signals, files, n_channels, description = [], [], {}, None, []
    for part in ("TRAIN", "TEST"):
        path = os.path.join(folder, f"{name}_{part}.ts")
        stat = os.stat(path)
        files[os.path.basename(path)] = {"size_bytes": stat.st_size,
                                         "mtime_utc": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat()}
        desc, header, cases = read_ts(path)
        description = description or desc
        split = part.lower()
        for i, (chans, label) in enumerate(cases):
            if n_channels is None:
                n_channels = len(chans)
            if len(chans) != n_channels or len({len(c) for c in chans}) != 1:
                raise ValueError(f"{path} case {i}: {len(chans)} channels of lengths {[len(c) for c in chans]}")
            capture_id = f"{split}_{i:05d}"
            captures.append({
                "run_id": ds, "capture_id": capture_id, "stream": STREAM,
                "source_name": f"{os.path.basename(path)}:case {i}",
                "start_s": np.nan,  # no time information in the archive
                "n_samples": len(chans[0]), "timing_accuracy": "not applicable",
                "label": label,  # as in the file (D30)
                "official_split": split,
            })
            names = channel_names(archive, n_channels)
            for c, x in enumerate(chans):
                signals.append((capture_id, names[c], x, 1.0, 0.0, "as distributed (unitless)"))
    runs = pd.DataFrame([{
        "dataset": ds, "run_id": ds,
        "status": "final",  # public benchmark (D7)
        "bearing": None, "lubricant": None,
        "source_name": "; ".join(files),  # D24, per file in extras
        "source_size_bytes": sum(f["size_bytes"] for f in files.values()),
        "source_mtime_utc": max(f["mtime_utc"] for f in files.values()),
        "extras": json.dumps({"files": files, "archive": archive, "name": name, "header": header,
                              "description": description}),
    }])
    channels = pd.DataFrame([{
        "run_id": ds, "stream": STREAM, "channel": c, "sensor_type": "unknown (see the description in extras)",
        "sample_rate_hz": np.nan,  # not given in the archive
        "units": "as distributed (unitless)", "scale": 1.0, "offset": 0.0, "x_origin_s": np.nan, "dtype": "float64",
    } for c in channel_names(archive, n_channels)])
    telemetry = pd.DataFrame(columns=["run_id", "capture_id"])  # no telemetry
    tables = {"runs": runs, "captures": pd.DataFrame(captures), "channels": channels, "telemetry": telemetry}
    return tables, signals


def channel_names(archive, n):
    """'x' for a univariate series (as FordA); 'dim0', 'dim1', ... in the file's order for UEA data."""
    return ["x"] if archive == "UCR" and n == 1 else [f"dim{k}" for k in range(n)]
