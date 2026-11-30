"""Compute feature sets for a dataset's training windows, as a table for feature_plots.ipynb.

Usage (from the repository root):
    uv run python studies/feature_comparison/compute.py studies/feature_comparison/configs/<config>.yaml

Writes runs/features/<date_time>_<name>/features.parquet: one row per window and channel, with the window's
capture, label and metadata, then one column per feature, named <set>.<feature>. Only training windows are
used, so nothing is learned from the test set (P19). Signals are as recorded, not standardised (P2), so the
amplitude features keep their units.
"""

import importlib.util
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import yaml

from harness import protocols, runs, windows
from harness.data import canonical

HERE = os.path.dirname(os.path.abspath(__file__))


def load_windows(cfg):
    """Training windows X (n, time, channels), their table (run, capture, start, label) and the sample rate."""
    meta = canonical.load_metadata(cfg["data_root"], cfg["dataset"])
    if "split" in cfg:
        if "features" in cfg["windows"]:
            raise ValueError("windows: features is set (Herning); compute.py needs the signals themselves")
        if "protocol" in cfg["split"]:  # Paderborn: one combination of the protocol (D216)
            cfg["split"] = protocols.PROTOCOLS[cfg["split"]["protocol"]](cfg["combination"])
        X, table = windows.prepare(cfg, meta)["train"]  # the test windows are cut too, and dropped here
        rate = cfg["windows"]["sample_rate_hz"]
        fs = 1.0 if rate == "as_recorded" else float(rate)  # rate not given (D275): cycles per sample
    else:  # whole captures with an official split (FordA)
        caps = meta["captures"][meta["captures"].official_split == "train"].reset_index(drop=True)
        X = canonical.load_captures(cfg["data_root"], cfg["dataset"], cfg["run_id"], caps.capture_id, cfg["channels"])
        table = caps[["run_id", "capture_id", "label"]].assign(start=0)
        fs = float(cfg["sample_rate_hz"])
    table = table[["run_id", "capture_id", "start", "label"]]
    # the metadata to plot against, from the captures and telemetry tables; the label is already there
    columns = [v for v in cfg["variables"] if v != "label"]
    info = windows.select(meta, {})[["run_id", "capture_id"] + columns]
    return X, table.merge(info, on=["run_id", "capture_id"], how="left", validate="many_to_one"), fs


def load_feature_set(name):
    """The module studies/feature_comparison/features/<name>.py."""
    spec = importlib.util.spec_from_file_location(f"features_{name}", os.path.join(HERE, "features", f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def feature_table(X, table, fs, channels, sets):
    """One row per window and channel; sets: {name: module with compute(x, fs)}, x a 1-D window."""
    rows = []
    for c, channel in enumerate(channels):
        for i, info in enumerate(table.to_dict("records")):
            values = {f"{name}.{k}": v for name, module in sets.items()
                      for k, v in module.compute(X[i, :, c], fs).items()}
            rows.append({**info, "channel": channel, **values})
    return pd.DataFrame(rows)


def main(config_path):
    cfg = runs.load_config(config_path)
    X, table, fs = load_windows(cfg)
    sets = {name: load_feature_set(name) for name in cfg["feature_sets"]}
    print(f"{len(X)} windows of {X.shape[1]} samples, {len(cfg['channels'])} channel(s)", flush=True)
    features = feature_table(X, table, fs, cfg["channels"], sets)

    folder = os.path.join("runs", "features", f"{datetime.now():%Y%m%d_%H%M%S}_{cfg['name']}")
    os.makedirs(folder)
    features.to_parquet(os.path.join(folder, "features.parquet"), index=False)
    with open(os.path.join(folder, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=None)  # shared parts merged in
    runs.save_json(os.path.join(folder, "git.json"), runs.git_commit())
    bad = features.select_dtypes(float).columns[~np.isfinite(features.select_dtypes(float)).all()]
    if len(bad):  # e.g. a constant window; reported, not changed
        print(f"columns with missing or infinite values: {list(bad)}")
    print(f"Done: {folder.replace(os.sep, '/')}")


if __name__ == "__main__":
    main(sys.argv[1])
