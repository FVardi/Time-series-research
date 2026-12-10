"""Step 0 of Paper 1 (D356): export the campaign's sweeps to one table. The only script here that uses the harness.

Usage (from the repository root, after the stored features are up to date; see README.md):
    uv run python papers/paper1_ae_ul/export_sweeps.py

Writes data/derived/herning_lubricant/paper1_sweeps.parquet: one row per sweep of the slip-ring-connected runs that
is not excluded (cool-down and VFD off, D312; and, as the same speed limits applied to the measured speed, sweeps
measured outside 50-3600 rpm, D360: 12 sweeps that read 0 rpm at the 100 rpm setpoint), in the harness's capture
order (windows.select), with
  run_id, capture_id, timestamp_utc     the sweep
  oil, load_kg, load_kg_measured        the run's lubricant, nominal clamp load and load-cell value (NaN above 74 kg)
  rpm_measured                          measured speed (telem_rpm_meas; the paper's speed, D360)
  rpm_command                           frequency-converter command x 59.5 (D55)
  rpm_target, temperature_step          the setpoints (telem_rpm_target, telem_temp_target)
  temperature_c                         housing temperature (Omron process value)
  AE ..., UL ...                        the 154 statistics of feature set mssp_decimated (D316), as stored
and, next to it, paper1_sweeps.json with the git commit, the runs and the row count.
The label is not exported: the paper's own film.py computes it from the operating point.
"""

import json
import os
import subprocess
import sys

import pandas as pd

sys.path.insert(0, os.getcwd())  # the harness, from the repository root
from harness import windows  # noqa: E402
from harness.data import canonical  # noqa: E402
from harness.features import mssp_decimated, stored_features  # noqa: E402
from harness.labels import HERNING, herning_operating_point  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RUNS, SWEEPS  # noqa: E402

DATA_ROOT, DATASET = "data/canonical", "herning_lubricant"
FEATURES_FILE = "data/derived/herning_lubricant/mssp_decimated.h5"
CHANNELS, RATE_HZ = ["AE", "UL"], 5_000_000


def main():
    meta = canonical.load_metadata(DATA_ROOT, DATASET)
    caps = windows.select(meta, {"run_id": RUNS})  # capture order as the study's configs (random splits depend on it)
    missing = sorted(set(RUNS) - set(caps.run_id))
    if missing:
        raise SystemExit(f"runs not converted yet: {missing}")
    ops = [herning_operating_point(c) for c in caps.itertuples()]  # (measured rpm, temperature) or None if excluded (D366)
    keep = [op is not None for op in ops]
    caps = caps[keep].reset_index(drop=True)
    ops = [op for op in ops if op is not None]
    extras = [json.loads(e)["test_parameters"] for e in caps.run_extras]
    table = pd.DataFrame({
        "run_id": caps.run_id, "capture_id": caps.capture_id, "timestamp_utc": caps.timestamp_utc,
        "oil": caps.run_lubricant,
        "load_kg": [e["expected_load_g"] / 1000 for e in extras],
        "load_kg_measured": pd.to_numeric(pd.Series([e.get("clamp_load_kg_measured") for e in extras]), errors="coerce"),
        "rpm_measured": caps.telem_rpm_meas, "rpm_command": caps.telem_vfd_cmd_hz * HERNING["rpm_per_cmd_hz"], "rpm_target": caps.telem_rpm_target,
        "temperature_c": [op[1] for op in ops], "temperature_step": caps.telem_temp_target})
    h = HERNING  # the speed limits of D312, applied to the measured speed as well (D360)
    table = table[table.rpm_measured.between(h["rpm_min"], h["rpm_max"])].reset_index(drop=True)
    names = mssp_decimated.names(CHANNELS)
    X = stored_features.load(FEATURES_FILE, table.run_id, table.capture_id,
                             mssp_decimated.settings(CHANNELS, RATE_HZ))[:, 0, :]
    table = pd.concat([table, pd.DataFrame(X, columns=names)], axis=1)
    os.makedirs(os.path.dirname(SWEEPS), exist_ok=True)
    table.to_parquet(SWEEPS, index=False)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "harness"], capture_output=True, text=True).stdout)
    with open(SWEEPS.replace(".parquet", ".json"), "w") as f:
        json.dump({"git_commit": commit, "harness_uncommitted_changes": dirty, "runs": RUNS, "rows": len(table),
                   "features_file": FEATURES_FILE}, f, indent=2)
    print(f"{len(table)} sweeps from {table.run_id.nunique()} runs -> {SWEEPS}")


if __name__ == "__main__":
    main()
