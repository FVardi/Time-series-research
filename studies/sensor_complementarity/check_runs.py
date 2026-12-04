"""Stop if a slip-ring-connected run of herning_lubricant is converted but not yet in the study (D330).

Usage: uv run python studies/sensor_complementarity/check_runs.py
Compares the converted runs with test_parameters.slip_ring 'connected' to the run list in
configs/datasets/herning_lubricant.yaml and prints the run IDs to add there.
"""

import json
import os
import sys
from pathlib import Path

from harness import runs
from harness.data import canonical

os.chdir(Path(__file__).resolve().parents[2])
cfg = runs.load_config("configs/datasets/herning_lubricant.yaml")
meta = canonical.load_metadata(cfg["data_root"], cfg["dataset"])
connected = [r.run_id for r in meta["runs"].itertuples()
             if json.loads(r.extras)["test_parameters"].get("slip_ring") == "connected"]
missing = sorted(set(connected) - set(cfg["split"]["captures"]["run_id"]))
if missing:
    sys.exit("Connected runs not in the study yet; add them to split.captures.run_id in "
             "configs/datasets/herning_lubricant.yaml:\n  " + "\n  ".join(missing))
print(f"all {len(connected)} connected runs are in the study")
