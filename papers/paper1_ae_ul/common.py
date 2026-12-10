"""Shared settings of Paper 1 (AE/UL sensor complementarity on the Herning lubricant campaign; D356).

Every analysis script in this folder starts from one table, SWEEPS (written once by export_sweeps.py): one row per
labelled sweep with its operating point and the 154 banded statistics. Nothing here imports the harness.
"""

import os

import numpy as np
import pandas as pd

import film

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
SWEEPS = os.path.join(HERE, "..", "..", "data", "derived", "herning_lubricant", "paper1_sweeps.parquet")

# The slip-ring-connected runs of the campaign (D316, D318): Keratech 22 and Foodlube Hi-Power 22 at 14, 60 and
# 150 kg, Foodlube High Torq 150 at 14, 60 and 150 kg. The twins with the slip ring lifted are not used.
RUNS = ["herning_lubricant_20261109_114623", "herning_lubricant_20261112_085645", "herning_lubricant_20261117_095407",
        "herning_lubricant_20261119_102430", "herning_lubricant_20261120_092036", "herning_lubricant_20261122_123912",
        "herning_lubricant_20261124_084811", "herning_lubricant_20261201_083638", "herning_lubricant_20261208_041230"]

SEED = 0  # probe seed: label subsets, cross-validation folds, LightGBM (as the study, D239)
SPLIT_SEEDS = [0, 1, 2, 3, 4]  # random 80/20 splits of the sweeps (D317)
TEST_FRACTION = 0.2
LABEL_FRACTIONS = [0.01, 0.1, 1.0]  # label budgets (as Herning, D40)
SETS = {"both": ("AE", "UL"), "ae": ("AE",), "ul": ("UL",)}  # feature sets (D316)
TARGETS = ("h_rel", "log_h_rel")  # relative film thickness and its log (D309, D320)


def load_sweeps(runs=RUNS):
    """The sweep table of the given runs, in the exported order, with h_rel and the condition bins added.
    h_rel (film.py) from the measured speed and housing temperature and the nominal load (D360).
    speed_bin, temperature_bin: the speed setpoint and temperature step nearest to the sweep's measured values (D360),
    the strata of the conditional analyses.
    Returns the table and the feature matrix X (sweeps, 154) as float64, columns in the table's feature order."""
    sweeps = pd.read_parquet(SWEEPS)
    sweeps = sweeps[sweeps.run_id.isin(runs)].reset_index(drop=True)
    sweeps["h_rel"] = [film.relative_film_thickness(n, t, f, oil) for n, t, f, oil in
                       zip(sweeps.rpm_measured, sweeps.temperature_c, sweeps.load_kg, sweeps.oil)]
    sweeps["speed_bin"] = nearest(sweeps.rpm_measured, sweeps.rpm_target.unique())
    sweeps["temperature_bin"] = nearest(sweeps.temperature_c, sweeps.temperature_step.unique())
    X = sweeps[feature_names(sweeps)].to_numpy(dtype=np.float64)
    return sweeps, X


def nearest(values, levels):
    """The level nearest to each value (bins with edges midway between neighbouring setpoints)."""
    levels = np.sort(np.asarray(levels, dtype=float))
    return levels[np.abs(np.asarray(values, dtype=float)[:, None] - levels).argmin(1)]


def feature_names(sweeps):
    """The 154 statistic columns ('AE ...' and 'UL ...'), in the exported order."""
    return [c for c in sweeps.columns if c.startswith(("AE ", "UL "))]


def target(sweeps, name):
    """The target vector: h_rel or ln h_rel."""
    h = sweeps.h_rel.to_numpy(dtype=np.float64)
    return np.log(h) if name == "log_h_rel" else h
