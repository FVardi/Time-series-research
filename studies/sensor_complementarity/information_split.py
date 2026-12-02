"""Information split of the sensor-complementarity study (D319, D327): how much of what the probes explain about the
relative film thickness is unique to AE, unique to UL, or shared by both.

Usage (after run_splits.ps1, log_rms_probe.py and lightgbm_probe.py, from the repository root):
    uv run python studies/sensor_complementarity/information_split.py

Reads the test R² of AE only, UL only and both, per probe, target, split seed, label fraction and oil (all test sweeps,
and within each oil):
  ridge          results/per_oil.csv   (per_oil.py; its "all" rows equal splits.csv)
  ridge_log_rms  results/log_rms.csv   (log_rms_probe.py, D328: ridge with the RMS statistics logged)
  lightgbm       results/lightgbm.csv  (lightgbm_probe.py, D325)
Writes results/information_split.csv (one row per probe, target, oil, split seed and label fraction) and
results/information_split_summary.csv (mean and SD over the split seeds). No new fits: both views below are computed
from the three R².

1. Variance partitioning (commonality analysis; Borcard, Legendre & Drapeau 1992, Ecology 73:1045), in R² units:
       unique AE = R²(both) - R²(UL),  unique UL = R²(both) - R²(AE),
       shared    = R²(AE) + R²(UL) - R²(both),   unexplained = 1 - R²(both)
   A negative shared part means the two sensors explain more together than the sum of what each explains alone.
   Within an oil, R² is relative to that oil's variance of the target.
2. Gaussian partial information decomposition (Williams & Beer 2010) with the minimum-mutual-information (MMI)
   redundancy, in bits. For Gaussian variables and a one-dimensional target, a broad class of PID measures reduces to
   MMI (Barrett 2015, Phys. Rev. E 91:052802). For a linear-Gaussian model I(X; T) = -1/2 log2(1 - R²), so
       redundant   = min(I_AE, I_UL)
       unique s    = I_s - redundant          (one of the two is always zero under MMI)
       synergistic = I_both - I_AE - I_UL + redundant
   For LightGBM (non-linear) and a non-Gaussian target the bits are the Gaussian-channel equivalent of the test R²,
   not an exact mutual information (own reading, D327).

Both views describe what a probe reads out on the test sweeps, not all the information in the signals.
An R² at or below 0 counts as no information in the PID.
"""

import os

import numpy as np
import pandas as pd

RESULTS = os.path.join(os.path.dirname(__file__), "results")
INPUTS = {"ridge": "per_oil.csv", "ridge_log_rms": "log_rms.csv", "lightgbm": "lightgbm.csv"}  # probe -> its per-oil scores
KEYS = ["probe", "target", "oil", "label_fraction"]  # one information split per these and split seed


def bits(r2):
    """Mutual information in bits of a linear-Gaussian model with squared multiple correlation r2 (r2 <= 0: none)."""
    return -0.5 * np.log2(1.0 - max(r2, 0.0))


def split_one(r2_ae, r2_ul, r2_both):
    """Both views of the information split for one probe result (test R² of AE only, UL only, both)."""
    i_ae, i_ul, i_both = bits(r2_ae), bits(r2_ul), bits(r2_both)
    redundant = min(i_ae, i_ul)
    return {
        # variance partitioning, R² units
        "unique_ae_r2": r2_both - r2_ul,
        "unique_ul_r2": r2_both - r2_ae,
        "shared_r2": r2_ae + r2_ul - r2_both,
        "unexplained_r2": 1.0 - r2_both,
        # Gaussian PID with MMI redundancy, bits
        "info_ae_bits": i_ae,
        "info_ul_bits": i_ul,
        "info_both_bits": i_both,
        "redundant_bits": redundant,
        "unique_ae_bits": i_ae - redundant,
        "unique_ul_bits": i_ul - redundant,
        "synergistic_bits": i_both - i_ae - i_ul + redundant,
    }


def main():
    # all R² of both probes in one table, with a probe column
    scores = pd.concat([pd.read_csv(os.path.join(RESULTS, f)).assign(probe=p) for p, f in INPUTS.items()])
    # one row per probe, target, oil, split seed and label fraction, with the R² of each feature set side by side
    wide = scores.pivot_table(index=KEYS + ["split_seed"], columns="features", values="r2").reset_index()
    table = pd.DataFrame([{**{k: getattr(w, k) for k in KEYS + ["split_seed"]}, **split_one(w.ae, w.ul, w.both)}
                          for w in wide.itertuples()])
    table.to_csv(os.path.join(RESULTS, "information_split.csv"), index=False)

    # mean and SD over the split seeds
    summary = table.drop(columns="split_seed").groupby(KEYS).agg(["mean", "std"])
    summary.columns = [f"{c}_{s}" for c, s in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(os.path.join(RESULTS, "information_split_summary.csv"), index=False)

    # print the variance partitioning at 100 % labels (means over the split seeds)
    cols = ["unique_ae_r2_mean", "unique_ul_r2_mean", "shared_r2_mean", "unexplained_r2_mean", "synergistic_bits_mean"]
    with pd.option_context("display.width", 160, "display.precision", 3):
        print(summary[summary.label_fraction == 1.0][KEYS[:3] + cols].to_string(index=False))


if __name__ == "__main__":
    main()
