"""Ridge probe on the statistics with the RMS statistics log-transformed (D328), next to ridge and LightGBM.

Usage (after run_splits.ps1, from the repository root):
    uv run python studies/sensor_complementarity/log_rms_probe.py

Why: the relative film thickness is a product of powers of the operating conditions (Hamrock-Dowson), and the band
RMS grows steeply with speed and load; if that growth is roughly a power law, ln(RMS) is linear in the log conditions
and a linear probe fits it better on the log scale. Only the RMS statistics are logged (the simplest change, D328).

For each finished run that collect.py uses (both targets, split seeds 0-4, features both, ae, ul):
  1. the stored representations of seed 0 (standardised statistics), turned back into the statistics with the run's
     standardisation.json (x = z * std + mean; the run's own training-window mean and SD, D137);
  2. ln of every column named '... rms' (all positive; stops if not);
  3. the same label subsets and ridge fit as scripts/evaluate.py (evaluate.label_subset, unstratified;
     evaluate.ridge with seed 0, which standardises again with the training sweeps);
  4. scored like per_oil.py: all test sweeps and per oil, R² on the target's scale, MAE and mean error in h_rel units.
Writes results/log_rms.csv and results/log_rms_summary.csv (mean and SD over the split seeds) and prints the three
probes side by side for all test sweeps at each budget.
"""

import json
import os

import numpy as np
import pandas as pd

from collect import OUT, SETS, SPLITS, TARGETS, config_name, latest_run
from harness import evaluate
from per_oil import SEED, oil_of_rows, scores


def log_rms(folder, Z):
    """The run's standardised statistics Z back in their own units, with ln of the RMS columns."""
    st = json.load(open(os.path.join(folder, "standardisation.json")))
    X = Z * np.ravel(st["std"]) + np.ravel(st["mean"])  # undo the run's standardisation (D137)
    rms = np.array([name.endswith(" rms") for name in st["channels"]])
    if (X[:, rms] <= 0).any():
        raise ValueError(f"{folder}: an RMS statistic is not positive")
    X[:, rms] = np.log(X[:, rms])
    return X


def main():
    rows = []
    for target, t in TARGETS.items():
        for s in SPLITS:
            for v in SETS:
                folder = latest_run(config_name(v, t, s))
                if folder is None:
                    print(f"missing: {config_name(v, t, s)}")
                    continue
                oil, fractions = oil_of_rows(folder, "test")
                d = os.path.join(folder, f"seed_{SEED}")
                X_train, y_train = log_rms(folder, np.load(f"{d}/Z_train.npy")), np.load(f"{d}/y_train.npy")
                X_test, y_test = log_rms(folder, np.load(f"{d}/Z_test.npy")), np.load(f"{d}/y_test.npy")
                for fraction in fractions:
                    idx = evaluate.label_subset(y_train, fraction, SEED, stratify=False)  # as evaluate.py (D170)
                    pred = evaluate.ridge(X_train[idx], y_train[idx], SEED).predict(X_test)  # as evaluate.py
                    groups = [("all", np.ones(len(y_test), bool))] + [(o, oil == o) for o in sorted(set(oil))]
                    for name, m in groups:
                        rows.append({"target": target, "split_seed": s, "features": v, "label_fraction": fraction,
                                     "oil": name, **scores(y_test[m], pred[m], target == "log_h_rel")})
                print(f"done: {config_name(v, t, s)}", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(OUT, "log_rms.csv"), index=False)
    keys = ["target", "features", "label_fraction", "oil"]
    summary = table.groupby(keys).agg(n=("n", "mean"), r2_mean=("r2", "mean"), r2_sd=("r2", "std"),
                                      mae_h_rel_mean=("mae_h_rel", "mean"), mae_h_rel_sd=("mae_h_rel", "std"),
                                      bias_h_rel_mean=("bias_h_rel", "mean")).reset_index()
    summary.to_csv(os.path.join(OUT, "log_rms_summary.csv"), index=False)

    # mean test R² over the split seeds, all test sweeps: ridge, ridge with log RMS, LightGBM
    view = summary[summary.oil == "all"].set_index(keys[:3]).r2_mean.rename("ridge_log_rms").to_frame()
    for name, f in (("ridge", "per_oil_summary.csv"), ("lightgbm", "lightgbm_summary.csv")):
        other = pd.read_csv(os.path.join(OUT, f))
        view[name] = other[other.oil == "all"].set_index(keys[:3]).r2_mean
    with pd.option_context("display.width", 160, "display.precision", 3):
        print(view[["ridge", "ridge_log_rms", "lightgbm"]].reset_index().to_string(index=False))


if __name__ == "__main__":
    main()
