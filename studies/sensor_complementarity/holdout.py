"""Held-out operating conditions for the sensor-complementarity study (D330).

Usage (from the repository root, after the stored features are up to date):
    uv run python studies/sensor_complementarity/holdout.py

The study's sweeps, label and stored statistics are those of configs/mssp_herning_lubricant_both.yaml (runs listed in
configs/datasets/herning_lubricant.yaml). Two schemes, each fold holding out one value and training on the rest:
  temperature  each temperature step (telem_temp_target: 30, 40, 45, ..., 100 C) in turn, across all runs; the
               lowest and highest steps are extrapolation
  load         each nominal clamp load (14, 60, 150 kg) in turn; load varies only between runs, so these are
               held-out runs (other day, other mounting)
Per fold, feature set (both, ae, ul), target (h_rel, ln h_rel; D320) and label budget (the config's fractions):
  - statistics standardised with the training sweeps' mean and SD (as D253);
  - ridge: alpha by cross-validation on the labelled training sweeps, 5 folds grouped by temperature step (as D59's
    folds grouped by hold; evaluate.ridge_grouped, seed 0), so near-identical sweeps are not on both sides;
  - LightGBM: library defaults, random_state 0 (as D325);
  - label subsets as evaluate.py (evaluate.label_subset, unstratified, seed 0).
Scores on the held-out sweeps as per_oil.py (all sweeps and per oil; MAE and mean error in h_rel units).
Writes results/holdout.csv (one row per fold, target, feature set, budget, probe, oil) and results/holdout_pooled.csv
(the same scores over the pooled predictions of all folds of a scheme, the usual summary of leave-one-group-out
cross-validation), and prints the pooled R² and the paired gaps both - AE, both - UL.
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from collect import OUT
from harness import evaluate, runs, windows
from harness.data import canonical
from harness.features import mssp_decimated, stored_features
from harness.labels import LABELS
from per_oil import scores

SEED = 0  # as the other probes of the study (D239)
SETS = {"both": ("AE", "UL"), "ae": ("AE",), "ul": ("UL",)}
TARGETS = ("h_rel", "log_h_rel")


def study_sweeps(cfg):
    """The study's labelled sweeps: run, capture, oil, temperature step, load, h_rel, and their stored statistics."""
    meta = canonical.load_metadata(cfg["data_root"], cfg["dataset"])
    caps = windows.select(meta, cfg["split"]["captures"])
    caps["h_rel"], _ = LABELS["herning_film"](caps)  # relative film thickness (D309); None for excluded sweeps (D312)
    caps = caps[caps.h_rel.notna()].reset_index(drop=True)
    sweeps = pd.DataFrame({
        "run_id": caps.run_id, "capture_id": caps.capture_id, "oil": caps.run_lubricant,
        "temperature": caps.telem_temp_target,  # the step's target, C
        "load": [json.loads(e)["test_parameters"]["expected_load_g"] / 1000 for e in caps.run_extras],  # kg, nominal
        "h_rel": caps.h_rel.astype(float)})
    w = cfg["windows"]
    X = stored_features.load(w["features_file"], sweeps.run_id, sweeps.capture_id,
                             mssp_decimated.settings(cfg["channels"], w["sample_rate_hz"]))[:, 0, :]
    return sweeps, X


def fit_predict(probe, Z_train, y_train, groups, Z_test):
    """Fit one probe on the labelled training sweeps and predict the held-out ones."""
    if probe == "ridge":
        model = evaluate.ridge_grouped(Z_train, y_train, groups, SEED, n_splits=5)
    else:
        model = LGBMRegressor(random_state=SEED, verbose=-1).fit(Z_train, y_train)
    return model.predict(Z_test)


def main():
    os.chdir(Path(__file__).resolve().parents[2])  # paths in the config are relative to the repository root
    cfg = runs.load_config("configs/mssp_herning_lubricant_both.yaml")
    sweeps, X = study_sweeps(cfg)
    sensor = np.array([n.split()[0] for n in mssp_decimated.names(cfg["channels"])])  # "AE" or "UL" per column
    fractions = cfg["evaluation"]["label_fractions"]
    print(f"{len(sweeps)} sweeps from {sweeps.run_id.nunique()} runs; oils {sorted(sweeps.oil.unique())}", flush=True)

    rows, pooled = [], {}  # pooled: (scheme, target, features, fraction, probe) -> held-out predictions in sweep order
    for scheme in ("temperature", "load"):
        for value in sorted(sweeps[scheme].unique()):
            test = (sweeps[scheme] == value).to_numpy()
            train = ~test
            mean, sd = X[train].mean(0), X[train].std(0)
            Z = (X - mean) / np.where(sd > 0, sd, 1.0)  # standardised with the training sweeps
            for target in TARGETS:
                y = np.log(sweeps.h_rel.to_numpy()) if target == "log_h_rel" else sweeps.h_rel.to_numpy()
                for fraction in fractions:
                    idx = evaluate.label_subset(y[train], fraction, SEED, stratify=False)  # as evaluate.py
                    groups = sweeps.temperature.to_numpy()[train][idx]
                    for v, chans in SETS.items():
                        cols = np.isin(sensor, chans)
                        Z_tr, Z_te = Z[train][idx][:, cols], Z[test][:, cols]
                        for probe in ("ridge", "lightgbm"):
                            pred = fit_predict(probe, Z_tr, y[train][idx], groups, Z_te)
                            key = (scheme, target, v, fraction, probe)
                            pooled.setdefault(key, np.full(len(sweeps), np.nan))[test] = pred
                            oil = sweeps.oil.to_numpy()[test]
                            for name, m in [("all", np.ones(test.sum(), bool))] + [(o, oil == o) for o in sorted(set(oil))]:
                                rows.append({"scheme": scheme, "held_out": value, "target": target, "features": v,
                                             "label_fraction": fraction, "probe": probe, "oil": name,
                                             **scores(y[test][m], pred[m], target == "log_h_rel")})
            print(f"done: {scheme} = {value}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "holdout.csv"), index=False)

    # pooled over the folds of a scheme: every sweep is held out exactly once
    prow = []
    for (scheme, target, v, fraction, probe), pred in pooled.items():
        y = np.log(sweeps.h_rel.to_numpy()) if target == "log_h_rel" else sweeps.h_rel.to_numpy()
        for name, m in [("all", np.ones(len(y), bool))] + [(o, (sweeps.oil == o).to_numpy()) for o in sorted(sweeps.oil.unique())]:
            prow.append({"scheme": scheme, "target": target, "features": v, "label_fraction": fraction, "probe": probe,
                         "oil": name, **scores(y[m], pred[m], target == "log_h_rel")})
    pooled_table = pd.DataFrame(prow)
    pooled_table.to_csv(os.path.join(OUT, "holdout_pooled.csv"), index=False)

    view = pooled_table[pooled_table.oil == "all"].pivot_table(
        index=["scheme", "target", "probe", "label_fraction"], columns="features", values="r2")
    view["both - ae"], view["both - ul"] = view.both - view.ae, view.both - view.ul
    with pd.option_context("display.width", 160, "display.precision", 3):
        print("pooled R² over the held-out folds")
        print(view.to_string())


if __name__ == "__main__":
    main()
