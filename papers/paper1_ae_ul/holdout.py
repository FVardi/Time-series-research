"""Held-out operating conditions (D330; Paper 1, D356): ridge and LightGBM trained without one temperature step or
one load.

Usage (from the repository root, after export_sweeps.py):
    uv run python papers/paper1_ae_ul/holdout.py

Two schemes, each fold holding out one value and training on the rest:
  temperature  each temperature bin (the step nearest to the measured housing temperature, D360: 30, 40, 45, ...,
               100 C) in turn, across all runs; 30 and 100 C are extrapolation
  load         each nominal clamp load (14, 60, 150 kg) in turn; load varies only between runs, so these are
               held-out runs (other day, other mounting)
Per fold, target, feature set and label budget:
  - statistics standardised with the training sweeps' mean and SD (as D253);
  - ridge: alpha over 1e-6..1e8 by cross-validation on the labelled training sweeps, 5 folds grouped by temperature
    bin and shuffled with seed 0 (as the harness's evaluate.ridge_grouped), so near-identical sweeps are not on both
    sides;
  - LightGBM: library defaults, random_state 0 (D325);
  - label budgets as random_splits.py.
Scores as random_splits.py, all sweeps and per oil. Writes results/holdout.csv (one row per fold, target, set,
budget, probe, oil) and results/holdout_pooled.csv (the scores of the pooled predictions of all folds of a scheme,
the usual summary of leave-one-group-out cross-validation); prints the pooled R² and the gaps both - AE, both - UL.
Reproduced studies/sensor_complementarity/results/holdout*.csv on the study's 8 runs with the D309 label before D360
(command speed, temperature steps).
"""

import os

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import LABEL_FRACTIONS, RESULTS, SEED, SETS, TARGETS, feature_names, load_sweeps, target
from random_splits import by_oil, label_subset, scores

SCHEMES = {"temperature": "temperature_bin", "load": "load_kg"}  # scheme -> column whose values are held out (D360)


def fit_predict(probe, Z_train, y_train, groups, Z_test):
    """Fit one probe on the labelled training sweeps and predict the held-out ones."""
    if probe == "ridge":
        pipe = make_pipeline(StandardScaler(), Ridge())
        grid = {"ridge__alpha": [10.0**k for k in range(-6, 9)]}
        folds = list(GroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(Z_train, y_train, groups))
        model = GridSearchCV(pipe, grid, cv=folds).fit(Z_train, y_train).best_estimator_
    else:
        model = LGBMRegressor(random_state=SEED, verbose=-1).fit(Z_train, y_train)
    return model.predict(Z_test)


def run(sweeps, X, schemes=SCHEMES, fractions=LABEL_FRACTIONS, probes=("ridge", "lightgbm")):
    """Per-fold scores and the pooled held-out predictions {(scheme, target, set, budget, probe): predictions}."""
    sensor = np.array([c.split()[0] for c in feature_names(sweeps)])
    oil = sweeps.oil.to_numpy()
    rows, pooled = [], {}
    for scheme, column in schemes.items():
        for value in sorted(sweeps[column].unique()):
            test = (sweeps[column] == value).to_numpy()
            mean, sd = X[~test].mean(0), X[~test].std(0)
            Z = (X - mean) / np.where(sd > 0, sd, 1.0)
            for t in TARGETS:
                y = target(sweeps, t)
                for fraction in fractions:
                    idx = label_subset((~test).sum(), fraction)
                    groups = sweeps.temperature_bin.to_numpy()[~test][idx]
                    for v, chans in SETS.items():
                        cols = np.isin(sensor, chans)
                        for probe in probes:
                            pred = fit_predict(probe, Z[~test][idx][:, cols], y[~test][idx], groups, Z[test][:, cols])
                            pooled.setdefault((scheme, t, v, fraction, probe), np.full(len(sweeps), np.nan))[test] = pred
                            for name, m in by_oil(oil[test]):
                                rows.append({"scheme": scheme, "held_out": value, "target": t, "features": v,
                                             "label_fraction": fraction, "probe": probe, "oil": name,
                                             **scores(y[test][m], pred[m], t == "log_h_rel")})
            print(f"done: {scheme} = {value}", flush=True)
    return pd.DataFrame(rows), pooled


def pooled_scores(sweeps, pooled):
    """Scores of each scheme's pooled held-out predictions (every sweep held out exactly once)."""
    rows = []
    for (scheme, t, v, fraction, probe), pred in pooled.items():
        y = target(sweeps, t)
        for name, m in by_oil(sweeps.oil.to_numpy()):
            rows.append({"scheme": scheme, "target": t, "features": v, "label_fraction": fraction, "probe": probe,
                         "oil": name, **scores(y[m], pred[m], t == "log_h_rel")})
    return pd.DataFrame(rows)


def main():
    sweeps, X = load_sweeps()
    print(f"{len(sweeps)} sweeps from {sweeps.run_id.nunique()} runs", flush=True)
    table, pooled = run(sweeps, X)
    os.makedirs(RESULTS, exist_ok=True)
    table.to_csv(os.path.join(RESULTS, "holdout.csv"), index=False)
    pooled_table = pooled_scores(sweeps, pooled)
    pooled_table.to_csv(os.path.join(RESULTS, "holdout_pooled.csv"), index=False)
    view = pooled_table[pooled_table.oil == "all"].pivot_table(
        index=["scheme", "target", "probe", "label_fraction"], columns="features", values="r2")
    view["both - ae"], view["both - ul"] = view.both - view.ae, view.both - view.ul
    with pd.option_context("display.width", 160, "display.precision", 3):
        print("pooled R² over the held-out folds")
        print(view.to_string())


if __name__ == "__main__":
    main()
