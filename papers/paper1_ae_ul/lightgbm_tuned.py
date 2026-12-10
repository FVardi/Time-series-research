"""LightGBM with tuned hyperparameters on the random splits (D363; Paper 1, D356): is the both-sensors gap robust to
tuning each feature set?

Usage (from the repository root, after export_sweeps.py):
    uv run python papers/paper1_ae_ul/lightgbm_tuned.py

Per split seed (0-4), target (h_rel, ln h_rel) and feature set (both, AE, UL), at 100 % labels only:
  split     as random_splits.py (same test sweeps; statistics standardised with the training sweeps)
  search    scikit-learn's RandomizedSearchCV over SPACE, N_CANDIDATES candidates drawn with random_state 0, scored with
            R² (scikit-learn's default for regressors, as the ridge probe), on the training sweeps only (nested: the
            test sweeps never influence the choice)
  folds     5 inner folds grouped by setpoint (run x speed bin x temperature bin; GroupKFold shuffled with seed 0): the
            ~10 sweeps of one setpoint are near-duplicates, so random folds would reward memorising them
  refit     the best candidate on all training sweeps, scored on the test sweeps as random_splits.py
Parameters searched: those LightGBM's "Parameters Tuning" guide names for accuracy and over-fitting (num_leaves,
min_data_in_leaf, learning_rate with num_iterations, feature_fraction, bagging_fraction, lambda_l2); the ranges are
own choices around the library defaults (D363).
Writes results/lightgbm_tuned.csv (one row per seed, target, set, oil; with the chosen parameters) and
results/lightgbm_tuned_summary.csv (mean and SD over the seeds; paired gaps both - AE, both - UL).
"""

import json
import os

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.stats import loguniform, randint, uniform
from sklearn.model_selection import GroupKFold, RandomizedSearchCV

from common import RESULTS, SEED, SETS, SPLIT_SEEDS, TARGETS, feature_names, load_sweeps, target
from random_splits import by_oil, random_test, scores

N_CANDIDATES = 20  # random-search candidates per search (own choice, D363; cost)
SPACE = {  # scikit-learn names of LightGBM's parameters; library default in brackets
    "num_leaves": randint(8, 129),  # [31]
    "min_child_samples": randint(5, 200),  # min_data_in_leaf [20]
    "learning_rate": loguniform(0.01, 0.3),  # [0.1]
    "n_estimators": randint(100, 501),  # num_iterations [100]
    "colsample_bytree": uniform(0.5, 0.5),  # feature_fraction, 0.5-1 [1]
    "subsample": uniform(0.5, 0.5),  # bagging_fraction, 0.5-1 [1]; used with subsample_freq = 1
    "reg_lambda": loguniform(1e-3, 10.0),  # lambda_l2 [0]
}


def search(Z_train, y_train, groups):
    """Random search with folds grouped by setpoint; returns the refitted best model and its parameters."""
    folds = list(GroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(Z_train, y_train, groups))
    model = LGBMRegressor(random_state=SEED, subsample_freq=1, verbose=-1)
    rs = RandomizedSearchCV(model, SPACE, n_iter=N_CANDIDATES, cv=folds, random_state=SEED, n_jobs=1, refit=True)
    rs.fit(Z_train, y_train)
    return rs.best_estimator_, rs.best_params_, rs.best_score_


def main():
    sweeps, X = load_sweeps()
    names = feature_names(sweeps)
    sensor = np.array([c.split()[0] for c in names])
    setpoint = (sweeps.run_id + "/" + sweeps.speed_bin.astype(str) + "/" + sweeps.temperature_bin.astype(str)).to_numpy()
    oil = sweeps.oil.to_numpy()
    print(f"{len(sweeps)} sweeps from {sweeps.run_id.nunique()} runs", flush=True)
    rows = []
    for s in SPLIT_SEEDS:
        test = random_test(len(sweeps), s)
        mean, sd = X[~test].mean(0), X[~test].std(0)
        Z = (X - mean) / np.where(sd > 0, sd, 1.0)  # as random_splits.py
        for t in TARGETS:
            y = target(sweeps, t)
            for v, chans in SETS.items():
                cols = np.isin(sensor, chans)
                model, params, cv_r2 = search(Z[~test][:, cols], y[~test], setpoint[~test])
                pred = model.predict(Z[test][:, cols])
                for name, m in by_oil(oil[test]):
                    rows.append({"split_seed": s, "target": t, "features": v, "oil": name, "cv_r2": cv_r2,
                                 "params": json.dumps({k: (round(float(p), 4) if isinstance(p, float) else int(p))
                                                       for k, p in params.items()}),
                                 **scores(y[test][m], pred[m], t == "log_h_rel")})
                print(f"done: seed {s}, {t}, {v}: test R² {rows[-len(by_oil(oil[test]))]['r2']:.3f}", flush=True)
    table = pd.DataFrame(rows)
    os.makedirs(RESULTS, exist_ok=True)
    table.to_csv(os.path.join(RESULTS, "lightgbm_tuned.csv"), index=False)
    keys = ["target", "features", "oil"]
    summary = table.groupby(keys).agg(r2_mean=("r2", "mean"), r2_sd=("r2", "std"),
                                      mae_h_rel_mean=("mae_h_rel", "mean"), n_splits=("r2", "size")).reset_index()
    wide = table[table.oil == "all"].pivot_table(index=["target", "split_seed"], columns="features", values="r2").reset_index()
    gaps = []
    for single in ("ae", "ul"):
        g = (wide.both - wide[single]).groupby(wide.target).agg(["mean", "std", lambda x: int((x > 0).sum())]).reset_index()
        g.columns = ["target", "gap_mean", "gap_sd", "n_positive"]
        gaps.append(g.assign(features=f"both - {single}", oil="all"))
    summary = pd.concat([summary] + gaps, ignore_index=True).sort_values(keys)
    summary.to_csv(os.path.join(RESULTS, "lightgbm_tuned_summary.csv"), index=False)
    with pd.option_context("display.width", 160, "display.precision", 3):
        print(summary[summary.oil == "all"][["target", "features", "r2_mean", "r2_sd", "gap_mean", "n_positive"]]
              .to_string(index=False))


if __name__ == "__main__":
    main()
