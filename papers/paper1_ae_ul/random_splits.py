"""Ridge and LightGBM on random 80/20 splits of the sweeps (D317, D320, D325; Paper 1, D356).

Usage (from the repository root, after export_sweeps.py):
    uv run python papers/paper1_ae_ul/random_splits.py

Per split seed (0-4), target (h_rel, ln h_rel), feature set (both, AE, UL), label budget (1, 10, 100 %) and probe:
  split   round(0.2 n) sweeps to test, drawn with numpy's default_rng(split seed).permutation (as the harness, D169)
  budget  that fraction of the training sweeps, scikit-learn's train_test_split with random_state 0, unstratified
          (as the harness's evaluate.label_subset, D170)
  inputs  the statistics standardised with the mean and SD of the split's training sweeps (as the harness, D253)
  ridge   standardised again on the budget's sweeps (scikit-learn pipeline), ridge regression, alpha over 1e-4..1e4 by 5-fold
          cross-validation, folds shuffled with seed 0, scored with R² (as the harness's evaluate.ridge, D58)
  lightgbm  LGBMRegressor with library defaults and random_state 0 (D325)
Scores on the test sweeps, all and per oil: R² and MAE on the target's scale, MAE and mean error in h_rel units
(the log target's predictions exponentiated). This reproduces the study's numbers (studies/sensor_complementarity:
summary.csv, per_oil.csv, lightgbm.csv) when run on its 8 runs with the D309 label and the command speed, before
D360 (checked 2026-12-09).
Writes results/random_splits.csv (one row per seed, target, set, budget, probe, oil) and
results/random_splits_summary.csv (mean and SD over the seeds; paired gaps both - AE and both - UL).
"""

import os

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import LABEL_FRACTIONS, RESULTS, SEED, SETS, SPLIT_SEEDS, TARGETS, TEST_FRACTION, load_sweeps, target

PROBES = ("ridge", "lightgbm")


def random_test(n, seed):
    """Boolean test mask: round(TEST_FRACTION * n) sweeps drawn at random with the seed."""
    test = np.zeros(n, dtype=bool)
    test[np.random.default_rng(seed).permutation(n)[: int(round(TEST_FRACTION * n))]] = True
    return test


def label_subset(n, fraction):
    """Indices of the labelled training sweeps for a budget (sorted), as the harness's evaluate.label_subset."""
    idx = np.arange(n)
    if fraction >= 1.0:
        return idx
    subset, _ = train_test_split(idx, train_size=fraction, random_state=SEED)
    return np.sort(subset)


def fit_predict(probe, Z_train, y_train, Z_test):
    """Fit one probe on standardised statistics and predict the test sweeps."""
    if probe == "ridge":
        pipe = make_pipeline(StandardScaler(), Ridge())
        grid = {"ridge__alpha": [10.0**k for k in range(-4, 5)]}
        cv = KFold(5, shuffle=True, random_state=SEED)
        model = GridSearchCV(pipe, grid, cv=cv).fit(Z_train, y_train).best_estimator_
    else:
        model = LGBMRegressor(random_state=SEED, verbose=-1).fit(Z_train, y_train)
    return model.predict(Z_test)


def scores(y, pred, log):
    """R² and MAE on the target's scale; MAE and mean error (prediction - truth) in h_rel units."""
    h, h_pred = (np.exp(y), np.exp(pred)) if log else (y, pred)
    return {"n": len(y), "r2": r2_score(y, pred) if len(y) > 1 else np.nan, "mae": mean_absolute_error(y, pred),
            "mae_h_rel": mean_absolute_error(h, h_pred), "bias_h_rel": float(np.mean(h_pred - h))}


def by_oil(oil):
    """('all', mask) and one (oil, mask) per oil."""
    return [("all", np.ones(len(oil), bool))] + [(o, oil == o) for o in sorted(set(oil))]


def run(sweeps, X, probes=PROBES, split_seeds=SPLIT_SEEDS):
    """All scores as a table (one row per split seed, target, set, budget, probe, oil)."""
    sensor = np.array([c.split()[0] for c in sweeps.columns if c.startswith(("AE ", "UL "))])
    oil = sweeps.oil.to_numpy()
    rows = []
    for s in split_seeds:
        test = random_test(len(sweeps), s)
        # statistics standardised with the training sweeps' mean and SD (as the harness, D253): ridge does not depend
        # on it, but LightGBM's binning does (zero is binned separately), so this keeps the study's numbers
        mean, sd = X[~test].mean(0), X[~test].std(0)
        Z = (X - mean) / np.where(sd > 0, sd, 1.0)
        for t in TARGETS:
            y = target(sweeps, t)
            for fraction in LABEL_FRACTIONS:
                idx = label_subset((~test).sum(), fraction)
                for v, chans in SETS.items():
                    cols = np.isin(sensor, chans)
                    Z_train, y_train = Z[~test][idx][:, cols], y[~test][idx]
                    for probe in probes:
                        pred = fit_predict(probe, Z_train, y_train, Z[test][:, cols])
                        for name, m in by_oil(oil[test]):
                            rows.append({"split_seed": s, "target": t, "features": v, "label_fraction": fraction,
                                         "probe": probe, "oil": name,
                                         **scores(y[test][m], pred[m], t == "log_h_rel")})
        print(f"done: split seed {s}", flush=True)
    return pd.DataFrame(rows)


def summarise(table):
    """Mean and SD over the split seeds, and the paired gaps both - AE and both - UL (all sweeps)."""
    keys = ["probe", "target", "features", "label_fraction", "oil"]
    summary = table.groupby(keys).agg(n=("n", "mean"), r2_mean=("r2", "mean"), r2_sd=("r2", "std"),
                                      mae_h_rel_mean=("mae_h_rel", "mean"), bias_h_rel_mean=("bias_h_rel", "mean"),
                                      n_splits=("r2", "size")).reset_index()
    wide = table[table.oil == "all"].pivot_table(index=["probe", "target", "split_seed", "label_fraction"],
                                                 columns="features", values="r2").reset_index()
    gaps = []
    for single in ("ae", "ul"):
        g = (wide.both - wide[single]).groupby([wide.probe, wide.target, wide.label_fraction])
        g = g.agg(["mean", "std", lambda x: int((x > 0).sum())]).reset_index()
        g.columns = ["probe", "target", "label_fraction", "gap_mean", "gap_sd", "n_positive"]
        gaps.append(g.assign(features=f"both - {single}", oil="all"))
    return pd.concat([summary] + gaps, ignore_index=True).sort_values(keys)


def main():
    sweeps, X = load_sweeps()
    print(f"{len(sweeps)} sweeps from {sweeps.run_id.nunique()} runs", flush=True)
    table = run(sweeps, X)
    os.makedirs(RESULTS, exist_ok=True)
    table.to_csv(os.path.join(RESULTS, "random_splits.csv"), index=False)
    summary = summarise(table)
    summary.to_csv(os.path.join(RESULTS, "random_splits_summary.csv"), index=False)
    view = summary[(summary.oil == "all") & (summary.label_fraction == 1.0)]
    with pd.option_context("display.width", 160, "display.precision", 3):
        print(view[["probe", "target", "features", "r2_mean", "r2_sd", "gap_mean", "n_positive"]].to_string(index=False))


if __name__ == "__main__":
    main()
