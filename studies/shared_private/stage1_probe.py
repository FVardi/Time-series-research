"""Stage 1 of the Herning check without SSL (D348), probe: ridge on h_rel from the stage 1 features, per sensor set,
band grid, window length and statistics, next to Paper 1's statistics of the same sweeps.

Usage (from the repository root, after stage1_features.py; seconds to minutes):
    uv run python studies/shared_private/stage1_probe.py

Probe: the harness ridge (evaluate.ridge: standardised, alpha by 5-fold CV over 1e-4..1e4, seed 0; D58/D59/D170) on
all training sweeps (100 % labels); ridge only (user, D348). Two targets, as Paper 1 (user, D350): h_rel (D309) and
ln(h_rel) (D320). Test R² and MAE on the target's own scale over all test sweeps and within each oil against the oil's
own mean (one fit, as Paper 1's per_oil.py, D320), and the MAE in h_rel units (log predictions exponentiated) so the
two targets compare on one scale.
Feature sets (D348): sensors AE / UL / both x grid octave / third x window 0.1 ... 5 ms, or all windows together x
statistics log power / log power + kurtosis (kurtosis only from 0.5 ms); always the mean and SD over windows.
Reference: Paper 1's 154 statistics of the same sweeps (stored, in shared_private_subset.npz), per sensor set.
Writes results/stage1_ridge.csv (one row per feature set and oil); prints R² tables.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

FEATURES = "data/derived/herning_lubricant/stage1_features.npz"  # stage1_features.py
SUBSET = "data/derived/herning_lubricant/shared_private_subset.npz"  # labels, split, oil, Paper 1 statistics
OUT = "studies/shared_private/results/stage1_ridge.csv"
SEED = 0  # probe seed, as the harness runs (D239)
SENSORS = {"AE": ["AE"], "UL": ["UL"], "both": ["AE", "UL"]}
TARGETS = ["h_rel", "log_h_rel"]  # Paper 1's two targets (D320, D350)


def feature_sets(desc):
    """{(sensors, grid, window, stats): column mask}; window 'all' = every window length together."""
    sets = {}
    for name, chs in SENSORS.items():
        for grid in ("octave", "third"):
            base = desc.sensor.isin(chs) & (desc.grid == grid)
            for window in [*sorted(desc.window_ms.unique()), "all"]:
                w = base if window == "all" else base & (desc.window_ms == window)
                sets[(name, grid, str(window), "power")] = (w & (desc.stat == "log_power")).to_numpy()
                if (w & (desc.stat == "kurtosis")).any():
                    sets[(name, grid, str(window), "power+kurtosis")] = w.to_numpy()
    return sets


def score(key, Z, h, split, oil, target):
    """Fit the ridge on the training sweeps for the target (h_rel h, or its log); one row per oil (and 'all') with test
    R² and MAE on the target's scale, MAE in h_rel units and the chosen alpha."""
    from harness import evaluate

    y = np.log(h) if target == "log_h_rel" else h
    tr, te = split == "train", split == "test"
    model = evaluate.ridge(Z[tr], y[tr], SEED)
    pred, y_te, oil_te = model.predict(Z[te]), y[te], oil[te]
    pred_h = np.exp(pred) if target == "log_h_rel" else pred  # prediction in h_rel units
    rows = []
    for o, m in [("all", np.ones(len(y_te), bool))] + [(o, oil_te == o) for o in np.unique(oil_te)]:
        rows.append(dict(target=target, **dict(zip(("sensors", "grid", "window_ms", "stats"), key)), oil=o,
                         n_features=Z.shape[1], n=int(m.sum()), r2=r2_score(y_te[m], pred[m]),
                         mae=mean_absolute_error(y_te[m], pred[m]),
                         mae_h_rel=mean_absolute_error(h[te][m], pred_h[m]), alpha=model[-1].alpha))
    return rows


def main():
    os.chdir(Path(__file__).resolve().parents[2])  # paths are relative to the repository root
    f, sub = np.load(FEATURES), np.load(SUBSET)
    assert (f["run_id"] == sub["run_id"]).all() and (f["capture_id"] == sub["capture_id"]).all()  # same sweeps, same order
    y, split, oil = sub["label"], sub["split"], sub["oil"]
    desc = pd.DataFrame({k: f[k] for k in ("sensor", "grid", "f_lo", "f_hi", "window_ms", "stat", "summary")})
    F = f["F"].astype(float)

    rows = []
    sensor_of = np.array([n.split()[0] for n in sub["mssp_names"]])  # 'AE ...' or 'UL ...'
    for target in TARGETS:
        for key, cols in feature_sets(desc).items():
            rows += score(key, F[:, cols], y, split, oil, target)
        for name, chs in SENSORS.items():  # reference: Paper 1's statistics
            rows += score((name, "paper1", "sweep", "154 statistics"),
                          sub["mssp"][:, np.isin(sensor_of, chs)].astype(float), y, split, oil, target)
    table = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    table.to_csv(OUT, index=False)

    # per target: R² over all test sweeps, and the mean of the three within-oil R²
    table["within"] = table.oil != "all"
    keys = ["grid", "window_ms", "stats", "sensors"]
    for target in TARGETS:
        t = table[table.target == target]
        overall = t[~t.within].pivot_table(index=keys[:3], columns="sensors", values="r2")
        within = t[t.within].groupby(keys).r2.mean().unstack("sensors")
        with pd.option_context("display.width", 160, "display.precision", 3, "display.max_rows", 200):
            print(f"Test R² of {target}, all test sweeps:\n", overall[["AE", "UL", "both"]], "\n")
            print(f"Test R² of {target} within each oil, mean over the three oils:\n", within[["AE", "UL", "both"]], "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
