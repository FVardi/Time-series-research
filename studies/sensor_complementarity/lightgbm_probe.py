"""LightGBM regression on the statistics of the sensor-complementarity study (D325), next to the ridge probe.

Usage:
    uv run python studies/sensor_complementarity/lightgbm_probe.py

For each finished run that collect.py uses (both targets, split seeds 0-4, features both, ae, ul): the stored
representations of seed 0 (the standardised statistics), the same label subsets as scripts/evaluate.py
(evaluate.label_subset, unstratified, seed 0), and LightGBM's LGBMRegressor with the library's default settings
(100 trees, 31 leaves, learning rate 0.1, at least 20 sweeps per leaf; random_state 0). Not a harness baseline
(D233); no tuning, as the ridge probe's settings are the harness's own.
The test sweeps are scored as in per_oil.py: all sweeps and per oil, R² on the target's scale, MAE and mean error in
h_rel units. Writes results/lightgbm.csv and results/lightgbm_summary.csv (mean and SD over the split seeds) and
prints LightGBM against the ridge probe (results/per_oil_summary.csv) for all test sweeps.
"""

import os

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from collect import OUT, SETS, SPLITS, TARGETS, config_name, latest_run
from harness import evaluate
from per_oil import SEED, oil_of_rows, scores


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
                Z_train, y_train = np.load(f"{d}/Z_train.npy"), np.load(f"{d}/y_train.npy")
                Z_test, y_test = np.load(f"{d}/Z_test.npy"), np.load(f"{d}/y_test.npy")
                for fraction in fractions:
                    idx = evaluate.label_subset(y_train, fraction, SEED, stratify=False)  # as evaluate.py (D170)
                    model = LGBMRegressor(random_state=SEED, verbose=-1)  # library defaults otherwise
                    pred = model.fit(Z_train[idx], y_train[idx]).predict(Z_test)
                    groups = [("all", np.ones(len(y_test), bool))] + [(o, oil == o) for o in sorted(set(oil))]
                    for name, m in groups:
                        rows.append({"target": target, "split_seed": s, "features": v, "label_fraction": fraction,
                                     "oil": name, **scores(y_test[m], pred[m], target == "log_h_rel")})
                print(f"done: {config_name(v, t, s)}", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(OUT, "lightgbm.csv"), index=False)
    keys = ["target", "features", "label_fraction", "oil"]
    summary = table.groupby(keys).agg(n=("n", "mean"), r2_mean=("r2", "mean"), r2_sd=("r2", "std"),
                                      mae_h_rel_mean=("mae_h_rel", "mean"), mae_h_rel_sd=("mae_h_rel", "std"),
                                      bias_h_rel_mean=("bias_h_rel", "mean")).reset_index()
    summary.to_csv(os.path.join(OUT, "lightgbm_summary.csv"), index=False)

    # LightGBM next to ridge, all test sweeps
    ridge = pd.read_csv(os.path.join(OUT, "per_oil_summary.csv"))
    both = summary.merge(ridge, on=keys, suffixes=("_lgbm", "_ridge"))
    both = both[both.oil == "all"][keys[:3] + ["r2_mean_lgbm", "r2_mean_ridge", "mae_h_rel_mean_lgbm", "mae_h_rel_mean_ridge"]]
    with pd.option_context("display.width", 160, "display.precision", 3):
        print(both.to_string(index=False))


if __name__ == "__main__":
    main()
