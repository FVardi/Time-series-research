"""The ridge probes of the sensor-complementarity study, scored per oil (D320).

Usage:
    uv run python studies/sensor_complementarity/per_oil.py

For each finished run that collect.py uses (both targets, split seeds 0-4, features both, ae, ul): the stored
representations of seed 0, the same label subset and ridge fit as scripts/evaluate.py (evaluate.label_subset,
unstratified; evaluate.ridge with seed 0), then the test sweeps scored per oil:
  mae, r2       on the run's own target scale (h_rel or ln h_rel); r2 within the oil, against its own mean
  mae_h_rel     MAE in h_rel units for both targets (the log target's predictions exponentiated), so the
                two targets can be compared on one scale
  bias_h_rel    mean of prediction - truth in h_rel units
Also an 'all' row per run (all test sweeps). Writes results/per_oil.csv (one row per run, fraction, oil) and
results/per_oil_summary.csv (mean and SD over the split seeds); prints the summary at 100 % labels.
"""

import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

from collect import OUT, SETS, SPLITS, TARGETS, config_name, latest_run
from harness import evaluate, runs
from harness.data import canonical

SEED = 0  # the runs' probe seed (D239)


def oil_of_rows(folder, part):
    """Oil of each row of Z_<part>, in row order, from the run's window table and the rig runs' lubricant."""
    cfg = runs.load_config(os.path.join(folder, "config.yaml"))
    lub = canonical.load_metadata(cfg["data_root"], cfg["dataset"])["runs"].set_index("run_id").lubricant
    table = pd.read_csv(os.path.join(folder, "windows.csv"))
    return table[table.split == part].sort_values("row").run_id.map(lub).to_numpy(), cfg["evaluation"]["label_fractions"]


def scores(y, pred, log):
    """MAE and R² on the target's scale, and MAE and bias in h_rel units."""
    h, h_pred = (np.exp(y), np.exp(pred)) if log else (y, pred)
    return {"n": len(y), "mae": mean_absolute_error(y, pred), "r2": r2_score(y, pred) if len(y) > 1 else np.nan,
            "mae_h_rel": mean_absolute_error(h, h_pred), "bias_h_rel": float(np.mean(h_pred - h))}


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
                    pred = evaluate.ridge(Z_train[idx], y_train[idx], SEED).predict(Z_test)
                    groups = [("all", np.ones(len(y_test), bool))] + [(o, oil == o) for o in sorted(set(oil))]
                    for name, m in groups:
                        rows.append({"target": target, "split_seed": s, "features": v, "label_fraction": fraction,
                                     "oil": name, **scores(y_test[m], pred[m], target == "log_h_rel")})
                print(f"done: {config_name(v, t, s)}", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(OUT, "per_oil.csv"), index=False)
    keys = ["target", "features", "label_fraction", "oil"]
    summary = table.groupby(keys).agg(n=("n", "mean"), r2_mean=("r2", "mean"), r2_sd=("r2", "std"),
                                      mae_h_rel_mean=("mae_h_rel", "mean"), mae_h_rel_sd=("mae_h_rel", "std"),
                                      bias_h_rel_mean=("bias_h_rel", "mean")).reset_index()
    summary.to_csv(os.path.join(OUT, "per_oil_summary.csv"), index=False)
    with pd.option_context("display.width", 160, "display.precision", 3):
        print(summary[summary.label_fraction == 1.0].to_string(index=False))


if __name__ == "__main__":
    main()
