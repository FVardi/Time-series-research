"""Collect the runs of the sensor-complementarity study (D317, D318, D320) into one table.

Usage:
    uv run python studies/sensor_complementarity/collect.py

Reads results.csv of the latest finished run of each config: target h_rel or ln(h_rel) (D320), split seed 0
(mssp_herning_lubricant_<v>[_log]) and 1-4 (mssp_herning_lubricant_<v>[_log]_split<s>), features both, ae, ul.
Writes, into studies/sensor_complementarity/results/:
  splits.csv   one row per target, split seed, feature set, label fraction: ridge R² and MAE (on the target's scale)
  summary.csv  mean and SD over the split seeds per target, feature set and label fraction, and the paired gaps in R²
               both - AE and both - UL (mean, SD, how many splits have a positive gap)
"""

import glob
import os

import pandas as pd

TARGETS = {"h_rel": "", "log_h_rel": "_log"}  # target -> config name part (D320)
SETS = ("both", "ae", "ul")
SPLITS = range(5)
OUT = os.path.join(os.path.dirname(__file__), "results")


def config_name(v, t, s):
    """Config name of feature set v, target part t ('' or '_log') and split seed s."""
    return f"mssp_herning_lubricant_{v}{t}" + (f"_split{s}" if s else "")


def latest_run(name):
    """The newest finished run folder named <date_time>_<name> (one with summary.csv), or None."""
    folders = sorted(f for f in glob.glob(os.path.join("runs", f"*_{name}")) if os.path.exists(os.path.join(f, "summary.csv")))
    return folders[-1] if folders else None


def main():
    rows = []
    for target, t in TARGETS.items():
        for s in SPLITS:
            for v in SETS:
                folder = latest_run(config_name(v, t, s))
                if folder is None:
                    print(f"missing: {config_name(v, t, s)}")
                    continue
                n_runs = pd.read_csv(os.path.join(folder, "windows.csv")).run_id.nunique()  # rig runs the sweeps came from
                r = pd.read_csv(os.path.join(folder, "results.csv"))
                rows += [{"target": target, "split_seed": s, "features": v, "label_fraction": x.label_fraction,
                          "n_labels": x.n_labels, "n_runs": n_runs, "r2": x.r2, "mae": x.mae}
                         for x in r[r.probe == "ridge"].itertuples()]
    table = pd.DataFrame(rows)
    if table.n_runs.nunique() != 1:  # e.g. some configs not rerun after runs were added to the study (D318)
        raise ValueError(f"the runs use different rig runs: {table.groupby(['target', 'split_seed', 'features']).n_runs.first().to_dict()}")
    os.makedirs(OUT, exist_ok=True)
    table.to_csv(os.path.join(OUT, "splits.csv"), index=False)

    keys = ["target", "features", "label_fraction"]
    summary = table.groupby(keys).agg(r2_mean=("r2", "mean"), r2_sd=("r2", "std"), mae_mean=("mae", "mean"),
                                      mae_sd=("mae", "std"), n_splits=("r2", "size")).reset_index()
    # paired gaps in R²: both minus each single sensor, split by split
    wide = table.pivot_table(index=["target", "split_seed", "label_fraction"], columns="features", values="r2").reset_index()
    gaps = []
    for single in ("ae", "ul"):
        wide["gap"] = wide["both"] - wide[single]
        g = wide.groupby(["target", "label_fraction"]).gap.agg(["mean", "std", lambda x: int((x > 0).sum())]).reset_index()
        g.columns = ["target", "label_fraction", "gap_mean", "gap_sd", "n_positive"]
        g["features"] = f"both - {single}"
        gaps.append(g)
    summary = pd.concat([summary, pd.concat(gaps)], ignore_index=True).sort_values(["target", "features", "label_fraction"])
    summary.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    with pd.option_context("display.width", 160, "display.precision", 3):
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
