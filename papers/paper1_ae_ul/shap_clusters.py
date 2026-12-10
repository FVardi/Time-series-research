"""SHAP of the tuned LightGBM, summed per condition-profile cluster (D357, D364, D365; Paper 1, D356).

Usage (from the repository root, after lightgbm_tuned.py and correlations.ipynb):
    uv run python papers/paper1_ae_ul/shap_clusters.py

Per split seed, target and feature set (both sensors, AE only, UL only; D365): LightGBM with the parameters
lightgbm_tuned.py chose for that split, target and set (results/lightgbm_tuned.csv), refitted on the split's training
sweeps (standardised as random_splits.py);
SHAP values of the test sweeps from LightGBM's own TreeSHAP (predict with pred_contrib=True; Lundberg et al. 2020).
SHAP values add up to the prediction, so a group's contribution to one sweep is the sum of its members' values; its
importance is the mean absolute contribution over the test sweeps (in units of the target).
Groups:
  cluster          the condition-profile clusters of correlations.ipynb (D347; results/clusters.csv), the members in
                   the model, and their AE and UL members separately
  sensor           all AE statistics and all UL statistics in the model (in the combined model: the AE/UL share)
Writes results/shap_clusters.csv (one row per seed, target, feature set, group) and results/shap_clusters_summary.csv
(mean and SD over the split seeds), and results/shap_features.csv (mean |SHAP| per statistic, seed, target and set).
"""

import json
import os

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from common import RESULTS, SEED, SETS, SPLIT_SEEDS, TARGETS, feature_names, load_sweeps, target
from random_splits import random_test


def tuned_params():
    """{(split seed, target, feature set): parameters} from lightgbm_tuned.py."""
    path = os.path.join(RESULTS, "lightgbm_tuned.csv")
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found: run lightgbm_tuned.py first")
    t = pd.read_csv(path)
    t = t[t.oil == "all"]
    return {(r.split_seed, r.target, r.features): json.loads(r.params) for r in t.itertuples()}


def clusters(names):
    """Cluster of each statistic (correlations.ipynb), in the order of names."""
    path = os.path.join(RESULTS, "clusters.csv")
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found: run correlations.ipynb first")
    c = pd.read_csv(path, index_col=0).cluster
    return c.loc[names].to_numpy()


def group_importance(shap, members):
    """Mean over sweeps of |sum of the members' SHAP values|."""
    return float(np.abs(shap[:, members].sum(1)).mean())


def main():
    sweeps, X = load_sweeps()
    names = feature_names(sweeps)
    sensor = np.array([n.split()[0] for n in names])
    cluster = clusters(names)
    params = tuned_params()
    rows, per_feature = [], []
    for s in SPLIT_SEEDS:
        test = random_test(len(sweeps), s)
        mean, sd = X[~test].mean(0), X[~test].std(0)
        Z = (X - mean) / np.where(sd > 0, sd, 1.0)
        for t in TARGETS:
            y = target(sweeps, t)
            for v, chans in SETS.items():
                cols = np.isin(sensor, chans)  # the model's statistics
                model = LGBMRegressor(random_state=SEED, subsample_freq=1, verbose=-1, **params[(s, t, v)])
                model.fit(Z[~test][:, cols], y[~test])
                shap = model.predict(Z[test][:, cols], pred_contrib=True)[:, :-1]  # last column: the expected value
                sen_v, clu_v = sensor[cols], cluster[cols]
                groups = [("sensor", sen, sen_v == sen) for sen in chans]
                for k in sorted(set(cluster)):
                    groups.append((f"cluster {k}", "all", clu_v == k))
                    if len(chans) > 1:
                        groups += [(f"cluster {k}", sen, (clu_v == k) & (sen_v == sen)) for sen in chans]
                for group, sen, members in groups:
                    rows.append({"split_seed": s, "target": t, "features": v, "group": group, "sensor": sen,
                                 "n_statistics": int(members.sum()),
                                 "importance": group_importance(shap, members) if members.any() else 0.0})
                per_feature.append(pd.DataFrame({"name": np.array(names)[cols], "mean_abs_shap": np.abs(shap).mean(0),
                                                 "split_seed": s, "target": t, "features": v}))
        print(f"done: split seed {s}", flush=True)
    table = pd.DataFrame(rows)
    os.makedirs(RESULTS, exist_ok=True)
    table.to_csv(os.path.join(RESULTS, "shap_clusters.csv"), index=False)
    pd.concat(per_feature).to_csv(os.path.join(RESULTS, "shap_features.csv"), index=False)
    summary = table.groupby(["target", "features", "group", "sensor"]).agg(
        n_statistics=("n_statistics", "first"), importance_mean=("importance", "mean"),
        importance_sd=("importance", "std")).reset_index()
    summary.to_csv(os.path.join(RESULTS, "shap_clusters_summary.csv"), index=False)
    with pd.option_context("display.width", 160, "display.precision", 3):
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
