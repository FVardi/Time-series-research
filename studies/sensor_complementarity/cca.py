"""Canonical correlation analysis between the AE and UL statistics of the sensor-complementarity study (D319).

Question: how many independent directions do AE and UL share, how strongly, and do the shared directions follow the
relative film thickness or the operating conditions (speed, temperature, load)?

Usage (after run_splits.ps1, from the repository root):
    uv run python studies/sensor_complementarity/cca.py

For each split seed 0-4, on the same random 80/20 split of sweeps as the probes (read from that split's run of
mssp_herning_lubricant_both, windows.csv):
1. standardise each statistic with the training sweeps' mean and SD (as the probes, D253);
2. per sensor, PCA on the training sweeps, keeping the components that explain 99 % of the variance (as SVCCA,
   Raghu et al. 2017: drops near-collinear directions before CCA; the 14 statistics per band are strongly
   correlated);
3. CCA between the two sets of PCA scores on the training sweeps (whitening, then SVD of the cross-covariance: the
   standard closed-form solution);
4. on the test sweeps: the correlation of each canonical pair (out-of-sample canonical correlation; the training
   value is optimistic), and the Pearson r of the pair's AE and UL variates with speed, temperature, load and the
   relative film thickness;
5. structure coefficients (D329): on the training sweeps, the correlation of every standardised statistic of a sensor
   with that sensor's canonical variate, which shows what a pair is made of (the usual reading of a CCA; the weights
   themselves are unstable when the statistics are collinear, as here).
A pair's sign is arbitrary. (Own convention, D329) in split 0 each pair is turned so that its largest AE structure
coefficient (in absolute value) is positive; in splits 1-4 so that its structure coefficients point the same way as
split 0's pair with the same number (positive inner product, AE and UL together). Turning a pair flips both variates;
its canonical correlation is unchanged.

Writes results/cca_pairs.csv (one row per split seed, canonical pair and sensor side) and results/cca_structure.csv
(one row per split seed, pair and statistic: its structure coefficient).
Notes: load varies only between runs (three values), so its r compares runs (see README).
"""

import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

KEEP = 0.99  # share of each sensor's training variance kept by PCA (SVCCA's value)
SPLITS = range(5)
RESULTS = os.path.join(os.path.dirname(__file__), "results")


def pca_basis(Z, keep=KEEP):
    """Principal axes of the centred training rows Z that together explain `keep` of the variance: (features, k)."""
    _, s, vt = np.linalg.svd(Z, full_matrices=False)
    share = np.cumsum(s**2) / np.sum(s**2)
    k = int(np.searchsorted(share, keep) + 1)  # smallest k with share >= keep
    return vt[:k].T


def cca(A, B):
    """CCA of two centred score matrices whose columns are uncorrelated (PCA scores).

    Returns weights wa (columns of A -> canonical variates), wb, and the training canonical correlations, largest
    first. Scaling uncorrelated columns to unit variance whitens them; the SVD of the whitened cross-covariance then
    gives the canonical directions (singular vectors) and correlations (singular values)."""
    sa, sb = A.std(0, ddof=1), B.std(0, ddof=1)
    cross = (A / sa).T @ (B / sb) / (len(A) - 1)
    u, rho, vt = np.linalg.svd(cross, full_matrices=False)
    return u / sa[:, None], vt.T / sb[:, None], rho


def structure(Z, V):
    """Structure coefficients: correlation of each column of Z (standardised statistics) with each column of V
    (canonical variates), over the same rows; (statistics, pairs). A constant statistic gets 0."""
    Zs = (Z - Z.mean(0)) / np.where(Z.std(0) > 0, Z.std(0), 1.0)
    Vs = (V - V.mean(0)) / V.std(0)
    return Zs.T @ Vs / len(Z)


def corr(x, y):
    """Pearson's r of two vectors."""
    return float(np.corrcoef(x, y)[0, 1])


def latest_run(name):
    """Newest finished run folder named <date_time>_<name> (one with summary.csv), as collect.py."""
    folders = sorted(f for f in glob.glob(os.path.join("runs", f"*_{name}")) if os.path.exists(os.path.join(f, "summary.csv")))
    return folders[-1] if folders else None


def conditions(cfg):
    """Speed, temperature and load of every sweep of the study's runs, as correlations.ipynb (D317)."""
    from harness import windows
    from harness.data import canonical
    from harness.labels import HERNING

    meta = canonical.load_metadata(cfg["data_root"], cfg["dataset"])
    caps = windows.select(meta, cfg["split"]["captures"])
    return pd.DataFrame({
        "run_id": caps.run_id,
        "capture_id": caps.capture_id,
        "speed": caps.telem_vfd_cmd_hz * HERNING["rpm_per_cmd_hz"],  # rpm, as the label (D55)
        "temperature": caps.telem_omron_pv_c,  # C, housing
        "load": [json.loads(e)["test_parameters"]["expected_load_g"] / 1000 for e in caps.run_extras],  # kg, nominal
    })


def main():
    from harness import runs
    from harness.features import mssp_decimated, stored_features

    root = Path(__file__).resolve().parents[2]  # the repository root
    os.chdir(root)  # config, data and run paths are relative to it
    cfg = runs.load_config("configs/mssp_herning_lubricant_both.yaml")
    w = cfg["windows"]
    stat_names = np.array(mssp_decimated.names(cfg["channels"]))  # e.g. "AE 62.5-125 kHz rms"
    sensor = np.array([n.split()[0] for n in stat_names])  # "AE" or "UL" per column
    ops = conditions(cfg)

    rows, structure_rows = [], []
    ref = None  # split 0's structure coefficients (AE stacked on UL), for the sign convention
    for s in SPLITS:
        name = "mssp_herning_lubricant_both" + (f"_split{s}" if s else "")
        folder = latest_run(name)
        if folder is None:
            print(f"missing: {name}")
            continue
        # the probes' sweeps and split; label = relative film thickness (D309)
        sweeps = pd.read_csv(os.path.join(folder, "windows.csv"))[["split", "run_id", "capture_id", "label"]]
        sweeps = sweeps.merge(ops, on=["run_id", "capture_id"], how="left", validate="one_to_one")
        X = stored_features.load(w["features_file"], sweeps.run_id, sweeps.capture_id,
                                 mssp_decimated.settings(cfg["channels"], w["sample_rate_hz"]))[:, 0, :]
        train, test = (sweeps.split == "train").to_numpy(), (sweeps.split == "test").to_numpy()

        # 1. standardise with the training sweeps (a constant statistic keeps SD 1)
        mean, sd = X[train].mean(0), X[train].std(0)
        Z = (X - mean) / np.where(sd > 0, sd, 1.0)

        # 2. PCA per sensor on the training sweeps
        P_ae, P_ul = pca_basis(Z[train][:, sensor == "AE"]), pca_basis(Z[train][:, sensor == "UL"])
        A, B = Z[:, sensor == "AE"] @ P_ae, Z[:, sensor == "UL"] @ P_ul

        # 3. CCA on the training sweeps
        wa, wb, rho_train = cca(A[train], B[train])

        # 5. structure coefficients on the training sweeps, and the sign convention (D329)
        S = np.vstack([structure(Z[train][:, sensor == "AE"], A[train] @ wa),
                       structure(Z[train][:, sensor == "UL"], B[train] @ wb)])  # (154, pairs): AE rows, then UL rows
        n_ae = int((sensor == "AE").sum())
        if ref is None:  # split 0: largest |AE coefficient| positive
            sign = np.sign(S[np.abs(S[:n_ae]).argmax(0), np.arange(S.shape[1])])
            ref = S * sign
        else:  # splits 1-4: the same direction as split 0's pair
            k = min(S.shape[1], ref.shape[1])
            sign = np.ones(S.shape[1])
            sign[:k] = np.sign(np.sum(S[:, :k] * ref[:, :k], axis=0))
        sign[sign == 0] = 1.0
        wa, wb, S = wa * sign, wb * sign, S * sign
        names = np.concatenate([stat_names[sensor == "AE"], stat_names[sensor == "UL"]])
        for k in range(S.shape[1]):
            structure_rows += [{"split_seed": s, "pair": k + 1, "side": n.split()[0], "statistic": n,
                                "coefficient": c} for n, c in zip(names, S[:, k])]

        # 4. canonical variates of the test sweeps: their correlation, and r with the conditions
        a, b = A[test] @ wa, B[test] @ wb
        cond = {"speed": sweeps.speed[test], "temperature": sweeps.temperature[test], "load": sweeps.load[test],
                "film": sweeps.label[test]}
        for k in range(len(rho_train)):
            pair = {"split_seed": s, "pair": k + 1, "n_pca_ae": P_ae.shape[1], "n_pca_ul": P_ul.shape[1],
                    "rho_train": rho_train[k], "rho_test": corr(a[:, k], b[:, k])}
            for side, v in (("AE", a[:, k]), ("UL", b[:, k])):
                rows.append({**pair, "side": side, **{f"r_{c}": corr(v, x) for c, x in cond.items()}})

    table = pd.DataFrame(rows)
    os.makedirs(RESULTS, exist_ok=True)
    table.to_csv(os.path.join(RESULTS, "cca_pairs.csv"), index=False)
    structure_table = pd.DataFrame(structure_rows)
    structure_table.to_csv(os.path.join(RESULTS, "cca_structure.csv"), index=False)

    # overview: the first pairs, mean over split seeds (AE side; the UL side is in the file)
    view = table[(table.side == "AE") & (table.pair <= 10)].groupby("pair")[
        ["rho_train", "rho_test", "r_film", "r_speed", "r_temperature", "r_load"]].mean()
    with pd.option_context("display.width", 160, "display.precision", 3):
        print(f"PCA components kept (AE, UL): {table.groupby('split_seed')[['n_pca_ae', 'n_pca_ul']].first().to_dict('list')}")
        print(view.to_string())
        # what the first six pairs are made of: per side, the five statistics with the largest mean |coefficient|
        mean = structure_table.groupby(["pair", "side", "statistic"]).coefficient.mean().reset_index()
        for k in range(1, 7):
            for side in ("AE", "UL"):
                top = mean[(mean.pair == k) & (mean.side == side)]
                top = top.loc[top.coefficient.abs().sort_values(ascending=False).index[:5]]
                print(f"pair {k} {side}: " + ", ".join(f"{n[3:]} {c:+.2f}" for n, c in zip(top.statistic, top.coefficient)))


if __name__ == "__main__":
    main()
