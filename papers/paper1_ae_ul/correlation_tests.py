"""Significance and intervals of the conditional correlations (D357-D360; Paper 1, D356).

Usage (from the repository root, after export_sweeps.py):
    uv run python papers/paper1_ae_ul/correlation_tests.py

Speed and temperature: a stratified permutation test of the weighted mean Spearman rho, two-sided.
  strata      as correlations.ipynb (D323, D360): for speed, the sweeps of one temperature bin in one run; for
              temperature, the sweeps of one speed bin in one run; bins = the setpoint nearest to the measured value
              (common.load_sweeps); at least MIN_SWEEPS sweeps; the bins are the "setpoints" below
  statistic   T = mean over strata of rho(statistic, measured condition), weighted by the stratum's sweeps (a
              statistic constant within a stratum leaves it out): the notebook's conditional rho (D359, user: the
              measured operating point is closer to the real conditions)
  null        within each stratum the setpoints' mean measured values are shuffled among the setpoints; each sweep
              keeps its statistics and its deviation from its setpoint's mean (the housing temperature drifts within
              a setpoint), so whole setpoints are the exchangeable units (the ~10 sweeps of one setpoint are not
              independent); N_PERM permutations, the same for all 154 statistics
  p           (1 + b) / (1 + N_PERM), b = permutations with |T| >= the observed |T| (Phipson & Smyth 2010)
  q           Benjamini-Hochberg over the 154 statistics, per condition (scipy.stats.false_discovery_control)
  interval    percentile bootstrap of T: N_BOOT resamples of the strata with replacement, 2.5 and 97.5 %. Strata of
              one run share its mounting, so the interval covers variation over operating points within these runs,
              not over new mountings
Load (one run per load within a stratum, 3 values): no test (D324, D357). Its rho per stratum of one speed setpoint,
temperature step and oil, weighted mean, and the share of strata whose rho has the sign of that mean.
Writes results/correlation_tests.csv: one row per statistic and condition.
"""

import os

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, rankdata

from common import RESULTS, SEED, feature_names, load_sweeps

N_PERM = 9999  # permutations (D357)
N_BOOT = 9999  # bootstrap resamples (D357)
MIN_SWEEPS = 10  # a stratum needs at least this many sweeps (as correlations.ipynb)
Q = 0.05  # false discovery rate
TESTED = {  # condition -> (setpoint column, measured column, columns held constant)
    "speed": ("speed_bin", "rpm_measured", ["temperature_bin", "load_kg", "oil"]),
    "temperature": ("temperature_bin", "temperature_c", ["speed_bin", "load_kg", "oil"]),
}
LOAD_HELD = ["speed_bin", "temperature_bin", "oil"]


def standard_ranks(a):
    """Ranks of each column of a (ties: mean rank), standardised; NaN for a constant column."""
    r = rankdata(a, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (r - r.mean(0)) / r.std(0)


def strata(sweeps, column, held):
    """Row indices of each stratum: one value of each held column, at least MIN_SWEEPS sweeps and two values of
    the condition's column."""
    out = []
    for _, rows in sweeps.groupby(held).indices.items():
        if len(rows) >= MIN_SWEEPS and sweeps[column].iloc[rows].nunique() >= 2:
            out.append(rows)
    return out


def stratum_rhos(Zx, codes, means, deviation, perms):
    """Spearman rho of every statistic with the measured condition, for each permutation of the setpoints.
    Zx: standard ranks of the stratum's statistics (n, 154); codes: setpoint of each sweep (0..k-1); means: the
    k setpoints' mean measured values; deviation: each sweep's measured value minus its setpoint's mean;
    perms: (m, k) permutations (the identity gives the measured values). Returns (m, 154)."""
    V = means[perms][:, codes] + deviation  # (m, n): each sweep's condition under each permutation
    R = rankdata(V, axis=1)
    R = (R - R.mean(1, keepdims=True)) / R.std(1, keepdims=True)
    return R @ np.nan_to_num(Zx) / len(codes)


def test_condition(sweeps, X, setpoint, measured, held, rng):
    """T, p, bootstrap interval and number of strata for one condition (arrays over statistics)."""
    num_perm = den_perm = 0.0
    rho_obs, sizes = [], []
    for rows in strata(sweeps, setpoint, held):
        Zx = standard_ranks(X[rows])
        codes, _ = pd.factorize(sweeps[setpoint].iloc[rows])
        c = sweeps[measured].to_numpy(dtype=float)[rows]
        k = codes.max() + 1
        means = np.bincount(codes, weights=c, minlength=k) / np.bincount(codes, minlength=k)
        perms = np.vstack([np.arange(k), np.argsort(rng.random((N_PERM, k)), axis=1)])  # row 0: as observed
        rho = stratum_rhos(Zx, codes, means, c - means[codes], perms)
        finite = np.isfinite(Zx).all(0)  # statistics not constant in this stratum
        w = len(rows) * finite
        num_perm = num_perm + rho * w
        den_perm = den_perm + w
        rho_obs.append(np.where(finite, rho[0], np.nan))
        sizes.append(len(rows))
    T_all = num_perm / den_perm  # (1 + N_PERM, 154)
    T, T_null = T_all[0], T_all[1:]
    p = (1 + (np.abs(T_null) >= np.abs(T) - 1e-12).sum(0)) / (1 + N_PERM)
    rho_obs, sizes = np.array(rho_obs), np.array(sizes)
    lo, hi = bootstrap(rho_obs, sizes, rng)
    return {"rho": T, "ci_low": lo, "ci_high": hi, "p": p, "n_strata": np.isfinite(rho_obs).sum(0)}


def weighted_mean(rhos, sizes):
    """Mean over strata weighted by their sweeps; NaN strata (constant statistic) left out."""
    w = np.isfinite(rhos) * sizes[:, None]
    return np.nansum(rhos * w, axis=0) / w.sum(0)


def bootstrap(rhos, sizes, rng):
    """2.5 and 97.5 % points of the weighted mean over N_BOOT resamples of the strata (with replacement)."""
    S = len(sizes)
    counts = np.stack([np.bincount(rng.integers(S, size=S), minlength=S) for _ in range(N_BOOT)])  # (B, S)
    w = np.isfinite(rhos) * sizes[:, None]  # (S, 154)
    T = (counts @ (np.nan_to_num(rhos) * w)) / (counts @ w)
    return np.percentile(T, 2.5, axis=0), np.percentile(T, 97.5, axis=0)


def load_signs(sweeps, X):
    """Load: weighted mean rho over strata and the share of strata with the mean's sign."""
    rhos, sizes = [], []
    load = sweeps.load_kg.to_numpy()
    for rows in strata(sweeps, "load_kg", LOAD_HELD):
        Zx = standard_ranks(X[rows])
        zc = standard_ranks(load[rows, None])
        rhos.append(np.where(np.isfinite(Zx).all(0), (np.nan_to_num(Zx) * zc).mean(0), np.nan))
        sizes.append(len(rows))
    rhos, sizes = np.array(rhos), np.array(sizes)
    mean = weighted_mean(rhos, sizes)
    same = (np.sign(rhos) == np.sign(mean)) & np.isfinite(rhos)
    return {"rho": mean, "share_same_sign": same.sum(0) / np.isfinite(rhos).sum(0),
            "n_strata": np.isfinite(rhos).sum(0)}


def main():
    sweeps, X = load_sweeps()
    names = feature_names(sweeps)
    print(f"{len(sweeps)} sweeps from {sweeps.run_id.nunique()} runs", flush=True)
    rng = np.random.default_rng(SEED)
    parts = []
    for condition, (setpoint, measured, held) in TESTED.items():
        res = test_condition(sweeps, X, setpoint, measured, held, rng)
        res["q"] = false_discovery_control(res["p"], method="bh")
        res["significant"] = res["q"] < Q
        parts.append(pd.DataFrame(res, index=names).assign(condition=condition))
        print(f"done: {condition}", flush=True)
    parts.append(pd.DataFrame(load_signs(sweeps, X), index=names).assign(condition="load"))
    table = pd.concat(parts).rename_axis("name").reset_index()
    table.insert(1, "sensor", table.name.str.split().str[0])
    table.insert(2, "band", [n.rsplit(" ", 1)[0].split(" ", 1)[1] for n in table.name])
    table.insert(3, "statistic", table.name.str.rsplit(" ", n=1).str[1])
    os.makedirs(RESULTS, exist_ok=True)
    table.to_csv(os.path.join(RESULTS, "correlation_tests.csv"), index=False)
    tested = table[table.condition.isin(list(TESTED))]
    with pd.option_context("display.width", 160, "display.precision", 3):
        print(tested.groupby(["condition", "sensor"]).agg(
            significant=("significant", "sum"), median_abs_rho=("rho", lambda x: x.abs().median()),
            max_abs_rho=("rho", lambda x: x.abs().max())).to_string())
        print(table[table.condition == "load"].groupby("sensor").share_same_sign.describe().to_string())


if __name__ == "__main__":
    main()
