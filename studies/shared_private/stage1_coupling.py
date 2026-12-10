"""Stage 1 of the Herning check without SSL, coupling test part 1 (D349, D351): do AE and UL window energies co-vary
within a sweep, beyond what each sensor's own structure gives by chance?

Usage (from the repository root; needs shared_private_subset.npz from herning_features.py; seconds):
    uv run python studies/shared_private/stage1_coupling.py

Input (D351): per sweep and sensor the broadband log energy in 200 consecutive 0.5 ms windows (D337; Paper 1's
broadband signal: AE 31.25-500 kHz, UL 0-20 kHz), all 3,300 sweeps of the D335 subset (no probe, no split).
Per sweep (own choices, D351):
  r(tau)  Pearson correlation of e_AE(t) and e_UL(t + tau) over the overlapping windows, tau = -20..20 windows
          (+-10 ms); positive tau = UL after AE. Within one sweep, so the sweep's level drops out;
  null    r(0) after shifting e_UL circularly by s windows, every s with MIN_SHIFT <= s <= 200 - MIN_SHIFT (161
          shifts; keeps each sensor's own structure, breaks only the alignment; D349);
  p       (1 + number of null values >= r(0)) / (1 + number of shifts), one-sided (positive coupling expected).
Summary: share of sweeps with p < 0.05 (about 5 % expected without coupling) and median r(0) vs the median null value,
overall and per oil, load, speed quartile and temperature quartile; mean r(tau) over sweeps.
Writes results/stage1_coupling_sweeps.csv (one row per sweep) and results/stage1_coupling_lags.csv (mean and median
r(tau) over sweeps, and the mean null value).

Diagnostic of the side lobes in the mean r(tau) (D353): mean over sweeps, overall and per speed quartile, of the
cross curve r(tau) and of each sensor's own autocorrelation (correlation of e(t) and e(t + tau)), both for lags up to
+-40 windows (+-20 ms). Lobes at the same lags in every speed quartile point to a fixed-frequency source (e.g. mains);
lobes that move with speed to a mechanical one. Writes results/stage1_coupling_curves.csv and prints the lags of the
local maxima of each mean curve.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

SUBSET = "data/derived/herning_lubricant/shared_private_subset.npz"  # X: (sweeps, 200 windows, [AE, UL]) log energy
OUT = "studies/shared_private/results"
MAX_LAG = 20  # lags -20..20 windows = +-10 ms (D351)
MIN_SHIFT = 20  # smallest circular shift in the null, 10 ms (D351)
ALPHA = 0.05  # per-sweep test level (D351)
CURVE_LAG = 40  # lags of the diagnostic curves, +-20 ms (D353)


def pearson(a, b):
    """Row-wise Pearson correlation of a and b (sweeps, n)."""
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    return (a * b).sum(axis=1) / np.sqrt((a ** 2).sum(axis=1) * (b ** 2).sum(axis=1))


def lag_curve(ae, ul, max_lag=MAX_LAG):
    """r(tau) per sweep, tau = -max_lag..max_lag: correlation of ae[t] and ul[t + tau] on the overlap."""
    n = ae.shape[1]
    cols = []
    for tau in range(-max_lag, max_lag + 1):
        if tau >= 0:
            cols.append(pearson(ae[:, : n - tau], ul[:, tau:]))
        else:
            cols.append(pearson(ae[:, -tau:], ul[:, : n + tau]))
    return np.stack(cols, axis=1)


def peaks(curve, lags):
    """Lags (ms) of the local maxima of a mean curve, the ends excluded."""
    i = np.flatnonzero((curve[1:-1] > curve[:-2]) & (curve[1:-1] > curve[2:])) + 1
    return [float(lags[k]) for k in i]


def diagnostic_curves(ae, ul, groups):
    """Mean cross curve and mean autocorrelation of each sensor, per group (and 'all'), lags +-CURVE_LAG."""
    cross = lag_curve(ae, ul, CURVE_LAG)  # positive lag = UL after AE
    auto = {"auto_AE": lag_curve(ae, ae, CURVE_LAG), "auto_UL": lag_curve(ul, ul, CURVE_LAG)}  # symmetric in lag
    lags = np.arange(-CURVE_LAG, CURVE_LAG + 1) * 0.5  # ms
    rows = []
    for g in ["all", *sorted(set(groups), key=lambda x: x.left)]:
        m = np.ones(len(groups), bool) if g == "all" else (groups == g)
        for name, c in [("cross", cross), *auto.items()]:
            rows += [{"group": str(g), "curve": name, "lag_ms": l, "mean_r": v} for l, v in zip(lags, c[m].mean(axis=0))]
    return pd.DataFrame(rows)


def null_r0(ae, ul):
    """r(0) after circular shifts of ul by every s with MIN_SHIFT <= s <= n - MIN_SHIFT: (sweeps, shifts)."""
    n = ae.shape[1]
    return np.stack([pearson(ae, np.roll(ul, s, axis=1)) for s in range(MIN_SHIFT, n - MIN_SHIFT + 1)], axis=1)


def summary(table, by):
    """Share of sweeps with p < ALPHA and median real and null r(0), per group of 'by' (or overall)."""
    g = table.groupby(by, observed=True) if by else table.assign(all="all").groupby("all")
    return g.agg(n=("r0", "size"), share_p05=("p", lambda p: (p < ALPHA).mean()), median_r0=("r0", "median"),
                 median_null_r0=("null_median", "median"))


def main():
    os.chdir(Path(__file__).resolve().parents[2])  # paths are relative to the repository root
    sub = np.load(SUBSET)
    X = sub["X"].astype(float)
    assert [str(s).split()[0] for s in sub["names"]] == ["AE", "UL"]  # channel order of X (D337)
    ae, ul = X[:, :, 0], X[:, :, 1]

    curve = lag_curve(ae, ul)
    r0 = curve[:, MAX_LAG]
    null = null_r0(ae, ul)
    p = (1 + (null >= r0[:, None]).sum(axis=1)) / (1 + null.shape[1])

    table = pd.DataFrame({"run_id": sub["run_id"], "capture_id": sub["capture_id"], "oil": sub["oil"],
                          "load_kg": sub["load"], "speed_rpm": sub["speed"], "temperature_c": sub["temperature"],
                          "r0": r0, "p": p, "null_median": np.median(null, axis=1),
                          "peak_lag_windows": curve.argmax(axis=1) - MAX_LAG})
    table["speed_quartile"] = pd.qcut(table.speed_rpm, 4)  # speed and temperature binned in quartiles (D351)
    table["temperature_quartile"] = pd.qcut(table.temperature_c, 4)
    os.makedirs(OUT, exist_ok=True)
    table.to_csv(os.path.join(OUT, "stage1_coupling_sweeps.csv"), index=False)

    lags = pd.DataFrame({"lag_windows": np.arange(-MAX_LAG, MAX_LAG + 1),
                         "lag_ms": np.arange(-MAX_LAG, MAX_LAG + 1) * 0.5,
                         "mean_r": curve.mean(axis=0), "median_r": np.median(curve, axis=0)})
    lags["mean_null_r0"] = null.mean()
    lags.to_csv(os.path.join(OUT, "stage1_coupling_lags.csv"), index=False)

    with pd.option_context("display.width", 160, "display.precision", 3):
        print(f"{len(table)} sweeps, {null.shape[1]} circular shifts each; share with p < {ALPHA} "
              f"(about {ALPHA:.0%} expected without coupling)\n")
        for by in [None, "oil", "load_kg", "speed_quartile", "temperature_quartile"]:
            print(summary(table, by), "\n")
        print("mean r(tau) over sweeps (positive tau = UL after AE):")
        print(lags[lags.lag_windows.abs() <= 6].to_string(index=False))

    # side lobes (D353): where the mean curves peak, overall and per speed quartile
    curves = diagnostic_curves(ae, ul, table.speed_quartile.to_numpy())
    curves.to_csv(os.path.join(OUT, "stage1_coupling_curves.csv"), index=False)
    print("\nlags (ms) of local maxima of the mean curves; cross: positive = UL after AE; auto: lag >= 0 only")
    for (g, name), c in curves.groupby(["group", "curve"], sort=False):
        lags = c.lag_ms.to_numpy()
        found = [l for l in peaks(c.mean_r.to_numpy(), lags) if name == "cross" or l > 0]
        print(f"  {g:22s} {name:8s} {found}")
    print(f"\nwrote {OUT}/stage1_coupling_sweeps.csv, stage1_coupling_lags.csv, stage1_coupling_curves.csv")


if __name__ == "__main__":
    main()
