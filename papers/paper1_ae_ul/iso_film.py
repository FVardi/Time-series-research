"""Iso-film test (D357, D361, D362; Paper 1, D356): does a statistic change with speed at constant film?

Usage (from the repository root, after export_sweeps.py):
    uv run python papers/paper1_ae_ul/iso_film.py

Within one run (oil and load fixed), sweeps of nearly the same film thickness are grouped: bins of WIDTH in ln h_rel
(about +-5 % in h_rel). Inside a bin, speed and temperature only move together (faster and hotter at the same film), so
a statistic that follows the film alone does not change there. Per statistic, rho = the weighted mean over bins of
Spearman rho with the measured speed (with temperature it would be nearly the same: inside a bin speed and temperature
rise together, rho between them +0.97; speed only, D362).
Test, intervals and FDR as correlation_tests.py (D358, D359): strata = (run, film bin) with at least MIN_SWEEPS sweeps
and two speed bins; the shuffled units are the speed bins inside a film bin, their mean measured speeds shuffled,
each sweep keeping its deviation; 9,999 permutations, Benjamini-Hochberg over the 154 statistics, 95 % bootstrap
intervals over the strata.
Reference row 'ln h_rel': the label itself through the same computation. h_rel still varies a little inside a bin,
so a statistic that followed the film perfectly would get this rho, not 0 (about +0.06 at width 0.1).
Not tested here: the same comparison across runs (other oil or load at the same film), descriptive only (D357).
Writes results/iso_film.csv: one row per statistic and the reference.
"""

import os

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

import correlation_tests as ct
from common import RESULTS, SEED, feature_names, load_sweeps

WIDTH = 0.1  # bin width in ln h_rel (D361, user)
CONDITIONS = {"speed": ("speed_bin", "rpm_measured")}  # condition -> (unit column, measured column)


def main():
    sweeps, X = load_sweeps()
    sweeps["film_bin"] = np.floor(np.log(sweeps.h_rel) / WIDTH).astype(int)  # bins of WIDTH in ln h_rel
    names = feature_names(sweeps)
    print(f"{len(sweeps)} sweeps from {sweeps.run_id.nunique()} runs", flush=True)
    held = ["run_id", "film_bin"]
    rng = np.random.default_rng(SEED)
    parts = []
    for condition, (unit, measured) in CONDITIONS.items():
        res = ct.test_condition(sweeps, X, unit, measured, held, rng)
        res["q"] = false_discovery_control(res["p"], method="bh")
        res["significant"] = res["q"] < ct.Q
        ref = ct.test_condition(sweeps, np.log(sweeps.h_rel.to_numpy())[:, None], unit, measured, held, rng)
        parts.append(pd.DataFrame(res, index=names).assign(condition=condition))
        parts.append(pd.DataFrame(ref, index=["ln h_rel"]).assign(condition=condition))
        print(f"done: {condition} ({int(res['n_strata'].max())} film bins)", flush=True)
    table = pd.concat(parts).rename_axis("name").reset_index()
    table.insert(1, "sensor", [n.split()[0] if n != "ln h_rel" else "label" for n in table.name])
    table.insert(2, "band", [n.rsplit(" ", 1)[0].split(" ", 1)[1] if n != "ln h_rel" else "" for n in table.name])
    table.insert(3, "statistic", [n.rsplit(" ", 1)[1] if n != "ln h_rel" else "ln h_rel" for n in table.name])
    os.makedirs(RESULTS, exist_ok=True)
    table.to_csv(os.path.join(RESULTS, "iso_film.csv"), index=False)
    with pd.option_context("display.width", 160, "display.precision", 3):
        print(table[table.sensor == "label"][["condition", "rho", "ci_low", "ci_high"]].to_string(index=False))
        stats = table[table.sensor != "label"]
        print(stats.groupby(["condition", "sensor"]).agg(
            significant=("significant", "sum"), median_abs_rho=("rho", lambda x: x.abs().median()),
            max_abs_rho=("rho", lambda x: x.abs().max())).to_string())


if __name__ == "__main__":
    main()
