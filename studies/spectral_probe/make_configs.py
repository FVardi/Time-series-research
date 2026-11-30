"""Spectral-probe configs (D304) for the datasets without a hand-written one: one per dataset in
results/data_bands.csv that has at least one finished SSL run, listing the latest finished run of every
method (seed 0 stored and evaluated, as scripts/queue_subset.ps1 counts a run finished) and MiniRocket as
reference row. Run it again as more runs finish; it rewrites only the configs it made (first line below).

Usage (from the repo root):
    uv run --no-sync python studies/spectral_probe/make_configs.py
"""

import os
import re

import pandas as pd
import yaml

HERE = os.path.dirname(__file__)
MARK = "# Made by make_configs.py"  # first line of every config this script writes
HAND_WRITTEN = {"forda", "cwru", "hust", "paderborn", "xjtu_sy"}  # their own configs, with their study history
LEFT_OUT = {
    "speech_commands_v2": "windows of 16,000 samples x about 85,000 training clips: about 11 GB as float64 before any probe",
    "tfc_ecg": "dropped from the benchmark (D298)",
    "ucr_electricdevices": "some series have no power in a band, so their relative energy is log 0 (D305)",
}
NOT_PROBED = {"fft", "envelope", "catch22", "raw"}  # baselines: the FFT reference is computed by the probe itself
# D246, written as in the hand-made configs: YAML reads 1e-06 (no decimal point) as text, 1.0e-6 as a number
ALPHAS = "[1.0e-6, 1.0e-5, 0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 1.0e+5, 1.0e+6, 1.0e+7, 1.0e+8]"


def finished_runs(dataset):
    """Latest finished run per method of the dataset: {method: 'runs/<folder>'}."""
    found = {}
    for r in sorted(os.listdir("runs")):  # folder names start with the date, so later runs overwrite earlier ones
        m = re.match(r"^\d{8}_\d{6}_([a-z0-9]+)_(.+)$", r)
        if (m and m.group(2) == dataset and m.group(1) not in NOT_PROBED
                and os.path.exists(f"runs/{r}/seed_0/Z_test.npy") and os.path.exists(f"runs/{r}/results.csv")):
            found[m.group(1)] = f"runs/{r}"
    return found


def main():
    datasets = sorted(pd.read_csv(os.path.join(HERE, "results", "data_bands.csv")).dataset.unique())
    for d in datasets:
        if d in HAND_WRITTEN or d in LEFT_OUT:
            continue
        runs = finished_runs(d)
        ssl = sorted(m for m in runs if m != "minirocket")
        if not ssl:
            continue  # no SSL run finished yet
        # cross-validation as the dataset's benchmark probe (the runs' own evaluation settings agree)
        evals = [yaml.safe_load(open(f"{r}/config.yaml")).get("evaluation", {}) for r in runs.values()]
        groups = {e.get("cv_groups", False) for e in evals}
        if len(groups) != 1:
            raise ValueError(f"{d}: the runs disagree on cv_groups")
        # label budgets as the dataset's benchmark probe (D307; e.g. no 1 % where it leaves too few labels, D275)
        fractions = {tuple(e.get("label_fractions", [1.0])) for e in evals}
        if len(fractions) != 1:
            raise ValueError(f"{d}: the runs disagree on label_fractions")
        path = os.path.join(HERE, "configs", f"{d}.yaml")
        if os.path.exists(path) and not open(path).readline().startswith(MARK):
            raise ValueError(f"{path} was not made by this script; not overwritten")
        lines = [
            f"{MARK}: spectral probe (D304) on {d}, the latest finished run of each method (seed 0) and MiniRocket",
            "# as reference row (D268). Regenerate as more runs finish.",
            f"name: {d}",
            "targets: [relative]  # D304: relative band energy only",
            "bands: data_driven  # D302/D303: from the pooled spectrum of each run's training windows",
            f"label_fractions: {list(fractions.pop())}  # as the dataset's benchmark probe (D307); unstratified subsets (D170)",
            "seed: 0  # D239",
            f"alphas: {ALPHAS}  # D246",
            f"cv_groups: {str(groups.pop()).lower()}  # as the dataset's benchmark probe (the runs' evaluation.cv_groups)",
            "cv_folds: 5  # as the benchmark (D26)",
            "fft_reference: true  # |rfft| of the same windows, probed the same way (D244)",
            "per_bearing: false  # D265: run-to-failure data only",
            "runs:",
        ] + [f"  - {runs[m]}" for m in ssl] + ([f"  - {runs['minirocket']}"] if "minirocket" in runs else [])
        text = "\n".join(lines) + "\n"
        if os.path.exists(path) and open(path, encoding="utf-8").read() == text:
            continue  # unchanged: not rewritten, so the queue does not rerun it
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"{d}: {len(ssl)} SSL runs" + (" + MiniRocket" if "minirocket" in runs else ""))
    for d, why in LEFT_OUT.items():
        print(f"left out {d}: {why}")


if __name__ == "__main__":
    main()
