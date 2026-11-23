"""Run every combination of a config's literature protocol and report the mean over them (D220).

Usage:
    uv run python scripts/run_combinations.py configs/fft_paderborn.yaml
    uv run python scripts/run_combinations.py configs/fft_paderborn.yaml --seeds 0 --combinations 0 1

For each combination k: scripts/pretrain.py --combination k (in its own process, D281), then scripts/evaluate.py
on its run.
Then writes runs/<date_time>_<name>_combinations.csv with the test accuracy of every combination,
probe, label fraction and seed, and prints the mean over the combinations per probe, label fraction
and seed: Lessmeier et al. (2016) report "the mean classification accuracy for the 10 combinations".
"""

import argparse
import os
import subprocess
import sys
from datetime import datetime

import pandas as pd
import torch

import evaluate  # scripts/evaluate.py (this script's folder is on the import path)
from harness import protocols, runs

N_COMBINATIONS = {"paderborn_lessmeier": len(protocols.COMBINATIONS)}  # 10 (D220)


def pretrain_in_own_process(config_path, seeds, k):
    """scripts/pretrain.py --combination k in a separate Python process, so all its memory, GPU memory included,
    is released when it ends (D281: TF-JEPA on Paderborn kept part of combination 0 on the GPU, and combination 1
    ran out of memory). Its output is shown as it comes; returns the run folder from its 'Done:' line."""
    cmd = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "pretrain.py"),
           config_path, "--combination", str(k)]
    if seeds is not None:
        cmd += ["--seeds", *[str(s) for s in seeds]]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}  # the child's output arrives through a pipe
    folder = None
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", env=env) as p:
        for line in p.stdout:
            print(line, end="", flush=True)
            if line.startswith("Done: "):
                folder = line[len("Done: "):].strip()
    if p.returncode != 0 or folder is None:
        raise RuntimeError(f"scripts/pretrain.py failed for combination {k} (exit code {p.returncode})")
    return folder


def main(config_path, seeds=None, combinations=None):
    cfg = runs.load_config(config_path)
    protocol = cfg["split"]["protocol"]
    combinations = combinations if combinations is not None else range(N_COMBINATIONS[protocol])
    rows = []
    for k in combinations:
        folder = pretrain_in_own_process(config_path, seeds, k)  # D281
        evaluate.main(folder)
        results = pd.read_csv(os.path.join(folder, "results.csv"))
        rows.append(results.assign(combination=k, run=folder.replace(os.sep, "/")))
    table = pd.concat(rows, ignore_index=True)
    out = os.path.join("runs", f"{datetime.now():%Y%m%d_%H%M%S}_{cfg['name']}_combinations.csv")
    table.to_csv(out, index=False)
    mean = table.groupby(["probe", "label_fraction", "seed"]).accuracy.agg(["mean", "count"])
    print(f"\nMean test accuracy over the combinations (count = combinations):\n{mean}\n\nAll rows: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--seeds", type=int, nargs="+", help="seeds instead of the config's (D201)")
    parser.add_argument("--combinations", type=int, nargs="+", help="only these combinations (default: all)")
    args = parser.parse_args()
    torch.set_num_threads(os.cpu_count())
    main(args.config, args.seeds, args.combinations)
