"""Quick test of an idea on held-out TRAINING data; the test set is never scored (D306).

Usage (from the repository root):
    uv run python studies/ideas/quick.py studies/ideas/configs/example_forda.yaml

1. Loads the dataset's training data; one fold of it is held out for validation (config: holdout).
2. Pretrains the idea (config: method) on the rest, and the methods under 'compare' in the same way.
3. Fits the harness probes on the rest (the dataset's label budgets) and scores the held-out part.
Writes runs/ideas/<date_time>_<name>/, which scripts/status.py does not read.

A method is studies/ideas/models/<name>.py or, if there is none, harness/methods or harness/baselines.
Not supported (stops): regression, literature protocols with combinations (Paderborn, D216), the XJTU-SY
options (per-window standardisation, pooling per capture), random_init and methods with conditions.
"""

import argparse
import importlib
import importlib.util
import os
import shutil
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from harness import evaluate, runs, windows
from harness.data import canonical

HERE = os.path.dirname(os.path.abspath(__file__))


def check_supported(cfg):
    """Stop on settings this script would otherwise ignore."""
    w = cfg.get("windows", {})
    unsupported = {"task: regression": cfg.get("task") == "regression",
                   "split: protocol": "protocol" in cfg.get("split", {}),
                   "windows: standardise: per_window": w.get("standardise") == "per_window",
                   "windows: pool_per_capture": "pool_per_capture" in w,
                   "evaluation: time_window": "time_window" in cfg["evaluation"],
                   "random_init": "random_init" in cfg,
                   "conditions": "conditions" in cfg}
    found = [name for name, present in unsupported.items() if present]
    if found:
        raise ValueError(f"quick.py does not support: {found}")


def load_training(cfg):
    """The dataset's training windows and 'pretrain_only' windows: X, table, X_only, table_only."""
    meta = canonical.load_metadata(cfg["data_root"], cfg["dataset"])
    if "split" in cfg:
        parts = windows.prepare(cfg, meta)  # also cuts the test windows; they are dropped here
        return *parts["train"], *parts["pretrain_only"]
    # whole captures with an official split (FordA): only the training captures are read
    caps = meta["captures"][meta["captures"].official_split == "train"].reset_index(drop=True)
    X = canonical.load_captures(cfg["data_root"], cfg["dataset"], cfg["run_id"], caps.capture_id, cfg["channels"])
    table = caps[["run_id", "capture_id", "label"]].assign(start=0, group=None)
    return X, table, X[:0], table.iloc[:0]


def holdout_units(table, cfg):
    """What must stay on one side: the group (e.g. bearing) where the dataset's probe folds are grouped (P17),
    the window where its protocol splits windows at random, otherwise the capture."""
    if cfg["evaluation"].get("cv_groups", False):
        if table.group.isna().any():
            raise ValueError("cv_groups is set, but some training windows have no group")
        return table.group.astype(str).to_numpy()
    if "random_windows" in cfg.get("split", {}):
        return np.arange(len(table)).astype(str)
    return (table.run_id.astype(str) + "/" + table.capture_id.astype(str)).to_numpy()


def split_holdout(table, y, cfg):
    """Rows to fit on and rows to validate on: one fold of a stratified k-fold over the units (D306)."""
    units, h = holdout_units(table, cfg), cfg["holdout"]
    if len(set(units)) == len(units):  # every row is its own unit
        folds = StratifiedKFold(h["folds"], shuffle=True, random_state=h["seed"]).split(units, y)
    else:
        folds = StratifiedGroupKFold(h["folds"], shuffle=True, random_state=h["seed"]).split(units, y, units)
    fit, val = next(iter(folds))
    for part, rows in (("fit", fit), ("validation", val)):
        if set(y[rows]) != set(y):  # e.g. a class with a single bearing
            raise ValueError(f"the {part} part lacks a class; choose another holdout seed or number of folds")
    return fit, val


def pretrain_only_rows(table_only, table_val, cfg):
    """Mask of the 'pretrain_only' windows that share neither capture nor group with the validation part."""
    def key(t):
        return t.run_id.astype(str) + "/" + t.capture_id.astype(str)
    keep = ~key(table_only).isin(set(key(table_val)))
    if cfg["evaluation"].get("cv_groups", False):
        keep &= ~table_only.group.astype(str).isin(set(table_val.group.astype(str)))
    return keep.to_numpy(dtype=bool)


def load_method(name, folder):
    """The method's module; an idea's file is copied to the run folder, as it is often not committed yet."""
    path = os.path.join(HERE, "models", f"{name}.py")
    if os.path.exists(path):
        shutil.copy(path, folder)
        spec = importlib.util.spec_from_file_location(f"idea_{name}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    package = "methods" if os.path.exists(os.path.join("harness", "methods", f"{name}.py")) else "baselines"
    return importlib.import_module(f"harness.{package}.{name}")


def fit_probe(probe, Z, y, groups, seed):
    if probe == "logreg" and groups is not None:  # folds grouped by bearing / subject (P17)
        return evaluate.logreg_grouped(Z, y, groups, seed)[0]
    return evaluate.PROBES[probe](Z, y)


def main(config_path):
    cfg = runs.load_config(config_path)
    check_supported(cfg)
    folder = os.path.join("runs", "ideas", f"{datetime.now():%Y%m%d_%H%M%S}_{cfg['name']}")
    os.makedirs(folder)
    with open(os.path.join(folder, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=None)  # shared parts merged in
    runs.save_json(os.path.join(folder, "git.json"), runs.git_commit())

    # Data: hold out first, then standardise with statistics of the pretraining windows only (P7)
    X, table, X_only, table_only = load_training(cfg)
    classes, y = np.unique(table.label.to_numpy(), return_inverse=True)
    fit, val = split_holdout(table, y, cfg)
    keep = pretrain_only_rows(table_only, table.iloc[val], cfg)
    X_pre = np.concatenate([X[fit], X_only[keep]])
    X_fit, X_val, y_fit, y_val = X[fit], X[val], y[fit], y[val]
    if cfg.get("windows", {}).get("standardise"):
        stats = windows.standardisation(X_pre)
        X_pre, X_fit, X_val = (windows.standardise(A, stats) for A in (X_pre, X_fit, X_val))
    groups = table.group.to_numpy()[fit] if cfg["evaluation"].get("cv_groups", False) else None
    part = np.full(len(table), "fit", dtype=object)
    part[val] = "validation"
    table.assign(part=part).to_csv(os.path.join(folder, "windows.csv"), index=False)
    print(f"{len(X_pre)} series for pretraining, {len(fit)} for the probe, {len(val)} for validation; "
          f"{len(classes)} classes", flush=True)

    rows = []
    for name in [cfg["method"], *cfg["compare"]]:
        method = load_method(name, folder)
        if hasattr(method, "check_settings"):
            method.check_settings(cfg[name])
        for seed in cfg["seeds"]:
            print(f"{name}, seed {seed}", flush=True)
            runs.set_seed(seed)
            start = time.perf_counter()
            model, losses = method.pretrain(X_pre, cfg[name], cfg["device"])
            pretrain_s = time.perf_counter() - start
            Z_fit, Z_val = method.encode(model, X_fit), method.encode(model, X_val)
            runs.save_json(os.path.join(folder, f"loss_{name}_seed{seed}.json"), [float(x) for x in losses])
            for fraction in cfg["evaluation"]["label_fractions"]:
                idx = evaluate.label_subset(y_fit, fraction, seed)
                for probe in cfg["evaluation"]["probes"]:
                    clf = fit_probe(probe, Z_fit[idx], y_fit[idx], None if groups is None else groups[idx], seed)
                    rows.append({"method": name, "seed": seed, "probe": probe, "label_fraction": fraction,
                                 "n_labels": len(idx), **evaluate.scores(clf, Z_val, y_val),
                                 "pretrain_s": round(pretrain_s, 1)})
            pd.DataFrame(rows).to_csv(os.path.join(folder, "results.csv"), index=False)  # after every method

    results = pd.DataFrame(rows)
    print("\nHeld-out training data, mean over seeds (not comparable with test results):")
    print(results.groupby(["label_fraction", "probe", "method"])[["accuracy", "macro_f1"]].mean().round(3).to_string())
    print(f"Done: {folder.replace(os.sep, '/')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    torch.set_num_threads(os.cpu_count())
    main(parser.parse_args().config)
