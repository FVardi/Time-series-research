"""Stage 1: pretrain an encoder per seed and store its representations (D10).

Usage:
    uv run python scripts/pretrain.py configs/ts2vec_forda.yaml
    uv run python scripts/pretrain.py configs/ts2vec_forda.yaml --seeds 0   # exploration: only seed 0 (D201)
    uv run python scripts/pretrain.py configs/fft_paderborn.yaml --combination 3   # a protocol's combination (D220)

--seeds replaces the config's seeds for this run only; the run's copy of the config
(config.yaml in the run folder) is changed to the seeds actually used and says so (D201).

Creates runs/<date_time>_<name>/ and, per seed, seed_<k>/ containing the model,
the representations of the training and test series, the training loss and the
wall-clock time of each stage (timing.json, D79). The run folder also gets
hardware.json (where the times were measured).
A config with split: {protocol: <name>} (D216, e.g. Paderborn, D220) needs --combination k: the split
is that combination of the protocol (harness/protocols.py), the run is named <name>_c<k>, and the
filled-in split is saved as split.json. scripts/run_combinations.py runs all combinations.
Only training inputs are used for pretraining; test inputs never are.
A config with a 'split' section (D147, e.g. CWRU) is cut into windows by harness/windows.py:
pretraining then uses the training windows plus any 'pretrain_only' windows, and the run
stops if a test capture or test bearing would be used for pretraining (D121); with windows
split at random ('random_windows', D163), if a test window would be (D176).
A config with 'rankme_epsilon' also stores RankMe of the training representations per seed
(rankme.json; D152), as a diagnostic only.
Baselines (raw, fft, envelope, catch22, minirocket, mssp) run through the same steps (D77).

Random-init baseline (D134): a config with 'random_init: as_initialised' or
'random_init: bn_from_train' stores the representations of the method's encoder as built,
without training (see harness/random_init.py). Without the key, the method is pretrained.
"""

import argparse
import os
import platform
import re
import sys
import time

import numpy as np
import pandas as pd
import torch

from harness import diagnostics, protocols, random_init, runs, windows
from harness.data import canonical
from harness.baselines import catch22, envelope, fft, minirocket, mssp, pooled, raw
from harness.methods import (crt, fantxent, fei, frera, patchtst, simmtm, sleepgpt, tfc_frozen, tfjepa, tloss, ts2vec, ts2vec_split, tsjepa,
                             tstcc, tsmtm, series2vec, wjepa)

METHODS = {"ts2vec": ts2vec, "tloss": tloss, "tsjepa": tsjepa, "patchtst": patchtst, "tstcc": tstcc,
           "tfjepa": tfjepa, "fei": fei, "wjepa": wjepa, "tsmtm": tsmtm, "crt": crt, "series2vec": series2vec, "fantxent": fantxent, "sleepgpt": sleepgpt, "simmtm": simmtm, "frera": frera, "tfc": tfc_frozen,  # tfc: our TF-C (D122, D123)
           "raw": raw, "fft": fft, "catch22": catch22, "minirocket": minirocket,  # baselines (D75, D85)
           "envelope": envelope,  # squared envelope spectrum baseline (D161)
           "mssp": mssp,  # rig baseline (D49, D85)
           "pooled": pooled,  # feature sequence averaged over time (D166)
           "ts2vec_split": ts2vec_split}  # split-representation pilot (D182, D183, D197, D198)
# Methods with an encoder to leave untrained (D134); their pretrain() takes train=False.
RANDOM_INIT_METHODS = ("ts2vec", "tloss", "tsjepa", "patchtst", "tstcc", "tfjepa", "fei", "wjepa", "tsmtm", "crt", "series2vec", "fantxent", "sleepgpt", "simmtm", "frera", "tfc")


def load_split(cfg, meta, split):
    """Inputs, class labels and capture IDs of one official split."""
    caps = meta["captures"][meta["captures"].official_split == split]
    X = canonical.load_captures(cfg["data_root"], cfg["dataset"], cfg["run_id"], caps.capture_id, cfg["channels"])
    return X, caps.label.to_numpy(), caps.capture_id.to_numpy()


def window_table(cfg, split, capture_ids, n_samples):
    """Which data each representation was computed from (D33).

    Row i of Z_<split>.npy belongs to the row of this table with this split and row == i.
    Here every input is a whole capture, so start = 0 and stop = its length
    (stop is exclusive, as in canonical.load_signal).
    """
    return pd.DataFrame({
        "split": split,
        "row": np.arange(len(capture_ids)),
        "run_id": cfg["run_id"],
        "capture_id": capture_ids,
        "channels": ";".join(cfg["channels"]),
        "start": 0,
        "stop": n_samples,
    })


def windowed_inputs(cfg, meta, folder):
    """Inputs of a config with a 'split' section (D147), cut into windows (harness/windows.py).

    Returns the pretraining inputs ('train' and 'pretrain_only' windows, without labels, D126),
    the labelled training and test windows with their classes, and the window table (D33).
    Stops if a test capture or test bearing is in the pretraining data (D121), or with windows
    split at random, a test window (D176). If the config
    says so, every window is standardised per channel with the mean and SD of the pretraining
    windows (D137); the statistics are saved in the run folder. With standardise: per_window,
    each window is standardised by its own mean and SD instead (D232).
    """
    parts = windows.prepare(cfg, meta)
    (X_train, t_train), (X_test, t_test), (X_only, t_only) = parts["train"], parts["test"], parts["pretrain_only"]
    table = pd.concat([t_train, t_test, t_only], ignore_index=True)
    if "random_windows" in cfg["split"]:  # windows of one capture on both sides by design (D163): checked per window (D176)
        windows.check_windows_separate(table)
    else:
        windows.check_separate(table)
    # no copy when there are no pretraining-only windows: X_pre is X_train itself (D282: Speech Commands ran out of
    # memory); the same values, and no method or baseline writes into its inputs
    X_pre = np.concatenate([X_train, X_only]) if len(X_only) else X_train
    if cfg["windows"]["standardise"] == "per_window":  # each window by its own mean and SD (D232; DSCN Eq. 14)
        X_pre, X_train, X_test = (windows.standardise_per_window(X) for X in (X_pre, X_train, X_test))
    elif cfg["windows"]["standardise"]:
        stats = windows.standardisation(X_pre)
        # the channels of X: the signal channels, or the features (D165, D181)
        features = cfg["windows"].get("features")
        names = windows.FEATURE_SETS[features].names(cfg["channels"]) if features else cfg["channels"]
        runs.save_json(os.path.join(folder, "standardisation.json"),
                       {"channels": names, "mean": stats["mean"].tolist(), "std": stats["std"].tolist()})
        # in place for float64 windows (no second copy, D281); stored features of another type as before.
        # Each array once: X_pre can be X_train itself (D282).
        done = {}
        for X in (X_pre, X_train, X_test):
            if id(X) not in done:
                done[id(X)] = (windows.standardise_in_place(X, stats) if X.dtype == np.float64
                               else windows.standardise(X, stats))
        X_pre, X_train, X_test = done[id(X_pre)], done[id(X_train)], done[id(X_test)]
    print(f"windows: {len(X_train)} training, {len(X_test)} test, {len(X_only)} pretraining only "
          f"({len(X_pre)} for pretraining)", flush=True)
    return X_pre, X_train, t_train.label.to_numpy(), X_test, t_test.label.to_numpy(), table


def save_array(path, X):
    """np.save, but arrays over 1 GB are written in parts of about 256 MB: on Windows a single write of several
    GB fails ('... requested and ... written', MiniRocket on SleepEEG, D281). The same file as np.save."""
    X = np.asarray(X)
    if X.nbytes < 2**30 or X.ndim == 0 or len(X) == 0:
        np.save(path, X)
        return
    out = np.lib.format.open_memmap(path, mode="w+", dtype=X.dtype, shape=X.shape)  # header as np.save
    rows = max(1, 2**28 // max(1, X[0].nbytes))  # rows per part
    for i in range(0, len(X), rows):
        out[i:i + rows] = X[i:i + rows]
    out.flush()
    del out


def clock(device):
    """Wall-clock time in seconds (D79). On a GPU, waits for queued work first, so it is counted."""
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return time.perf_counter()


def hardware(device):
    """Where the times were measured (D79)."""
    info = {"platform": platform.platform(), "processor": platform.processor(), "cpu_count": os.cpu_count(),
            "torch_threads": torch.get_num_threads(), "device": device}
    if device.startswith("cuda"):
        info["gpu"] = torch.cuda.get_device_name()
    return info


def record_seed_override(folder, seeds):
    """Write the seeds given with --seeds into the run's copy of the config (D201).

    The run folder's config.yaml is a copy of the config file; its 'seeds:' line is replaced,
    so the copy shows the seeds the run actually used and that they came from the command line.
    """
    path = os.path.join(folder, "config.yaml")
    with open(path) as f:
        text = f.read()
    line = f"seeds: {seeds}  # set with --seeds on the command line (D201), not the config file's seeds"
    text, n = re.subn(r"^seeds:.*$", line, text, flags=re.MULTILINE)
    if n != 1:  # exactly one top-level 'seeds:' line expected
        raise ValueError(f"expected one 'seeds:' line in {path}, found {n}")
    with open(path, "w") as f:
        f.write(text)


def main(config_path, seeds=None, combination=None):
    cfg = runs.load_config(config_path)
    if seeds is not None:  # D201: e.g. --seeds 0 while exploring; the config file is left unchanged
        cfg["seeds"] = seeds
    protocol = cfg.get("split", {}).get("protocol")  # D216: a literature protocol named in the config
    if (protocol is None) != (combination is None):
        raise ValueError("--combination is needed for, and only for, a config with split: {protocol: ...}")
    if protocol is not None:  # one run per combination, e.g. Lessmeier et al. 7.3 on Paderborn (D220)
        cfg["split"] = protocols.PROTOCOLS[protocol](combination)
        cfg["name"] = f"{cfg['name']}_c{combination}"
    method = METHODS[cfg["method"]]
    variant = cfg.get("random_init")  # D134; absent = pretrain as usual
    if variant is not None and (variant not in random_init.VARIANTS or cfg["method"] not in RANDOM_INIT_METHODS):
        raise ValueError(f"random_init must be one of {random_init.VARIANTS}, for one of {RANDOM_INIT_METHODS}")
    if hasattr(method, "check_settings"):  # stop before any work if a setting is still a placeholder
        method.check_settings(cfg[cfg["method"]])
    if getattr(method, "NEEDS_CONDITIONS", False) != ("conditions" in cfg):  # D198
        raise ValueError("'conditions' must be set for, and only for, a method that uses them (D198)")
    folder = runs.new_run_dir(config_path, cfg)
    if seeds is not None:
        record_seed_override(folder, seeds)
    if protocol is not None:  # the run's config.yaml names the protocol; the filled-in split is saved here
        runs.save_json(os.path.join(folder, "split.json"),
                       {"protocol": protocol, "combination": combination, "split": cfg["split"]})
    runs.save_json(os.path.join(folder, "hardware.json"), hardware(cfg["device"]))
    if hasattr(method, "COMPILE_S"):  # code compiled when imported (MiniRocket, numba): recorded, not counted as fit time
        runs.save_json(os.path.join(folder, "compile.json"), {"compile_s": method.COMPILE_S})

    meta = canonical.load_metadata(cfg["data_root"], cfg["dataset"])
    if "split" in cfg:  # split, windows and standardisation set in the config (D147)
        X_pre, X_train, labels_train, X_test, labels_test, table = windowed_inputs(cfg, meta, folder)
    else:  # whole captures with an official split (FordA, FD): unchanged
        X_train, labels_train, ids_train = load_split(cfg, meta, "train")
        X_test, labels_test, ids_test = load_split(cfg, meta, "test")
        X_pre = X_train  # pretraining on the training inputs only
        # Record where every representation comes from, and stop if a test capture
        # would be used for pretraining (D33). The table is the same for all seeds.
        table = pd.concat([window_table(cfg, "train", ids_train, X_train.shape[1]),
                           window_table(cfg, "test", ids_test, X_test.shape[1])], ignore_index=True)
        runs.check_no_overlap(table)
    table.to_csv(os.path.join(folder, "windows.csv"), index=False)
    # D198: operating-condition classes of the pretraining windows, for methods that use them (ts2vec_split)
    conditions = None
    if "conditions" in cfg:
        if "split" not in cfg:
            raise ValueError("'conditions' needs a config with a 'split' section (windowed inputs)")
        conditions, classes = windows.condition_codes(table, meta, cfg["conditions"])
        assert len(conditions) == len(X_pre)
        runs.save_json(os.path.join(folder, "conditions.json"), classes)  # class k of factor c = classes[c][k]
    if cfg.get("task") == "regression":  # a numeric target, e.g. kappa on Herning (D58): no classes
        y_train, y_test = np.asarray(labels_train, dtype=float), np.asarray(labels_test, dtype=float)
    else:
        # Class labels -> 0..K-1, ordered as in the training set (as TS2Vec does).
        classes = np.unique(labels_train)
        if not set(labels_test) <= set(classes):
            raise ValueError(f"test classes missing from training: {sorted(set(labels_test) - set(classes))}")
        runs.save_json(os.path.join(folder, "classes.json"), [str(c) for c in classes])  # class k = classes[k]
        y_train, y_test = np.searchsorted(classes, labels_train), np.searchsorted(classes, labels_test)

    for seed in cfg["seeds"]:
        print(f"seed {seed}: pretraining on {len(X_pre)} series", flush=True)
        out = os.path.join(folder, f"seed_{seed}")
        os.makedirs(out)
        runs.set_seed(seed)
        t0 = clock(cfg["device"])
        if variant is None and conditions is not None:  # D198
            model, loss_log = method.pretrain(X_pre, cfg[cfg["method"]], cfg["device"], conditions)
        elif variant is None:
            model, loss_log = method.pretrain(X_pre, cfg[cfg["method"]], cfg["device"])
        else:  # D134: the encoder as built, untrained; (b) also sets the batch-norm statistics from the pretraining inputs
            model, loss_log = method.pretrain(X_pre, cfg[cfg["method"]], cfg["device"], train=False)
            n_bn = random_init.recompute_batchnorm(model, method.encode, X_pre) if variant == "bn_from_train" else 0
            print(f"  random_init {variant}: untrained encoder, {n_bn} batch-norm layers set from the training series")
        t1 = clock(cfg["device"])
        Z_train = method.encode(model, X_train)
        t2 = clock(cfg["device"])
        Z_test = method.encode(model, X_test)
        t3 = clock(cfg["device"])
        method.save(model, os.path.join(out, "model"))
        save_array(os.path.join(out, "Z_train.npy"), Z_train)  # in parts when large (D281)
        save_array(os.path.join(out, "Z_test.npy"), Z_test)
        if getattr(model, "save_live_encoder", False):  # D207: diagnostic, live encoder of ts2vec_split
            np.save(os.path.join(out, "Z_train_live.npy"), method.encode_live(model, X_train))
            np.save(os.path.join(out, "Z_test_live.npy"), method.encode_live(model, X_test))
        if "rankme_epsilon" in cfg:  # D152: effective rank of the final training representations, a diagnostic only
            r = diagnostics.rankme(torch.from_numpy(np.asarray(Z_train, dtype=np.float64)), cfg["rankme_epsilon"])
            runs.save_json(os.path.join(out, "rankme.json"), {"rankme_Z_train": r, "n": len(Z_train),
                                                               "d": int(np.shape(Z_train)[1])})
            print(f"  RankMe of Z_train: {r:.1f} (of at most {min(np.shape(Z_train))})", flush=True)
        runs.save_json(os.path.join(out, "timing.json"), {
            "pretrain_s": t1 - t0,  # fitting or pretraining (random_init: building, plus the batch-norm pass in (b))
            "encode_train_s": t2 - t1,
            "encode_test_s": t3 - t2,
            "encode_series_per_s": (len(X_train) + len(X_test)) / (t3 - t1),
        })
        np.save(os.path.join(out, "y_train.npy"), y_train)
        np.save(os.path.join(out, "y_test.npy"), y_test)
        runs.save_json(os.path.join(out, "loss.json"), [float(x) for x in loss_log])
    print(f"Done: {folder}")
    # The next step, ready to copy (forward slashes work in PowerShell too).
    print(f"Next: uv run python scripts/evaluate.py {folder.replace(os.sep, '/')}")
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--seeds", type=int, nargs="+", help="seeds for this run instead of the config's (D201)")
    parser.add_argument("--combination", type=int, help="combination of the config's protocol (D216, D220)")
    args = parser.parse_args()
    torch.set_num_threads(os.cpu_count())
    main(args.config, args.seeds, args.combination)
    # FA-NT-Xent on Windows + CUDA: its LSTM dropout runs in cuDNN, and PyTorch frees the cached cuDNN dropout state
    # at interpreter shutdown after CUDA is unloaded, so the process ends with 0xC0000409 although every file is written
    # (found 2026-12-02 by isolating the LSTM's dropout). Ending the process here skips that clean-up: on Windows only
    # TerminateProcess does (os._exit still runs the libraries' shutdown code, where the crash is). Reached only after
    # main() succeeded, so errors still give a non-zero exit code; every file is closed by then.
    if runs.load_config(args.config)["method"] == "fantxent":
        sys.stdout.flush()
        sys.stderr.flush()
        if os.name == "nt":
            import ctypes
            k = ctypes.windll.kernel32
            k.GetCurrentProcess.restype = ctypes.c_void_p  # 64-bit handle; ctypes' default (32-bit int) truncates it
            k.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
            k.TerminateProcess(k.GetCurrentProcess(), 0)
        os._exit(0)
