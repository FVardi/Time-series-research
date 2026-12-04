"""Herning input for the shared-private study (D337): a random tenth of the lubricant campaign's labelled sweeps as
sequences of one number per window and sensor, the log energy of the broadband signal, with labels, operating
conditions and the Paper 1 statistics of the same sweeps.

Usage (from the repository root; reads the canonical signals, takes some minutes):
    uv run python studies/shared_private/herning_features.py

Sweeps: the sensor-complementarity study's sweeps and split (configs/mssp_herning_lubricant_both.yaml: slip-ring
runs, D316/D318; labelled sweeps only; random 80/20 split, seed 0, via harness.windows.part_captures), then
(own choice, D335) a random FRACTION of the training and of the test sweeps, so the subset keeps the same split.

Feature per sweep, sensor and window (user, D337: start simple):
  1. decimate by 4 to 1.25 MHz, as the Paper 1 statistics (harness/features/mssp_decimated.py, D316);
  2. the broadband signal as Paper 1 defines it (mssp_decimated.BROADBAND, D316): AE band-passed to 31.25-500 kHz,
     UL low-passed to 20 kHz (order-5 zero-phase Butterworth over the whole sweep);
  3. consecutive windows of 0.5 ms (user; 625 samples; a 0.1 s sweep gives 200 windows);
  4. per window the log energy: natural log of the mean square (as D165's log_energy).
  -> (sweeps, 200 windows, 2): AE, then UL.

Writes data/derived/herning_lubricant/shared_private_subset.npz (derived data, not in git) with X, feature names,
split, label (relative film thickness, D309), speed (rpm), temperature (C), load (kg), oil, run_id, capture_id, and
mssp (the 154 Paper 1 statistics of the same sweeps, from the stored file, for the baseline probe).
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import decimate

FRACTION = 0.1  # share of the training and of the test sweeps kept (own choice, D335)
SEED = 0  # seed of that draw
CONFIG = "configs/mssp_herning_lubricant_both.yaml"  # Paper 1's sweeps, split and stored statistics
WINDOW_S = 0.5e-3  # window duration (user, D337)
CHUNK = 20  # sweeps loaded at once (memory only)
OUT = "data/derived/herning_lubricant/shared_private_subset.npz"  # relative to the repository root


def sweep_features(s, channels, fs):
    """One sweep (samples, channels) at fs -> (windows, channels): log energy of each channel's broadband signal
    (D316's definition) in consecutive windows of WINDOW_S."""
    from harness.baselines.mssp_features import bandpass_filter
    from harness.features import mssp_decimated

    fs_d = fs / mssp_decimated.FACTOR
    window = int(round(WINDOW_S * fs_d))  # 625 samples at 1.25 MHz
    cols = []
    for c, ch in enumerate(channels):
        x = decimate(s[:, c], mssp_decimated.FACTOR)  # scipy defaults, as mssp_decimated (D316)
        xb = bandpass_filter(x, fs_d, *mssp_decimated.BROADBAND[ch])  # whole sweep first (UL: f_lo = 0 -> low-pass)
        n = len(xb) // window  # incomplete last window dropped
        cols.append(np.log(np.mean(xb[: n * window].reshape(n, window) ** 2, axis=1)))
    return np.stack(cols, axis=1)


def feature_names(channels):
    from harness.features import mssp_decimated

    return [f"{ch} broadband {lo / 1e3:.3g}-{hi / 1e3:.3g} kHz log_energy"
            for ch in channels for lo, hi in [mssp_decimated.BROADBAND[ch]]]


def main():
    from harness import runs, windows
    from harness.data import canonical
    from harness.features import mssp_decimated, stored_features
    from harness.labels import HERNING

    os.chdir(Path(__file__).resolve().parents[2])  # paths in the config are relative to the repository root
    cfg = runs.load_config(CONFIG)
    meta = canonical.load_metadata(cfg["data_root"], cfg["dataset"])
    parts = windows.part_captures(cfg, meta)  # labelled sweeps, Paper 1's random split (D317)

    rng = np.random.default_rng(SEED)
    keep = []
    for name in ("train", "test"):
        p = parts[name]
        idx = np.sort(rng.choice(len(p), int(round(FRACTION * len(p))), replace=False))
        keep.append(p.iloc[idx].assign(split=name))
    caps = pd.concat(keep, ignore_index=True)
    channels, fs = cfg["channels"], float(cfg["windows"]["sample_rate_hz"])
    print(f"{len(caps)} sweeps ({(caps.split == 'train').sum()} train, {(caps.split == 'test').sum()} test)", flush=True)

    # features, run by run, a chunk of sweeps at a time
    X = [None] * len(caps)
    for run_id, group in caps.groupby("run_id"):
        rows = group.index.to_numpy()
        for k in range(0, len(rows), CHUNK):
            r = rows[k:k + CHUNK]
            S = canonical.load_captures(cfg["data_root"], cfg["dataset"], run_id, caps.capture_id[r].tolist(), channels)
            for i, s in zip(r, S):
                X[i] = sweep_features(s, channels, fs).astype(np.float32)
        print(f"  {run_id}: {len(rows)} sweeps", flush=True)
    X = np.stack(X)

    # Paper 1's statistics of the same sweeps (stored file, D316), for the baseline probe
    w = cfg["windows"]
    mssp = stored_features.load(w["features_file"], caps.run_id, caps.capture_id,
                                mssp_decimated.settings(channels, w["sample_rate_hz"]))[:, 0, :]

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez_compressed(
        OUT, X=X, names=np.array(feature_names(channels)), split=caps.split.to_numpy(str), label=caps.label.to_numpy(float),
        speed=(caps.telem_vfd_cmd_hz * HERNING["rpm_per_cmd_hz"]).to_numpy(float),  # rpm, as the label (D55)
        temperature=caps.telem_omron_pv_c.to_numpy(float),  # C, housing
        load=np.array([json.loads(e)["test_parameters"]["expected_load_g"] / 1000 for e in caps.run_extras]),  # kg
        oil=caps.run_lubricant.to_numpy(str), run_id=caps.run_id.to_numpy(str), capture_id=caps.capture_id.to_numpy(str),
        mssp=mssp.astype(np.float32), mssp_names=np.array(mssp_decimated.names(channels)))
    print(f"wrote {OUT}: X {X.shape}, mssp {mssp.shape}")


if __name__ == "__main__":
    main()
