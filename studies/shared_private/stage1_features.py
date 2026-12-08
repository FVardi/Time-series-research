"""Stage 1 of the Herning check without SSL (D348), features: which bands, window lengths and statistics carry
film-thickness information. Same sweeps and split as the Herning test (D335 subset).

Usage (from the repository root; needs shared_private_subset.npz from herning_features.py; reads the canonical
signals, takes a while):
    uv run python studies/shared_private/stage1_features.py
then the probe:
    uv run python studies/shared_private/stage1_probe.py

Per sweep and sensor:
  1. decimate by 4 to 1.25 MHz, as Paper 1 (harness/features/mssp_decimated.py, D316);
  2. two fixed band grids over Paper 1's ranges (AE 31.25-500 kHz, UL 0.625-20 kHz; D316), halving down from the top:
     octave (AE 4, UL 5 bands; Paper 1's bands) and 1/3 octave (AE 12, UL 15; each octave split in three by the
     ratio 2^(1/3), own choice, D348); each band filtered on the whole sweep (order-5 zero-phase Butterworth,
     mssp_features.bandpass_filter, D50);
  3. consecutive windows of 0.1, 0.25, 0.5, 1, 2 and 5 ms (D348; 0.25 ms = 312 samples), incomplete last window dropped;
  4. per window the log power, ln(mean square) as D165/D337, and for windows of 0.5 ms and longer the kurtosis,
     mean(((x - mean) / sd)^4) as Paper 1 (mssp_features.extract_features, D49); 0.1 and 0.25 ms log power only (D348);
  5. per sweep the mean and the SD (ddof 1) of each over the windows.
Writes data/derived/herning_lubricant/stage1_features.npz (derived data, not in git): F (sweeps, features), one
description per feature (sensor, grid, f_lo, f_hi in Hz, window_ms, stat, summary), and run_id, capture_id in the
subset file's order.
"""

import os
import time
from pathlib import Path

import numpy as np
from scipy.signal import decimate

CONFIG = "configs/mssp_herning_lubricant_both.yaml"  # Paper 1's config: data root, channels, sampling rate
SUBSET = "data/derived/herning_lubricant/shared_private_subset.npz"  # the D335 sweeps (herning_features.py)
OUT = "data/derived/herning_lubricant/stage1_features.npz"
TOPS = {"AE": 500e3, "UL": 20e3}  # top of each sensor's range in Hz (D316)
OCTAVES = {"AE": 4, "UL": 5}  # octaves below the top (D316)
GRIDS = {"octave": 1, "third": 3}  # bands per octave (D348)
WINDOWS_MS = [0.1, 0.25, 0.5, 1, 2, 5]  # window lengths (D348)
KURTOSIS_FROM_MS = 0.5  # kurtosis only for windows at least this long (D348)
CHUNK = 20  # sweeps loaded at once (memory only)


def band_grid(top, n_octaves, per_octave):
    """Bands (f_lo, f_hi) in Hz, halving down from top in steps of 2^(1/per_octave); lowest band first."""
    r = 2 ** (1 / per_octave)
    return [(top / r ** (k + 1), top / r ** k) for k in reversed(range(n_octaves * per_octave))]


def window_stats(x, n):
    """Consecutive windows of n samples of x -> per window the log power and the kurtosis."""
    w = x[: len(x) // n * n].reshape(-1, n)
    log_power = np.log(np.mean(w ** 2, axis=1))
    d = w - w.mean(axis=1, keepdims=True)
    kurtosis = np.mean(d ** 4, axis=1) / np.mean(d ** 2, axis=1) ** 2  # = mean((d / sd)^4), sd with ddof 0
    return log_power, kurtosis


def stats_of(ms):
    """Statistics computed for a window length."""
    return ["log_power", "kurtosis"] if ms >= KURTOSIS_FROM_MS else ["log_power"]


def describe(channels):
    """One row (sensor, grid, f_lo, f_hi, window_ms, stat, summary) per feature, in the order sweep_features writes."""
    return [(ch, grid, lo, hi, ms, stat, summary)
            for ch in channels
            for grid, per in GRIDS.items()
            for lo, hi in band_grid(TOPS[ch], OCTAVES[ch], per)
            for ms in WINDOWS_MS
            for stat in stats_of(ms)
            for summary in ("mean", "sd")]


def sweep_features(s, channels, fs):
    """One sweep (samples, channels) at fs -> its features, in the order of describe()."""
    from harness.baselines.mssp_features import bandpass_filter
    from harness.features import mssp_decimated

    fs_d = fs / mssp_decimated.FACTOR
    out = []
    for c, ch in enumerate(channels):
        x = decimate(s[:, c], mssp_decimated.FACTOR)  # scipy defaults, as mssp_decimated (D316)
        for grid, per in GRIDS.items():
            for lo, hi in band_grid(TOPS[ch], OCTAVES[ch], per):
                xb = bandpass_filter(x, fs_d, lo, hi)  # whole sweep first
                for ms in WINDOWS_MS:
                    values = dict(zip(("log_power", "kurtosis"), window_stats(xb, int(round(ms * 1e-3 * fs_d)))))
                    for stat in stats_of(ms):
                        out += [values[stat].mean(), values[stat].std(ddof=1)]
    return np.array(out)


def main():
    from harness import runs
    from harness.data import canonical
    from harness.features import mssp_decimated

    os.chdir(Path(__file__).resolve().parents[2])  # paths are relative to the repository root
    cfg = runs.load_config(CONFIG)
    channels, fs = cfg["channels"], float(cfg["windows"]["sample_rate_hz"])
    for ch in channels:  # the octave grid must be Paper 1's bands (D316)
        assert np.allclose(band_grid(TOPS[ch], OCTAVES[ch], 1), mssp_decimated.BANDS[ch])
    sub = np.load(SUBSET)
    run_id, capture_id = sub["run_id"], sub["capture_id"]
    desc = describe(channels)
    print(f"{len(run_id)} sweeps, {len(desc)} features per sweep", flush=True)

    F = np.zeros((len(run_id), len(desc)), np.float32)
    t0 = time.time()
    for r in np.unique(run_id):
        rows = np.flatnonzero(run_id == r)
        for k in range(0, len(rows), CHUNK):
            idx = rows[k:k + CHUNK]
            S = canonical.load_captures(cfg["data_root"], cfg["dataset"], r, capture_id[idx].tolist(), channels)
            for i, s in zip(idx, S):
                F[i] = sweep_features(s, channels, fs)
        print(f"  {r}: {len(rows)} sweeps ({time.time() - t0:.0f} s)", flush=True)

    cols = list(zip(*desc))
    np.savez_compressed(OUT, F=F, sensor=np.array(cols[0]), grid=np.array(cols[1]), f_lo=np.array(cols[2]),
                        f_hi=np.array(cols[3]), window_ms=np.array(cols[4]), stat=np.array(cols[5]),
                        summary=np.array(cols[6]), run_id=run_id, capture_id=capture_id)
    print(f"wrote {OUT}: F {F.shape}")


if __name__ == "__main__":
    main()
