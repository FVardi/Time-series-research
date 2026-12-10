"""Input of step 2 of the shared-private study (D355): per sweep, sensor and 0.5 ms window the log power in each
1/3-octave band, for the same sweeps as the Herning test (D335 subset).

Usage (from the repository root; needs shared_private_subset.npz from herning_features.py; reads the canonical
signals, about 20-30 min):
    uv run python studies/shared_private/stage2_features.py
then
    uv run python studies/shared_private/jepa_herning.py

Per sweep and sensor, as stage 1 (stage1_features.py, D348): decimate by 4 to 1.25 MHz (D316); 1/3-octave bands over
Paper 1's ranges (AE 12 bands 31.25-500 kHz, UL 15 bands 0.625-20 kHz; ratio 2^(1/3) from the top), each filtered on
the whole sweep (order-5 zero-phase Butterworth, D50); log power = ln(mean square) in consecutive 0.5 ms windows
(user, D355; 625 samples, 200 windows, as D337); no kurtosis (user, D355: it added nothing at 1/3 octave in stage 1).
Writes data/derived/herning_lubricant/stage2_input.npz (derived data, not in git): X (sweeps, 200, 27), AE bands
first, lowest band first per sensor; names; run_id, capture_id in the subset file's order.
"""

import os
import time
from pathlib import Path

import numpy as np
from scipy.signal import decimate

from stage1_features import CHUNK, CONFIG, OCTAVES, SUBSET, TOPS, band_grid

OUT = "data/derived/herning_lubricant/stage2_input.npz"
WINDOW_MS = 0.5  # user, D355
PER_OCTAVE = 3  # 1/3 octave (D348, D355)


def sweep_input(s, channels, fs):
    """One sweep (samples, channels) at fs -> (windows, bands of all channels): log power per band and window."""
    from harness.baselines.mssp_features import bandpass_filter
    from harness.features import mssp_decimated

    fs_d = fs / mssp_decimated.FACTOR
    n = int(round(WINDOW_MS * 1e-3 * fs_d))  # 625 samples
    cols = []
    for c, ch in enumerate(channels):
        x = decimate(s[:, c], mssp_decimated.FACTOR)  # scipy defaults, as mssp_decimated (D316)
        for lo, hi in band_grid(TOPS[ch], OCTAVES[ch], PER_OCTAVE):
            xb = bandpass_filter(x, fs_d, lo, hi)  # whole sweep first
            w = xb[: len(xb) // n * n].reshape(-1, n)
            cols.append(np.log(np.mean(w ** 2, axis=1)))
    return np.stack(cols, axis=1)


def names(channels):
    return [f"{ch} {lo / 1e3:.3g}-{hi / 1e3:.3g} kHz log_power"
            for ch in channels for lo, hi in band_grid(TOPS[ch], OCTAVES[ch], PER_OCTAVE)]


def main():
    from harness import runs
    from harness.data import canonical

    os.chdir(Path(__file__).resolve().parents[2])  # paths are relative to the repository root
    cfg = runs.load_config(CONFIG)
    channels, fs = cfg["channels"], float(cfg["windows"]["sample_rate_hz"])
    sub = np.load(SUBSET)
    run_id, capture_id = sub["run_id"], sub["capture_id"]
    X = [None] * len(run_id)
    t0 = time.time()
    for r in np.unique(run_id):
        rows = np.flatnonzero(run_id == r)
        for k in range(0, len(rows), CHUNK):
            idx = rows[k:k + CHUNK]
            S = canonical.load_captures(cfg["data_root"], cfg["dataset"], r, capture_id[idx].tolist(), channels)
            for i, s in zip(idx, S):
                X[i] = sweep_input(s, channels, fs).astype(np.float32)
        print(f"  {r}: {len(rows)} sweeps ({time.time() - t0:.0f} s)", flush=True)
    X = np.stack(X)
    np.savez_compressed(OUT, X=X, names=np.array(names(channels)), run_id=run_id, capture_id=capture_id)
    print(f"wrote {OUT}: X {X.shape}")


if __name__ == "__main__":
    main()
