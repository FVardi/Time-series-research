"""Screen the UCR (128) and UEA (30) archives for periodic structure and spectral class information.

Our own screening, not a benchmark: every measure and threshold below is our choice (2026-11-19).
For each dataset, from the .ts files as distributed (C:/Users/au808956/Documents/Data/raw/ucr_archive, C:/Users/au808956/Documents/Data/raw/uea_archive):

Per series (per channel for multivariate data), on the training file:
  acf_peak  highest autocorrelation after the first zero crossing, at lags up to half the length
            (so at least two repetitions fit); 0 if the autocorrelation never crosses zero.
            Near 1 = the series repeats itself; near 0 = no repetition.
  cycles    length / lag of that peak: how many repetitions the series holds.
  flatness  spectral flatness of the Hann-windowed periodogram without the DC bin
            (geometric / arithmetic mean; white noise about 0.56, a pure tone near 0).
  low_share share of the power in the lowest 5 % of the frequencies (slow trend or shape).
Dataset values are medians over series and channels; periodic_frac = share of series with acf_peak >= 0.5.

Spectral class information (train -> test): every series is reduced to its log power in 32 equal-width
bands from 0 to the Nyquist frequency (any length gives 32 numbers per channel; the phase, i.e. where
things happen in time, is dropped). A nearest-centroid classifier on these features (standardised with
training statistics) gives spec_acc; the same classifier on the raw values gives raw_acc (equal-length
data only); majority = share of the most frequent training class in the test set.

Usage (resumable; datasets already in the CSV are skipped):
    uv run python eda/ucr_uea/spectral_screen.py C:/Users/au808956/Documents/Data/raw eda/ucr_uea/spectral_screen.csv [dataset ...]
"""

import csv
import os
import sys

import numpy as np

BANDS = 32
FIELDS = ["archive", "dataset", "n_train", "n_test", "channels", "length_min", "length_max", "classes",
          "acf_peak", "periodic_frac", "cycles", "flatness", "low_share", "spec_acc", "raw_acc", "majority"]


def read_ts(path):
    """Yield (list of 1-D arrays, one per channel; class label) for each case of a .ts file."""
    with open(path, encoding="utf-8", errors="replace") as f:
        in_data = False
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if not in_data:
                in_data = line.lower() == "@data"
                continue
            *dims, label = line.split(":")
            # numpy's C parser; missing values '?' become NaN
            chans = [fill(np.array(d.replace("?", "nan").split(","), dtype=float)) for d in dims]
            yield chans, label.strip()


def fill(x):
    """Drop leading/trailing missing values (unequal lengths are padded with them) and interpolate inner gaps."""
    ok = np.flatnonzero(np.isfinite(x))
    if len(ok) == 0:
        return x[:0]
    x = x[ok[0]:ok[-1] + 1]
    bad = ~np.isfinite(x)
    if bad.any():
        x[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), x[~bad])
    return x


def series_measures(X):
    """acf_peak, cycles, flatness, low_share (each (c,)) and the 32 log band powers (c, 32) of the c series in X
    (c, n), all of length n (the channels of one case)."""
    X = X - X.mean(axis=1, keepdims=True)
    c, n = X.shape
    p = np.abs(np.fft.rfft(X * np.hanning(n), axis=1)) ** 2
    p = p[:, 1:] + 1e-20  # without DC
    flat = np.exp(np.mean(np.log(p), axis=1)) / np.mean(p, axis=1)
    low = p[:, :max(1, int(np.ceil(0.05 * p.shape[1])))].sum(1) / p.sum(1)
    edges = np.linspace(0, p.shape[1], BANDS + 1).astype(int)  # equal-width bands of normalised frequency
    bands = np.stack([p[:, a:max(a + 1, b)].mean(1) for a, b in zip(edges[:-1], edges[1:])], axis=1)
    r = np.fft.irfft(np.abs(np.fft.rfft(X, 2 * n, axis=1)) ** 2, axis=1)[:, :n]  # autocorrelation by FFT
    r = r / np.where(r[:, :1] > 0, r[:, :1], np.inf)
    acf, cycles = np.zeros(c), np.full(c, np.nan)
    for i in range(c):
        below = np.flatnonzero(r[i] <= 0)
        if len(below) and 0 < below[0] < n // 2:  # below[0] == 0: constant series
            lag = below[0] + np.argmax(r[i, below[0]:n // 2])
            acf[i], cycles[i] = r[i, lag], n / lag
    return acf, cycles, flat, low, np.log(bands)


def nearest_centroid(Xtr, ytr, Xte, yte):
    """Accuracy of the nearest class mean (Euclidean) after standardising with the training statistics."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-12
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    classes = sorted(set(ytr))
    cent = np.stack([Xtr[np.array(ytr) == c].mean(0) for c in classes])
    d = (cent ** 2).sum(1)[None] - 2 * Xte @ cent.T  # squared distance up to a per-row constant
    return float(np.mean(np.array(classes)[d.argmin(1)] == np.array(yte)))


def screen(archive, folder, name):
    out = {"archive": archive, "dataset": name}
    feats, raws, labels, per_series, lengths, channels = {}, {}, {}, [], [], 0
    for part in ("TRAIN", "TEST"):
        feats[part], raws[part], labels[part] = [], [], []
        for chans, label in read_ts(os.path.join(folder, name, f"{name}_{part}.ts")):
            channels = len(chans)
            if len({len(c) for c in chans}) == 1 and len(chans[0]) >= 16:  # channels of a case share a length
                acf, cyc, flat, low, bands = series_measures(np.stack(chans))
            else:  # shorter than 16 samples or unequal channels: per channel, NaN where too short
                m = [series_measures(c[None]) if len(c) >= 16 else
                     ([np.nan], [np.nan], [np.nan], [np.nan], np.full((1, BANDS), np.nan)) for c in chans]
                acf, cyc, flat, low = (np.concatenate([np.asarray(x[k], float) for x in m]) for k in range(4))
                bands = np.concatenate([x[4] for x in m])
            feats[part].append(bands.ravel())
            raws[part].append(np.concatenate(chans))
            labels[part].append(label)
            if part == "TRAIN":
                per_series += list(zip(acf, cyc, flat, low))
                lengths += [len(c) for c in chans]
    s = np.array(per_series, dtype=float)
    out.update(n_train=len(labels["TRAIN"]), n_test=len(labels["TEST"]), channels=channels,
               length_min=min(lengths), length_max=max(lengths), classes=len(set(labels["TRAIN"])),
               acf_peak=np.nanmedian(s[:, 0]), periodic_frac=np.nanmean(s[:, 0] >= 0.5),
               cycles=np.nanmedian(s[s[:, 0] >= 0.5, 1]) if (s[:, 0] >= 0.5).any() else np.nan,
               flatness=np.nanmedian(s[:, 2]), low_share=np.nanmedian(s[:, 3]))
    Ftr, Fte = np.nan_to_num(np.stack(feats["TRAIN"])), np.nan_to_num(np.stack(feats["TEST"]))
    out["spec_acc"] = nearest_centroid(Ftr, labels["TRAIN"], Fte, labels["TEST"])
    sizes = {len(r) for p in raws for r in raws[p]}
    out["raw_acc"] = (nearest_centroid(np.stack(raws["TRAIN"]), labels["TRAIN"], np.stack(raws["TEST"]), labels["TEST"])
                      if len(sizes) == 1 else np.nan)
    top = max(set(labels["TRAIN"]), key=labels["TRAIN"].count)
    out["majority"] = float(np.mean(np.array(labels["TEST"]) == top))
    return out


if __name__ == "__main__":
    raw, out_csv, only = sys.argv[1], sys.argv[2], set(sys.argv[3:])
    done = set()
    if os.path.exists(out_csv):
        with open(out_csv) as f:
            done = {r["dataset"] for r in csv.DictReader(f)}
    for archive, sub in (("UCR", "ucr_archive/Univariate_ts"), ("UEA", "uea_archive/Multivariate_ts")):
        folder = os.path.join(raw, sub)
        for name in sorted(os.listdir(folder)):
            if name in done or (only and name not in only):
                continue
            row = screen(archive, folder, name)
            new = not os.path.exists(out_csv)
            with open(out_csv, "a", newline="") as f:
                w = csv.DictWriter(f, FIELDS)
                if new:
                    w.writeheader()
                w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
            print(f"{archive} {name}: acf {row['acf_peak']:.2f}, periodic {row['periodic_frac']:.2f}, "
                  f"spec_acc {row['spec_acc']:.2f}, raw_acc {row['raw_acc']:.2f}", flush=True)
