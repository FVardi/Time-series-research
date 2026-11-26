"""Data-driven bands (data_bands.py) for every dataset in configs/datasets/, from its training windows.

The windows are built as the runs build them (harness.windows.prepare, or the official split for FordA), with
per-window standardisation where the dataset uses it (XJTU-SY, D232); the per-channel standardisation of the other
datasets is one scale and offset per channel and does not change the shape of the spectrum (DC is left out).
Paderborn: combination 0 (D220). No labels are used.

    uv run python studies/spectral_probe/find_bands.py              # all datasets
    uv run python studies/spectral_probe/find_bands.py cwru hust    # only these

Writes results/data_bands.csv (one row per dataset, channel and band; rewritten rows for the datasets run) and
results/data_bands/<dataset>.png (one panel per channel).
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_bands import DEFAULTS, find_bands, plot_bands, pooled_power
from harness import protocols, windows
from harness.data import canonical
from harness.runs import load_config

SKIP = {"herning": "band features, not signal windows (D165); out of the benchmark (D276)",
        "xjtu_sy_stage": "same windows as xjtu_sy"}
OUT = "studies/spectral_probe/results"


def datasets():
    """Names of the dataset configs this script (and band_spectra.ipynb) can use."""
    names = sorted(f[:-5] for f in os.listdir("configs/datasets") if f.endswith(".yaml"))
    return [n for n in names if n not in SKIP]


def dataset_windows(name, split="train", combination=0):
    """Windows (n, length, channels) of one part of a dataset config, as the runs build them, with the label of
    each window, the channel names and the sample rate (None if unknown). Per-window standardisation where the
    dataset uses it (XJTU-SY, D232); otherwise raw values (the per-channel standardisation does not change the
    shape of the spectrum). Paderborn: the given combination of Lessmeier et al. (D220)."""
    cfg = load_config(f"configs/datasets/{name}.yaml")
    meta = canonical.load_metadata(cfg["data_root"], cfg["dataset"])
    if "split" not in cfg:  # whole captures with an official split (FordA), as load_split() in scripts/pretrain.py
        caps = meta["captures"][meta["captures"].official_split == split]
        X = canonical.load_captures(cfg["data_root"], cfg["dataset"], cfg["run_id"], caps.capture_id, cfg["channels"])
        return X, caps.label.to_numpy(), cfg["channels"], None
    if "protocol" in cfg["split"]:
        cfg["split"] = protocols.PROTOCOLS[cfg["split"]["protocol"]](combination)
    X, table = windows.prepare(cfg, meta)[split]
    if cfg["windows"].get("standardise") == "per_window":  # D232: changes the weight of each window in the mean
        X = windows.standardise_per_window(X)
    rate = cfg["windows"]["sample_rate_hz"]
    return X, table.label.to_numpy(), cfg["channels"], (None if rate == "as_recorded" else float(rate))


def save(rows):
    """Write the band rows to results/data_bands.csv, keeping the rows of the other datasets."""
    cols = ["dataset", "channel", "band", "peak", "start", "end", "width_bins", "power_share", "fallback", "n_peaks",
            "windows", "length", "rate_hz", "unit"]
    new = pd.concat(rows, ignore_index=True)
    path = f"{OUT}/data_bands.csv"
    if os.path.exists(path):
        old = pd.read_csv(path)
        new = pd.concat([old[~old.dataset.isin(new.dataset)], new], ignore_index=True)
    new[cols].sort_values(["dataset", "channel", "band"]).to_csv(path, index=False)


def main(names):
    os.makedirs(f"{OUT}/data_bands", exist_ok=True)
    for name in names:
        rows = []
        if name in SKIP:
            print(f"{name}: skipped ({SKIP[name]})")
            continue
        X, _, channels, rate = dataset_windows(name)  # training windows, labels not used
        n, length = X.shape[0], X.shape[1]
        bin_width = rate / length if rate else 1 / length  # Hz, or cycles per sample
        unit = "Hz" if rate else "cycles per sample"
        P = pooled_power(X)  # (bins, channels)
        del X
        fig, axes = plt.subplots(len(channels), 1, figsize=(14, 3.2 * len(channels)), squeeze=False)
        for c, ch in enumerate(channels):
            r = find_bands(P[:, c], bin_width, rate is not None)
            plot_bands(axes[c, 0], r, unit, f"{name}, {ch}")
            t = r["table"].assign(dataset=name, channel=ch, band=lambda d: d.index, fallback=r["fallback"],
                                  n_peaks=len(r["peaks"]), windows=n, length=length, rate_hz=rate, unit=unit)
            rows.append(t)
            print(f"{name} {ch}: {len(r['peaks'])} peaks, {len(t)} bands"
                  f"{' (fallback)' if r['fallback'] else ''}, {t.power_share.sum():.0%} of the power")
        axes[0, 0].legend(fontsize=7, loc="upper right")
        fig.tight_layout()
        fig.savefig(f"{OUT}/data_bands/{name}.png", dpi=90)
        plt.close(fig)
        save(rows)  # after every dataset, so a slow or failing one does not lose the others
    print(f"settings: {DEFAULTS}\nwritten: {OUT}/data_bands.csv, {OUT}/data_bands/")


if __name__ == "__main__":
    plt.switch_backend("Agg")  # files only, no windows
    main(sys.argv[1:] or datasets())
