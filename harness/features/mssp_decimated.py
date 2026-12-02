"""The MSSP statistics per octave band over whole sweeps, after decimation by 4 (D316).

For the Herning lubricant campaign (5 MHz). Per channel:
  1. decimate by 4 to 1.25 MHz with scipy.signal.decimate and its defaults: an order-8 Chebyshev type I
     anti-aliasing filter (passband to 0.8 x the new Nyquist frequency, 500 kHz), applied forwards and
     backwards (zero phase), then every 4th sample;
  2. as mssp_stats (D181): the broadband set, then each octave band, each filtered on the whole sweep
     (order-5 zero-phase Butterworth, the MSSP code's bandpass_filter; D50), and the 14 MSSP statistics
     (D49) computed over the whole sweep.
Bands (D316): octaves halving down from the top. AE 31.25-500 kHz (4 bands); UL 0.625-20 kHz (5 bands;
UL is heterodyned and has little energy above 20 kHz). Broadband set as D50/D181: AE over the range of
its bands, UL from 0 Hz (a low-pass) to the top of its bands.
Output per sweep: one window of 14 x (1 + bands) statistics per channel, channels one after the other:
(series, 1, 154) for AE and UL. Stored once by scripts/derive_features.py.
"""

import numpy as np
from scipy.signal import decimate

from harness.baselines.mssp_features import FEATURE_NAMES, bandpass_filter, extract_features

FACTOR = 4  # 5 MHz -> 1.25 MHz (D316)


def octaves(top, n):
    """n octave bands (f_lo, f_hi) in Hz, halving down from top; lowest band first."""
    return [(top / 2 ** (k + 1), top / 2 ** k) for k in reversed(range(n))]


BANDS = {"AE": octaves(500e3, 4), "UL": octaves(20e3, 5)}  # D316
BROADBAND = {"AE": (BANDS["AE"][0][0], BANDS["AE"][-1][1]), "UL": (0.0, BANDS["UL"][-1][1])}  # as D50/D181


def bands_of(ch):
    """The broadband set, then the octave bands, of one channel, as (f_lo, f_hi) in Hz."""
    return [BROADBAND[ch]] + BANDS[ch]


def compute(X, channels, fs):
    """Sweeps (series, samples, channels) at fs -> statistics (series, 1, sum over channels of 14 x (1 + bands))."""
    fs_d = fs / FACTOR
    rows = []
    for s in X:
        row = []
        for c, ch in enumerate(channels):
            x = decimate(s[:, c], FACTOR)  # scipy defaults: order-8 Chebyshev I, zero_phase=True
            for f_lo, f_hi in bands_of(ch):
                stats = extract_features(bandpass_filter(x, fs_d, f_lo, f_hi), fs_d)
                row += [stats[name] for name in FEATURE_NAMES]
        rows.append(row)
    return np.array(rows)[:, None, :]


def settings(channels, fs):
    """What a stored file must match: everything that determines the statistics."""
    return {"channels": list(channels), "fs": float(fs), "features": FEATURE_NAMES, "window": "whole sweep",
            "decimation": {"factor": FACTOR, "filter": "scipy.signal.decimate defaults (order-8 Chebyshev I, zero phase)"},
            "bands_hz": {ch: [list(b) for b in bands_of(ch)] for ch in channels},
            "filter": "order-5 zero-phase Butterworth per band on the whole decimated capture (mssp_features.bandpass_filter)"}


def names(channels):
    """Names of the output channels, e.g. 'AE broadband 31.2-500 kHz rms', 'UL 0.625-1.25 kHz kurtosis'."""
    out = []
    for ch in channels:
        for i, (lo, hi) in enumerate(bands_of(ch)):
            label = f"{ch} {'broadband ' if i == 0 else ''}{lo / 1e3:.3g}-{hi / 1e3:.3g} kHz"
            out += [f"{label} {name}" for name in FEATURE_NAMES]
    return out
