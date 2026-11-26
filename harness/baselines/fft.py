"""Baseline: the |FFT| magnitude spectrum as features (D75, D76 item 2).

One-sided spectrum (numpy.fft.rfft: bins 0 ... N/2), linear magnitude, per channel.
Nothing is fitted. Same interface as the other methods (D77).
(D46's two-sided spectrum for FD-B is in studies/tfc_reproduction/probe_spectrum.py and stays as recorded.)
"""

import numpy as np

CHUNK = 1024  # series per FFT call when encoding; does not change the values


def pretrain(X, s, device):
    """Nothing to fit. Returns (model, loss log) like the other methods."""
    return None, []


def save(model, path):
    """Nothing to save."""


def encode(model, X):
    """(series, time, channels) -> (series, channels * (time // 2 + 1)): |rfft| per channel, channels one after the other."""
    # in chunks of series, so the complex spectrum of a large set is never held at once (D283: Speech Commands ran out
    # of memory); each series' transform is computed on its own, so the values are the same
    out = np.empty((len(X), X.shape[2] * (X.shape[1] // 2 + 1)))
    for i in range(0, len(X), CHUNK):
        spectrum = np.abs(np.fft.rfft(X[i:i + CHUNK], axis=1))  # (series, bins, channels)
        out[i:i + CHUNK] = spectrum.transpose(0, 2, 1).reshape(len(spectrum), -1)
    return out
