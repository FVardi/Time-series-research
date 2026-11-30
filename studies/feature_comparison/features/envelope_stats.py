"""The 14 statistics of the MSSP code, on the squared envelope of the window.

Squared envelope as the envelope baseline (harness/baselines/envelope.py, D161): |x + i H(x)|^2 over the whole
band, no band-pass filter. Applying the statistics to it is our own choice. The mean is removed first, because
the squared envelope is positive: without this the frequency statistics would be dominated by the DC bin.
"""

import numpy as np
from scipy.signal import hilbert

from harness.baselines.mssp_features import extract_features


def compute(x, fs):
    """x: one window (time,). Returns {feature name: value}."""
    squared_envelope = np.abs(hilbert(x)) ** 2
    return extract_features(squared_envelope - squared_envelope.mean(), fs)
