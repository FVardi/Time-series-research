"""The 14 statistics of the MSSP code (D49, D54), on the window as it is."""

from harness.baselines.mssp_features import extract_features


def compute(x, fs):
    """x: one window (time,). Returns {feature name: value}."""
    return extract_features(x, fs)
