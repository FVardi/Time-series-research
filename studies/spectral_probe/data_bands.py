"""Data-driven bands from the pooled power spectrum of a dataset's windows (no labels used; D302).

Used by band_spectra.ipynb (one dataset, to look at) and find_bands.py (all datasets). The rule, per channel:
1. Occupied bandwidth: the frequency range holding ENERGY_PCT % of the power, (100 - pct) / 2 % cut at each end
   (ITU-R SM.328's 99 % occupied bandwidth), on the raw pooled spectrum.
2. Peaks: scipy.signal.find_peaks on the whole smoothed pooled spectrum in dB (moving average of the power,
   Daniell smoothing, so a comb of narrow lines counts as one hump), with prominence >= prominence_db and width
   >= the minimum width, the width measured rel_height x prominence below the top; peaks whose top lies inside
   the occupied range are kept.
3. Bands: centred on each peak; half width = half the peak's width, but at most the distance to the midpoint
   with the neighbouring peak or to the edge of the occupied range (bands never overlap and stay centred).
4. Fallback: fewer than min_peaks peaks -> n_fallback equal-width bands over the occupied range.
Band energies (power_share) come from the raw spectrum; smoothing only places the bands.
"""
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

DEFAULTS = {
    "energy_pct": 99.0,         # occupied bandwidth (ITU-R SM.328: 99 %)
    "prominence_db": 6.0,       # least peak prominence, dB (user's choice)
    "min_peak_width_hz": 120.0,  # least peak width, Hz (user's choice)
    "min_peak_width_bins": 10,  # the same where no sample rate is known, e.g. FordA, UCR/UEA (user's choice)
    "rel_height": 0.75,         # where the width is measured, fraction of the prominence below the top (user's choice;
                                # scipy's default 0.5 measures spikes on top of humps, 0.75 the humps); also sets band width
    "smooth_hz": 120.0,         # moving average of the power before peak finding, Hz (own choice = min peak width)
    "smooth_bins": 10,          # the same where no sample rate is known (own choice = min_peak_width_bins)
    "min_peaks": 3,             # fewer peaks: equal-width fallback bands (user's choice)
    "n_fallback": 3,            # number of fallback bands (user's choice)
}


def pooled_power(X, chunk=256):
    """Mean power per FFT bin over all windows, DC bin left out: X (windows, length, channels) -> (bins, channels)."""
    total = 0.0
    for i in range(0, len(X), chunk):
        total = total + (np.abs(np.fft.rfft(np.asarray(X[i:i + chunk], dtype=np.float64), axis=1))[:, 1:] ** 2).sum(0)
    return total / len(X)


def occupied_range(power, pct):
    """Bin indices (lo, hi) of the range holding pct % of the power; (100 - pct) / 2 % cut at each end."""
    cum = np.cumsum(power) / power.sum()
    cut = (100 - pct) / 200
    return int(np.searchsorted(cum, cut)), int(np.searchsorted(cum, 1 - cut))


def peak_bands(db, lo, hi, min_width_bins, prominence_db, rel_height):
    """Peaks of the dB spectrum whose top lies inside bins lo..hi, and a band centred on each.
    Peaks are found on the whole spectrum, so their prominence and width do not depend on where the occupied
    range is cut. Returns (peak bin, band start, band end) as bin indices (start/end fractional)."""
    peaks, props = find_peaks(db, prominence=prominence_db, width=min_width_bins, rel_height=rel_height)
    keep = (peaks >= lo) & (peaks <= hi)  # top inside the occupied range
    peaks, half = peaks[keep], props["widths"][keep] / 2  # half the peak width (at rel_height), in bins
    if len(peaks) == 0:
        return np.array([], int), np.array([]), np.array([])
    # stay centred: no further than the midpoint to the neighbouring peak or the edge of the occupied range
    gaps = np.diff(peaks) / 2
    to_prev = np.r_[peaks[0] - lo, gaps]  # first peak: distance to the range start
    to_next = np.r_[gaps, hi - peaks[-1]]  # last peak: distance to the range end
    half = np.minimum(half, np.minimum(to_prev, to_next))
    return peaks, peaks - half, peaks + half


def find_bands(pooled, bin_width, rate_known, s=DEFAULTS):
    """Bands of one channel's pooled spectrum (bins 1.. of the rfft; bin k at (k + 1) * bin_width).
    bin_width in Hz if rate_known, else in cycles per sample. Returns a dict with the band table and what the
    plot needs (dB spectra, occupied range, peaks, fallback flag)."""
    at = lambda j: (np.asarray(j, dtype=float) + 1) * bin_width  # frequency at a (fractional) bin index
    min_width = s["min_peak_width_hz"] / bin_width if rate_known else s["min_peak_width_bins"]
    smooth = max(1, round(s["smooth_hz"] / bin_width if rate_known else s["smooth_bins"]))
    db = 10 * np.log10(pooled)
    db_smooth = 10 * np.log10(uniform_filter1d(pooled, smooth, mode="nearest"))  # only to place the bands
    lo, hi = occupied_range(pooled, s["energy_pct"])
    peaks, b_lo, b_hi = peak_bands(db_smooth, lo, hi, min_width, s["prominence_db"], s["rel_height"])
    fallback = len(peaks) < s["min_peaks"]
    if fallback:  # too few peaks: equal-width bands over the occupied range
        e = np.linspace(lo, hi + 1, s["n_fallback"] + 1)  # bins lo..hi, the last one included
        b_lo, b_hi = e[:-1], e[1:]
    share = lambda a, b: pooled[int(np.ceil(a)):int(np.ceil(b))].sum() / pooled.sum()  # bins a <= j < b
    table = pd.DataFrame({
        "peak": np.full(len(b_lo), np.nan) if fallback else at(peaks),  # no peak for fallback bands
        "start": at(b_lo), "end": at(b_hi), "width_bins": b_hi - b_lo,
        "power_share": [share(a, b) for a, b in zip(b_lo, b_hi)],  # share of the total power inside the band
    })
    return {"table": table, "db": db, "db_smooth": db_smooth, "lo": lo, "hi": hi, "peaks": peaks,
            "fallback": fallback, "smooth_bins": smooth, "freq": at(np.arange(len(pooled))), "at": at}


def plot_bands(ax, r, unit, title):
    """Raw and smoothed pooled spectrum, occupied range, peaks and bands of one find_bands() result."""
    x, at = r["freq"], r["at"]
    ax.plot(x, r["db"], color="black", lw=0.6, alpha=0.5, label="raw")
    ax.plot(x, r["db_smooth"], color="black", lw=1.2, label=f"smoothed ({r['smooth_bins']} bins)")
    ax.axvspan(0, at(r["lo"]), color="grey", alpha=0.25, lw=0)
    ax.axvspan(at(r["hi"]), x[-1], color="grey", alpha=0.25, lw=0, label="outside occupied bandwidth")
    for i, b in r["table"].iterrows():
        ax.axvspan(b.start, b.end, color=f"C{i % 10}", alpha=0.3, lw=0)
        ax.text((b.start + b.end) / 2, 1.01, str(i), transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=7)
    ax.plot(at(r["peaks"]), r["db_smooth"][r["peaks"]], "v", color="red", ms=4, label="peaks")
    kind = f"{len(r['peaks'])} peaks: {len(r['table'])} equal-width bands" if r["fallback"] else f"{len(r['peaks'])} peak bands"
    ax.set(xlim=(0, x[-1]), xlabel=f"frequency ({unit})", ylabel="mean power (dB)")
    ax.set_title(f"{title}: {kind}, {r['table'].power_share.sum():.0%} of the power", fontsize=9, pad=12)
