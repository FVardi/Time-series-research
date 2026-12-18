"""Sine wave and its Fourier transform (one-sided amplitude spectrum).

Sampling: the Nyquist rate for a sine of frequency f is 2*f. We sample at
fs = 20*f, i.e. 10x the Nyquist rate (well above the asked-for "more than
double"), so the sine is far below the Nyquist frequency fs/2.

Resolution: the FFT bin spacing is df = fs / N = 1 / T, so it is set only by
the signal duration T. T = 10 s gives df = 0.1 Hz.
"""

import matplotlib.pyplot as plt
import numpy as np

# --- signal settings -------------------------------------------------------
f_sine = 50.0  # sine frequency [Hz]
amplitude = 1.0  # sine amplitude
fs = 20 * f_sine  # sampling frequency [Hz] = 1000 Hz (10x the Nyquist rate 2*f)
duration = 10.0  # signal length [s] -> frequency resolution 1/duration = 0.1 Hz

# --- generate the sine -----------------------------------------------------
n = int(fs * duration)  # number of samples
t = np.arange(n) / fs  # time axis [s]
x = amplitude * np.sin(2 * np.pi * f_sine * t)

# --- Fourier transform -----------------------------------------------------
# rfft: FFT of a real signal, positive frequencies 0 ... fs/2 only.
X = np.fft.rfft(x)
freqs = np.fft.rfftfreq(n, d=1 / fs)  # bin frequencies [Hz]

# Amplitude spectrum: divide by n, double all bins except DC (and the Nyquist
# bin for even n) to account for the discarded negative frequencies.
amp = np.abs(X) / n
amp[1:] *= 2
if n % 2 == 0:
    amp[-1] /= 2

df = freqs[1] - freqs[0]
print(f"fs = {fs:.0f} Hz, Nyquist frequency = {fs / 2:.0f} Hz, N = {n} samples")
print(f"frequency resolution df = {df:.3f} Hz")
print(f"peak at {freqs[np.argmax(amp)]:.3f} Hz, amplitude {amp.max():.3f}")

# --- plot ------------------------------------------------------------------
fig, (ax_t, ax_f) = plt.subplots(2, 1, figsize=(9, 6))

ax_t.plot(t, x, marker=".", markersize=3)
ax_t.set_xlim(0, 5 / f_sine)  # show the first 5 periods only
ax_t.set_xlabel("time [s]")
ax_t.set_ylabel("x(t)")
ax_t.set_title(f"{f_sine:.0f} Hz sine, fs = {fs:.0f} Hz")

ax_f.plot(freqs, amp)
ax_f.set_xlabel("frequency [Hz]")
ax_f.set_ylabel("amplitude")
ax_f.set_title(f"One-sided amplitude spectrum, df = {df:.2f} Hz")

fig.tight_layout()
plt.show()
