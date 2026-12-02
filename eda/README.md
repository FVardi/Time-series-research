# eda/ — examining datasets (D68)

Code for looking at datasets that is **not** part of the pipeline for testing and
comparing methods: exploratory notebooks, one-off checks and diagnostics.
One folder per dataset (`eda/herning/`, …).

Rules
- Import only the harness's public functions; nothing outside `eda/` imports from here.
- Results that must be kept (because a decision or a report entry refers to them) are
  written to a run folder under `runs/`, as everywhere else.
- Notebooks are committed with outputs cleared (VS Code: "Clear All Outputs";
  Jupyter: Edit → Clear Outputs of All Cells).

Environment: notebook tools are in the uv group `eda`, which a plain `uv sync` installs too
(`default-groups` in `pyproject.toml`).

Per dataset folder (one for every converted dataset, plus `jim-tec/`):
- `<dataset>_eda.ipynb` — EDA notebook; starts by loading the canonical tables and one signal.
  Herning and Jim-Tec keep their existing notebooks (below) instead.

Contents
- `herning/herning_eda.ipynb` — interactive examination of the Herning source file
  (structure, run schedule, raw sweeps, spectra, envelopes, SP channel, statistics
  over the run, downsampling).
- `herning/envelope_model.ipynb` — check of the multiplicative envelope model per band (D60/D61 bands, 20 kHz block
  energies): variance and distribution of the log band energy against a stationary-Gaussian null, and shared intensity
  across bands (correlation, eigenvalues), with two references (VFD on / off, bearing not rotating); burst rate over
  the whole run against κ within rpm levels; scale scan of the block length (how much intensity variation survives
  averaging); same-shape test of the multiplicative model (loud vs quiet in-band spectra), also at finer band widths
  (sub-bands); burst durations and intervals (sizing the feature windows).
- `herning/envelope_coherence.ipynb` — one campaign run: Hilbert envelopes of four sweeps (low/high speed and
  temperature) and the AE-UL envelope cross-correlation by speed and temperature (D310, D313).
- `herning/check_bands.py` — D52 band check (moved from `scripts/`).
- `herning/spectra_herning.py` — average spectra per operating point (moved from `scripts/`).
- `herning/check_vfd_lines.py` — frequency-converter line comb test, QUESTIONS.md Q3 (moved from `scripts/`).
  The three scripts are run from the repo root, e.g.
  `uv run python eda/herning/check_bands.py eda/herning/configs/band_check_herning.yaml`.
- `cwru/check_normal_fs.py` — sampling rate of the CWRU normal files (48 kHz, not 12 kHz; D126, D136).
- `cwru/check_crosstalk.py` — does a fault at one end show in the other end's channel? (it does; D125).
- `cwru/check_resampling.py` — 48 kHz recordings resampled to 12 kHz against 12 kHz recordings of the same
  bearings: band-edge difference recognisable on unseen bearings (D168).
  The three are run from the repo root with their configs, e.g.
  `uv run python eda/cwru/check_resampling.py eda/cwru/configs/resampling_cwru.yaml`.
- `jim-tec/butter_cannon_eda.ipynb` — interactive examination of the Jim-Tec / Arla butter cannon CSV logs
  (file table, one file up close, block statistics over all files, RPM, spectra per operating point,
  spectrogram, envelope spectrum placeholder, open questions).
- `ucr_uea/` — screening of the UCR and UEA archives for periodic structure and spectral class information (`spectral_screen.py`, results in `spectral_screen.csv`, findings in its README; 2026-11-19).
