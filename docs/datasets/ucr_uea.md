# UCR / UEA subset (periodic physical series)

**Source:** UCR (univariate, 2018) and UEA (multivariate, 2018) classification archives, .ts files from the
aeon-toolkit mirror on timeseriesclassification.com (`Univariate2018_ts`, `Multivariate2018_ts`), raw files in
`data/raw/ucr_archive/Univariate_ts/` and `data/raw/uea_archive/Multivariate_ts/` (downloaded 2026-11-18).
Converted as distributed (D275): one dataset and run per archive dataset, named `<archive>_<name>` in lower case
(`ucr_fordb`, `uea_epilepsy`, ...); one capture per series at its own length; class label (the file's string) and
official split as columns; floats as in the files; the file's description and header kept in the run's `extras`.
Channels `x` (UCR) or `dim0`, `dim1`, ... (UEA). The archives give no sampling rate (stored as NaN). Status
`final`. Reader `harness/data/ucr_uea.py`, script `scripts/convert_ucr_uea.py`. FordA keeps its own reader and
card (D27). **Config parts:** `configs/datasets/<dataset>.yaml`.
**Role:** benchmark datasets outside condition monitoring with periodic structure and spectral class
information; plain classification (D275). Chosen from the screening in `eda/ucr_uea/README.md`.

| dataset | series | train / test | classes | length | channels | label budgets |
|---|---|---|---|---|---|---|
| `ucr_fordb` | engine noise; test data under noisy conditions | 3,636 / 810 | 2 | 500 | 1 | 1 / 10 / 100 % |
| `ucr_acsf1` | appliance power consumption | 100 / 100 | 10 | 1,460 | 1 | 100 % |
| `ucr_refrigerationdevices` | household power use, 24 h of 2-min readings | 375 / 375 | 3 | 720 | 1 | 10 / 100 % |
| `ucr_phoneme` | speech audio segments | 214 / 1,896 | 39 | 1,024 | 1 | 100 % |
| `uea_epilepsy` | wrist accelerometer, 16 Hz | 137 / 138 | 4 | 206 | 3 | 100 % |
| `uea_basicmotions` | watch accelerometer + gyroscope, 10 Hz | 40 / 40 | 4 | 100 | 6 | 100 % |
| `uea_uwavegesturelibrary` | accelerometer x, y, z, 8 gestures (D276) | 120 / 320 | 8 | 314 of 315 (D278) | 3 | 100 % |

Rates and descriptions as in each archive file's description. Also converted, no configs: parked (user, 2026-11-20):
`ucr_pigartpressure`, `ucr_pigcvp` (52 classes, 2 training series per class) and `ucr_shakegesturewiimotez`
(lengths 40–385).

## Current split and task (D275)
- Official train/test files; pretraining = training series (P6). Labels `official_label`: the class as
  distributed, no group.
- Inputs: one window per series, the whole series (UWaveGestureLibrary: the first 314 of 315 samples, so that
  TF-C and TF-JEPA run, both need an even length; D278); `windows.sample_rate_hz: as_recorded` (no resampling, D275).
  Standardised per channel with the training series' statistics (P7), on top of any normalisation the archive
  applied; unlike FordA, which is used as distributed (D27).
- Probes `logreg` and `floor` (P15). Label budgets only where the probe can run (as D178): a budget is dropped when
  it gives fewer labels than classes or fewer than 5 labels in every class (then the 5-fold CV cannot run).
  `logreg` folds plain stratified (`cv_groups: false`): the archives give no subject or recording (UEA Epilepsy
  is split by participant, but the IDs were removed).

## Standard choices
- Trained (D276): TS2Vec, TS-TCC, TF-C (positives), TF-JEPA, FEI (to add), |FFT|, MiniRocket. Configs of the other
  methods (D275) are kept, not run.
- Shape values from the encoder formulas (checked by the adapters): TS-TCC `features_len` FordB 65, ACSF1 185,
  RefrigerationDevices 92, Phoneme 130, Epilepsy 28, BasicMotions 15, UWaveGestureLibrary 41. TF-JEPA: official
  one-token model, width = series length (D276).
- On sets smaller than a batch (BasicMotions, ACSF1, UWaveGestureLibrary) TS-TCC, TF-C and TF-JEPA train on one
  batch of all series per epoch (D277).
- Kept, not run: SimMTM `CNNoutput_channel` 23, 63, 32, 45, 11, 6; PatchTST patches of 12 (D158); TS-JEPA epochs
  min(5,000, round(565,000 / batches per epoch)) (D256): FordB 4,956, the others 5,000; FreRA (projector
  d = 128 × TS-TCC length, at most 23,680 on ACSF1).

## Notes
- Phoneme has 1 to 24 training series per class; at 100 % the CV warns that some classes have fewer members
  than folds.
- ACSF1 is periodic at a period of 4 samples (screening, `eda/ucr_uea/`).

History: D275, D276, D277, D278.
