# UCR / UEA subset (periodic physical series; physical sensor recordings, D299)

**Source:** UCR (univariate, 2018) and UEA (multivariate, 2018) classification archives, .ts files from the
aeon-toolkit mirror on timeseriesclassification.com (`Univariate2018_ts`, `Multivariate2018_ts`), raw files in
`C:/Users/au808956/Documents/Data/raw/ucr_archive/Univariate_ts/` and `C:/Users/au808956/Documents/Data/raw/uea_archive/Multivariate_ts/` (downloaded 2026-11-18).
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

Added by D299 (physical sensor recordings, the user's rule in `eda/ucr_uea/physical_select.py`; one dataset per set of
recordings; the very short PenDigits and ItalyPowerDemand and the very large FaceDetection, MotorImagery and
EigenWorms left out; DodgerLoopWeekend left out for missing values). Type and reasons per dataset:
`eda/ucr_uea/physical_candidates.csv`.

| dataset | train / test | classes | length | channels | label budgets |
|---|---|---|---|---|---|
| `ucr_computers` | 250 / 250 | 2 | 720 | 1 | 10 / 100 % |
| `ucr_electricdevices` | 8,926 / 7,711 | 7 | 96 | 1 | 1 / 10 / 100 % |
| `ucr_freezerregulartrain` | 150 / 2,850 | 2 | 300 of 301 (D299) | 1 | 10 / 100 % |
| `ucr_housetwenty` | 40 / 119 | 2 | 2,000 | 1 | 100 % |
| `ucr_largekitchenappliances` | 375 / 375 | 3 | 720 | 1 | 10 / 100 % |
| `ucr_powercons` | 180 / 180 | 2 | 144 | 1 | 10 / 100 % |
| `ucr_screentype` | 375 / 375 | 3 | 720 | 1 | 10 / 100 % |
| `ucr_smallkitchenappliances` | 375 / 375 | 3 | 720 | 1 | 10 / 100 % |
| `uea_atrialfibrillation` | 15 / 15 | 3 | 640 | 2 | 100 % |
| `ucr_cincecgtorso` | 40 / 1,380 | 4 | 1,638 of 1,639 (D299) | 1 | 100 % |
| `ucr_ecg200` | 100 / 100 | 2 | 96 | 1 | 100 % |
| `ucr_ecgfivedays` | 23 / 861 | 2 | 136 | 1 | 100 % |
| `ucr_noninvasivefetalecgthorax1` | 1,800 / 1,965 | 42 | 750 | 1 | 100 % |
| `ucr_twoleadecg` | 23 / 1,139 | 2 | 82 | 1 | 100 % |
| `uea_fingermovements` | 316 / 100 | 2 | 50 | 28 | 10 / 100 % |
| `uea_handmovementdirection` | 160 / 74 | 4 | 400 | 10 | 100 % |
| `uea_selfregulationscp1` | 268 / 293 | 2 | 896 | 6 | 10 / 100 % |
| `uea_selfregulationscp2` | 200 / 180 | 2 | 1,152 | 7 | 10 / 100 % |
| `ucr_eoghorizontalsignal` | 362 / 362 | 12 | 1,250 | 1 | 100 % |
| `ucr_insectepgregulartrain` | 62 / 249 | 3 | 600 of 601 (D299) | 1 | 100 % |
| `uea_cricket` | 108 / 72 | 12 | 1,196 of 1,197 (D299) | 6 | 100 % |
| `uea_ering` | 30 / 270 | 6 | 64 of 65 (D299) | 4 | 100 % |
| `ucr_gunpoint` | 50 / 150 | 2 | 150 | 1 | 100 % |
| `ucr_gunpointagespan` | 135 / 316 | 2 | 150 | 1 | 10 / 100 % |
| `uea_libras` | 180 / 180 | 15 | 44 of 45 (D299) | 2 | 100 % |
| `uea_natops` | 180 / 180 | 6 | 50 of 51 (D299) | 24 | 100 % |
| `uea_racketsports` | 151 / 152 | 4 | 30 | 6 | 100 % |
| `uea_articularywordrecognition` | 275 / 300 | 25 | 144 | 9 | 100 % |
| `ucr_haptics` | 155 / 308 | 5 | 1,092 | 1 | 100 % |
| `ucr_inlineskate` | 100 / 550 | 7 | 1,882 | 1 | 100 % |
| `ucr_toesegmentation1` | 40 / 228 | 2 | 276 of 277 (D299) | 1 | 100 % |
| `ucr_toesegmentation2` | 36 / 130 | 2 | 342 of 343 (D299) | 1 | 100 % |
| `ucr_worms` | 181 / 77 | 5 | 900 | 1 | 100 % |
| `ucr_earthquakes` | 322 / 139 | 2 | 512 | 1 | 10 / 100 % |
| `ucr_lightning2` | 60 / 61 | 2 | 636 of 637 (D299) | 1 | 100 % |
| `ucr_lightning7` | 70 / 73 | 7 | 318 of 319 (D299) | 1 | 100 % |
| `ucr_motestrain` | 20 / 1,252 | 2 | 84 | 1 | 100 % |
| `ucr_sonyaiborobotsurface1` | 20 / 601 | 2 | 70 | 1 | 100 % |
| `ucr_sonyaiborobotsurface2` | 27 / 953 | 2 | 64 of 65 (D299) | 1 | 100 % |
| `ucr_starlightcurves` | 1,000 / 8,236 | 3 | 1,024 | 1 | 10 / 100 % |
| `ucr_trace` | 100 / 100 | 4 | 274 of 275 (D299) | 1 | 100 % |
| `ucr_wafer` | 1,000 / 6,164 | 2 | 152 | 1 | 10 / 100 % |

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

History: D275, D276, D277, D278, D299.
