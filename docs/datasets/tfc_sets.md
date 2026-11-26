# TF-C datasets: SleepEEG, Epilepsy, HAR, Gesture, ECG, EMG

**Source:** TF-C authors' figshare articles (Zhang et al., 2022; github.com/mims-harvard/TFC-pretraining):
SleepEEG 19930178, Epilepsy 19930199 (version 2, the January 2023 re-split), HAR 19930244, Gesture 19930247,
ECG 19930253, EMG 19930250; raw files in `C:/Users/au808956/Documents/Data/raw/tfc_<name>/` (downloaded 2026-11-18). Converted as
distributed, as FD-A/FD-B (D39): dataset `tfc_sets`, one run per set, one capture per window, class label
and official split (`train`/`val`/`test`) as columns, values stored as they are (floats, scale 1, offset 0,
units unknown). Status `final`. Reader `harness/data/tfc_sets.py`, script `scripts/convert_tfc_sets.py` (D272).
**Role:** benchmark datasets where the compared SSL methods report results (D272); SleepEEG and Epilepsy used as
plain classification, without transfer (D276). ECG dropped: its training labels do not belong to its signals (D298,
below); replaced by the challenge's own recordings, `docs/datasets/cinc2017.md`. FD-A/FD-B stay dataset `fd` (D39, D70).
**Config parts:** `configs/datasets/tfc_sleepeeg.yaml`, `tfc_epilepsy.yaml`, `tfc_ecg.yaml`.

| run | windows train / val / test | channels × length | classes | rate in the README |
|---|---|---|---|---|
| sleepeeg | 371,055 / 107,730 / 90,315 | 1 × 178 | 5 | 100 Hz |
| epilepsy | 60 / 20 / 11,420 | 1 × 178 | 2 | 178 Hz (text; table 174) |
| har | 5,881 / 1,471 / 2,947 | 3 × 206 | 6 | 50 Hz |
| gesture | 320 / 120 / 120 | 3 × 206 | 8 | 100 Hz ("presumed") |
| ecg | 43,673 / 10,920 / 1,904 | 1 × 1,500 | 4 | 300 Hz |
| emg | 122 / 41 / 41 | 1 × 1,500 | 3 | 4,000 Hz |

## Current task and split (D276)
- Each of SleepEEG, Epilepsy and ECG on its own: the class in the files (5 / 2 / 4 classes), train file for
  pretraining and the probe, test file for testing; the val windows are not used (choices by CV in the
  training data, P19). One window per capture as distributed; rates as stored (README); standardised per
  channel with the training windows' statistics (P7). Labels `official_label`; `logreg` folds not grouped
  (no subject or recording in the files).
- Class counts (train / test), read from the files 2026-11-20: SleepEEG 51,345 / 24,345 / 158,550 / 58,650 /
  78,165 and 3,660 / 9,915 / 44,190 / 16,995 / 15,555; Epilepsy 30 / 30 and 2,260 / 9,160; ECG 26,183 / 3,542 /
  12,571 / 1,377 and 962 / 301 / 497 / 144.
- Label budgets: SleepEEG and ECG 1 / 10 / 100 %; Epilepsy 100 % only (30 per class: at 10 % the 5-fold CV
  cannot run, D275). Epilepsy pretrains on its 60 training windows.
- Not used (D276): HAR (the UCI HAR windows again, three channels zero-padded; UCI HAR is a dataset of its own,
  D273), EMG (the three classes are three people), Gesture (UEA UWaveGestureLibrary's x axis, cut to its first
  206 of 315 samples and copied into three channels — checked 2026-11-20 on all 440 windows; the UEA version
  with its official split is used instead, `docs/datasets/ucr_uea.md`).
- Published results on these files are transfer from another set (e.g. SleepEEG → Epilepsy); not comparable.

## Dataset protocol (TF-C README)
One-to-one transfer scenarios: SleepEEG → Epilepsy, HAR → Gesture, ECG → EMG (FD-A → FD-B is dataset `fd`):
pretrain on the first, fine-tune on the second's `train`, select on its `val`, test on its `test`.

## Quirks of the files (checked 2026-11-19; recorded, not fixed, P4)
- **ECG (checked 2026-11-25, D298):** the training labels do not belong to the training signals. In `train.pt` the
  four classes have the same amplitude and rhythm regularity (autocorrelation peak at heartbeat lags 0.39 / 0.41 /
  0.40 / 0.38), and gradient boosting on all 43,673 windows reaches 0.605 against 0.599 for the majority class; in
  `test.pt` AF (0.25) and noisy (0.20) are less regular than normal (0.39) and the classes are learnable (5-fold CV
  0.62–0.68 against 0.505). Consecutive training windows of one recording share a label, so labels are permuted
  between recordings. 1,456 of the 1,904 test windows are also in `train.pt`, with the same label only 518 times
  (573 expected by chance). Every probe gave the majority class (0.505).
- **Gesture:** `val.pt` and `test.pt` are identical (the same 120 windows and labels), and the three channels
  are identical copies of each other in every window, so the set is effectively univariate.
- **HAR:** three channels (the README says the three body linear acceleration channels were used for the
  Gesture scenario; channel means 0.50, 0.02, 0.06), each window 128 samples followed by 78 zeros (206 in
  all). Train + val = 7,352 and test = 2,947 windows, the counts of the UCI HAR official subject split.
- **SleepEEG:** windows of 178 samples; the README says 200-observation windows.
- **Lengths** differ from the README table (HAR 128, Gesture 315), so the README rates may not describe the
  stored windows; channel names `ch0`–`ch2` (HAR, Gesture) and `x` follow the files' order, as the README
  does not name them.
- **Epilepsy:** values in [0, 1]; classes 0/1 as in the file (train 30/30). **HAR, Gesture:** labels stored
  as floats in the files, converted to integers (checked to be whole numbers).
- No window occurs twice within or across the splits, except Gesture `val`/`test`. Subject or recording per
  window is not given, so leakage between the splits cannot be checked (as FD, D39).

## Open
- Transfer (the README's scenarios) parked (user, 2026-11-19).

History: D272, D273, D276.
