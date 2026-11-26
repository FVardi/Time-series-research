# UCI HAR (Human Activity Recognition Using Smartphones)

**Source:** Reyes-Ortiz, Anguita, Ghio, Oneto & Parra (2013), UCI repository id 240 (doi 10.24432/C54S4K);
raw files in `C:/Users/au808956/Documents/Data/raw/uci_har/UCI HAR Dataset/` (downloaded 2026-11-18). 30 volunteers, smartphone on the
waist, 6 activities; nine inertial signals at 50 Hz: total acceleration (g), body acceleration (total minus a
0.3 Hz low-pass gravity estimate, g) and gyroscope (rad/s), each axis x, y, z. Distributed as windows of 128
samples (2.56 s) with 50 % overlap. Converted as distributed: dataset and run `uci_har`, one capture per window,
label (1–6), activity, subject and official split as columns, floats as in the text files; the 561-feature
vectors are not converted. Status `final`. Reader `harness/data/uci_har.py`, script `scripts/convert_uci_har.py`
(D273). **Config part:** `configs/datasets/uci_har.yaml`.
**Role:** benchmark dataset outside condition monitoring; plain classification, no transfer (D273).

## Current split and task (official split, D273)
- Six classes (the activities); official split by subject: 21 volunteers train (7,352 windows), 9 test (2,947).
- Inputs: the distributed windows, all nine channels, 128 samples at 50 Hz, standardised per channel with the
  training windows' statistics (P7). Pretraining = training windows (P6).
- Probes `logreg` and `floor`, label budgets 1 / 10 / 100 % (P15, P18). `logreg` folds grouped by subject, the
  unit of the split (P17, as D129 for bearings).

## Standard choices
- Windows, channels, rate and split as distributed (README). TS-TCC: HAR is its own official config, so its
  shape values are the official ones (`configs/tstcc_uci_har.yaml`). SimMTM `CNNoutput_channel` 7 for 128
  samples; TS-JEPA 2,457 epochs (D256 rule: 230 batches per epoch); PatchTST 10 patches of 12, first 8 samples
  unused (D158). TF-JEPA: official one-token model, width 128 (D276); batch at most the number of series (D277).

## Notes (checked 2026-11-19)
- Train and test share no subject; 91 % of consecutive windows overlap by half (2nd half = next 1st half),
  so windows within a part are not independent. Recording boundaries are not given.
- Published SSL numbers on HAR (TS-TCC, TF-C) use other splits or fine-tuning; not comparable with this probe.

History: D273, D276.
