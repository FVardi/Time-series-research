# Decision log (from D270)

Why the harness is the way it is. What holds now is in `docs/` (each rule cites its D-number).
D1–D269 are in `decisions_archive/` (frozen 2026-11-17).

## What gets an entry
A choice the user made, or a departure from the standard, that affects results or what a
study can claim. Not here:
- choices taken from a standard: config comment and the method's or dataset's card in `docs/`;
- working notes on runs: the study's or run's README;
- how Claude works: `CLAUDE.md`.

Entries are not edited afterwards, except their status: a replaced decision is marked
"Superseded by Dn" in the entry and in the index.

## Template (about 10 lines at most)

    ## Dn — Short title (YYYY-MM-DD)
    **Status:** Accepted | Superseded by Dm
    **Context:** one or two sentences: what question or problem.
    **Decision:** what was decided.
    **Alternatives:** other options and why not.
    **Consequences:** what changes (cards, configs, runs).

## Index

| ID | Date | Decision | Status |
|---|---|---|---|
| D270 | 2026-11-18 | Spectral probe: class contrast per band, η² of the relative band energy over the training windows (signal and labels only); each run's band R² against η², Spearman's ρ (`band_eta2.py`), instead of hand-picked bands | Accepted |
| D271 | 2026-11-18 | Spectral probe notebook only on band R² (SSL representations vs FFT) and η²; premise tests (a), (c) no longer shown, (b) removed; new `band_spectra.ipynb` (class spectra with the bands overlaid) | Accepted |
| D272 | 2026-11-19 | Adopt the six TF-C datasets (SleepEEG, Epilepsy, HAR, Gesture, ECG, EMG) as benchmark data; converted as distributed (as D39): dataset `tfc_sets`, one run per set; task/split configs open | Accepted |
| D273 | 2026-11-19 | Adopt UCI HAR as benchmark data for plain classification (no transfer): converted as distributed (nine inertial signals, 128-sample windows), official subject split, 6 activities, logreg folds grouped by subject | Accepted |
| D274 | 2026-11-19 | Adopt Speech Commands v0.02 for plain classification: converted as distributed (int16, one run per word), 35 words, official lists, 1-s windows with short clips zero-padded at the end (new `windows.pad_short_captures`), validation clips unused | Accepted |
| D275 | 2026-11-20 | Adopt a UCR/UEA subset with periodic physical series (FordB, ACSF1, RefrigerationDevices, Phoneme, UEA Epilepsy, BasicMotions) for plain classification: generic .ts reader, official splits, whole series as windows without resampling (new `sample_rate_hz: as_recorded`), budgets only where the probe can run; Pig* and ShakeGestureWiimoteZ converted, configs open | Accepted |
| D276 | 2026-11-20 | Benchmark subset: TS2Vec, TS-TCC, TF-C (positives), TF-JEPA, FEI (to add); baselines floor, \|FFT\|, MiniRocket (envelope dropped); FordA, CWRU, HUST, Paderborn, UCI HAR, Speech Commands, UCR/UEA subset + UWaveGestureLibrary, TF-C SleepEEG/Epilepsy/ECG without transfer; Herning and XJTU-SY out for now; official TF-JEPA everywhere except Speech Commands | Accepted |
| D277 | 2026-11-20 | TS-TCC, TF-C and TF-JEPA: batch at most the number of training series (TS2Vec's official rule); a run without a training batch stops | Accepted |
| D278 | 2026-11-20 | UWaveGestureLibrary: windows of the first 314 of 315 samples for every method, so TF-C and TF-JEPA run (both need an even length) | Accepted |
| D279 | 2026-11-21 | Verify TF-C, TF-JEPA and FEI on SleepEEG → Epilepsy: harness adapters for pretraining, each paper's own downstream step, 5 seeds, in `studies/transfer_check/`; transfer stays parked for the benchmark | Accepted |
| D280 | 2026-11-23 | Transfer checks (D279) with seed 0 only | Accepted |
| D281 | 2026-11-23 | Failed subset runs: memory fixes without change of results (in-place standardisation, large arrays saved in parts, one process per Paderborn combination) and rerun; TF-JEPA on all 10 Paderborn combinations; MiniRocket on SleepEEG not run for now | Accepted |
| D282 | 2026-11-23 | Transfer checks with each dataset standardised by its own training statistics; TS-TCC on Speech Commands recorded as not fitting; no copy of the training windows for pretraining when there are no pretraining-only windows | Accepted |

## Entries

## D270 — Spectral probe: which bands carry class information (2026-11-18)
**Status:** Accepted
**Context:** The user wanted the probes to predict specific bands rather than all bands alike, without
using any probe accuracy on the representations, and with one rule for all datasets.
**Decision:** Rank the 16 bands of D244 by η² (between-class / total sum of squares) of their log relative
energy over each run's training windows (Paderborn: per combination); per run, Spearman's ρ between band
R² and band η² over all bands and channels, read against the FFT reference's ρ. Existing probe results
are used; nothing is retrained or re-probed.
**Alternatives:** hand-picked bands per dataset (physics or inspection; not one rule for all datasets);
finer grid, fixed top/bottom k, class-balanced η² (XJTU-SY) — options for later (D263).
**Consequences:** `studies/spectral_probe/band_eta2.py`, `results/<dataset>_eta2.csv`, a new section in
`spectral_probe.ipynb`. XJTU-SY when its runs exist.

## D271 — Spectral probe notebook: band prediction only; spectra notebook (2026-11-18)
**Status:** Accepted
**Context:** The user wants to look only at how well the bands are predicted from the SSL representations
and the FFT, not at class prediction accuracy, and to judge the bands by eye on the datasets' spectra.
**Decision:** `spectral_probe.ipynb` keeps the band R² figures and the η² section (D270); premise tests (a)
and (c) (D245, D252) are no longer shown and premise test (b) (D245), which lived only in the notebook, is
removed. New `band_spectra.ipynb`: per dataset, class median spectra of the windows as the encoders received
them, the targets per class, and single windows, with the probe bands and their η² overlaid.
**Alternatives:** keeping the premise tests in the notebook (not wanted now; their scripts and results stay).
**Consequences:** README of the study updated; (b) can be restored from git history.

## D272 — Adopt the TF-C datasets; conversion as distributed (2026-11-19)
**Status:** Accepted
**Context:** The user downloaded the tier-1 datasets of `DATASET_CANDIDATES.md` (2026-11-18) and asked to convert
them in the suggested order, starting with the TF-C sets (C35), where the compared SSL methods report results.
**Decision:** SleepEEG, Epilepsy (figshare version 2), HAR, Gesture, ECG and EMG are benchmark data. Converted
exactly as distributed, as FD-A/FD-B (D39): dataset `tfc_sets`, one run per set, one capture per window, label
and official split as columns, float values as they are; README sampling rates on the channels table; file quirks
(e.g. Gesture val = test, identical channels) recorded in the card, not fixed.
**Alternatives:** the original sources (Sleep-EDF, Bonn/UCI Epilepsy, UCI HAR, UWave, PhysioNet 2017): not the
data the published TF-C numbers use; UCI HAR raw is converted separately.
**Consequences:** `harness/data/tfc_sets.py`, `scripts/convert_tfc_sets.py`, `tests/test_tfc_sets.py`,
`docs/datasets/tfc_sets.md`; C35 marked adopted. Task/split configs follow.

## D273 — Adopt UCI HAR; plain classification on the official split (2026-11-19)
**Status:** Accepted
**Context:** The user does not want to work on transfer learning yet (TF-C's protocol for the `tfc_sets`, D272) and
asked for the next dataset with plain classification.
**Decision:** UCI HAR is benchmark data. Converted as distributed: dataset and run `uci_har`, one capture per
128-sample window, the nine inertial signals, label/activity/subject/official split as columns; 561-feature vectors
not converted. Task: 6 activities on the official subject split (21 / 9 volunteers), all nine channels, pretraining on
the training windows; `logreg` folds grouped by subject (P17's rule applied to the split's unit).
**Alternatives:** TF-C's HAR version (3 channels, zero-padded; `tfc_sets`); the 561 features (not signals).
**Consequences:** reader, script, tests, `configs/datasets/uci_har.yaml`, `configs/<method>_uci_har.yaml` (TS2Vec,
T-Loss, TS-TCC, TS-JEPA, PatchTST, TF-C, SimMTM, FreRA, FFT, MiniRocket), `docs/datasets/uci_har.md`. The TF-C sets'
transfer configs stay open (parked).

## D274 — Adopt Speech Commands v0.02; plain classification on the official lists (2026-11-19)
**Status:** Accepted
**Context:** Next dataset for plain classification after UCI HAR (user, 2026-11-19).
**Decision:** Speech Commands v0.02 is benchmark data. Converted as distributed: dataset `speech_commands_v2`, one
run per folder, one capture per clip at its own length, int16 codes (scale 1/32768). Task: 35 words; train = clips
not in the two lists, test = `testing_list.txt`, validation clips unused (choices by CV in the training data, P19);
one 16,000-sample window per clip, clips shorter than 1 s zero-padded at the end as the dataset's TensorFlow input
pipeline (new option `pad_short_captures` in `harness/windows.cut`; off by default, other datasets unchanged);
`logreg` folds grouped by speaker (as D273).
**Alternatives:** dropping the short clips (the harness default; about one clip in eight in a sample of 360
is shorter than 1 s); padding at both ends (BYOL-A); validation clips in pretraining.
**Consequences:** reader, script, tests, labels, `configs/datasets/speech_commands_v2.yaml`, nine method configs,
`scripts/queue_speech_commands_v2.ps1`, `docs/datasets/speech_commands_v2.md`. FreRA and TF-JEPA not set up.

## D275 — Adopt a UCR/UEA subset of periodic physical series (2026-11-20)
**Status:** Accepted
**Context:** The user asked which UCR/UEA datasets are classification with periodic structure and spectral content;
the screening (`eda/ucr_uea/README.md`) proposed nine; the user chose to use them (2026-11-20).
**Decision:** Converted as distributed by one reader for both archives (`harness/data/ucr_uea.py`): dataset and run
`<archive>_<name>`, one capture per series, label string and official split as columns, no sampling rate (NaN).
Configs for FordB, ACSF1, RefrigerationDevices, Phoneme, UEA Epilepsy, BasicMotions: official split, the whole
series as one window, no resampling (new `windows.sample_rate_hz: as_recorded`; other datasets unchanged),
standardised as P7 (not as FordA, D27), labels `official_label` (new), `logreg` folds not grouped; label budgets
dropped where they give fewer labels than classes or fewer than 5 in every class (as D178). PigArtPressure,
PigCVP (2 training series per class: the 5-fold CV cannot run at any budget) and ShakeGestureWiimoteZ (unequal
lengths) converted; configs open.
**Alternatives:** the whole archives (most series are shapes or events, screening); per-dataset readers.
**Consequences:** reader, script, test, `harness/windows.py`, `harness/labels.py`, six dataset configs, 60 method
configs, `scripts/queue_ucr_uea.ps1`, `docs/datasets/ucr_uea.md`. TF-JEPA not set up.

## D276 — Benchmark subset of methods and datasets (2026-11-20)
**Status:** Accepted
**Context:** The user narrowed what is trained from now on (2026-11-20).
**Decision:** Standard runs only for TS2Vec, TS-TCC, TF-C (positives), TF-JEPA (single pass) and FEI (Fu & Hu, AAAI 2025;
not yet added), with the baselines floor, |FFT| and MiniRocket (envelope spectrum dropped). Datasets: FordA, CWRU, HUST,
Paderborn, UCI HAR, Speech Commands v2, the UCR/UEA subset (D275) plus UEA UWaveGestureLibrary, and the TF-C sets
SleepEEG, Epilepsy and ECG as plain classification on the files' train/test split (val unused). Herning and XJTU-SY are
out for now. Not used: TF-C HAR (the UCI HAR windows again), EMG (class = subject), TF-C Gesture (checked: UEA
UWaveGestureLibrary's x axis cut to 206 samples, copied into three channels). TF-JEPA keeps the official one-token model
(width = window length) on every dataset except Speech Commands (8.2 B trained parameters); Paderborn at width 5,120 as
the official FD-A config (about 0.84 B trained, about 17 GB estimated).
**Alternatives:** shorter windows for TF-JEPA (Paderborn: 2,048 samples is under one shaft revolution; Speech Commands:
the 1-s clip is the word); Speech Commands at 8 kHz (still 2.1 B); a patch-token TF-JEPA (the official, unused
`PatchedTFC_BYOL`) — an option, not built.
**Consequences:** runs and configs of T-Loss, TS-JEPA, PatchTST, SimMTM, FreRA and the envelope kept, not extended;
configs for the TF-C sets, UWaveGestureLibrary and TF-JEPA; `scripts/queue_subset.ps1` replaces the per-dataset queues;
cards. D275's TS-JEPA configs corrected to D256's cap of 5,000 epochs.

## D277 — Batch at most the number of training series (2026-11-20)
**Status:** Accepted
**Context:** TS-TCC (batch 128), TF-C (64) and TF-JEPA (128) drop incomplete batches, as their code does; on BasicMotions
(40), TF-C Epilepsy (60), ACSF1 (100) and UWaveGestureLibrary (120) they would train no step. No paper or code covers it.
**Decision (user):** batch = min(batch size, number of training series), TS2Vec's official rule; for TS-TCC set on the
official config, whose NT-Xent loss is built for that size. A run that would get no training batch stops. Nothing changes
where the set holds at least one batch, so earlier runs are unaffected.
**Alternatives:** dropping the small sets; drop_last false (a small last batch on sets just above the batch size).
**Consequences:** `harness/methods/tstcc.py`, `tfc.py`, `tfjepa.py`; method cards.

## D278 — UWaveGestureLibrary cut to 314 samples (2026-11-20)
**Status:** Accepted
**Context:** UWaveGestureLibrary's series have 315 samples, the only odd length in the subset (D276). TF-C (ours) needs
an even length for its symmetric frequency augmentation, and TF-JEPA's width (= length) must divide by its 2 heads;
both runs failed (2026-11-20).
**Decision (user):** one window of the first 314 samples per series, for every method and baseline (the last sample
dropped). TS2Vec and TS-TCC are rerun on it; their 315-sample runs move to `runs/archive/`.
**Alternatives:** zero-padding to 316; leaving TF-C and TF-JEPA out on this dataset.
**Consequences:** `configs/datasets/uea_uwavegesturelibrary.yaml`, TS-TCC `features_len` 41, `docs/datasets/ucr_uea.md`.

## D279 — Verify TF-C, TF-JEPA and FEI by transfer, SleepEEG → Epilepsy (2026-11-21)
**Status:** Accepted
**Context:** TS2Vec and TS-TCC are verified on FordA; TF-C, TF-JEPA and FEI report almost only transfer with
fine-tuning (FEI also linear evaluation), so the benchmark's frozen probes cannot be compared with their papers.
**Decision (user):** check them on SleepEEG → Epilepsy, which all three papers report: pretraining with the harness
adapters, then each paper's own downstream step (TF-C: our fine-tuning, D41, with the paper's loss — the benchmark's
positives has no published number; TF-JEPA: official `finetune_tf_jepa` and `test_tf_jepa` with main.py's settings,
pretraining with the benchmark settings; FEI: its official linear evaluation and fine-tuning, once added). Five seeds;
data as distributed, as the official codes. A study (`studies/transfer_check/`), not a benchmark task.
**Alternatives:** the authors' scripts end to end (checks the papers, not our adapters); both.
**Consequences:** study folder; TF-C's AUROC now computed on one-hot labels, so it works with two classes (identical
values with more).

## D280 — Transfer checks with one seed (2026-11-23)
**Status:** Accepted
**Context:** D279 set five seeds, as the TF-C paper's five runs.
**Decision (user):** seed 0 only. A single run is compared with the published mean; its spread is not known.
**Alternatives:** five seeds (about 14 h of GPU time for TF-C and TF-JEPA).
**Consequences:** both configs; `tfc_ours.py` takes SD 0 for one seed (it gave NaN, so every check read "outside").

## D281 — Restart of the failed subset runs (2026-11-23)
**Status:** Accepted
**Context:** Of the subset queue (D276): Speech Commands (TS2Vec, TS-TCC, TF-C, |FFT|, MiniRocket) ran out of RAM
while standardising (a second 10.1 GB copy); TF-JEPA on Paderborn ran out of GPU memory from combination 1, with part
of combination 0 still on the GPU (combination 0 itself collapsed: RankMe 2.1, accuracy 0.34 at chance); MiniRocket on
SleepEEG computed its features but could not save the 15 GB array on Windows.
**Decision (user):** three fixes that leave results unchanged — float64 windows standardised in place (same values),
arrays over 1 GB saved in parts (same file as np.save), each Paderborn combination in its own process — and rerun.
TF-JEPA runs all 10 Paderborn combinations; the collapse is recorded (P14). MiniRocket on SleepEEG is not run for now
(its probe would take days and about 30 GB of RAM). The broken 4.3 GB Z_train.npy of that run is deleted. Whether ECG
stays (every method and baseline at the floor) is decided when reporting.
**Alternatives:** stopping TF-JEPA on Paderborn after combination 0; MiniRocket on SleepEEG now.
**Consequences:** `harness/windows.py`, `scripts/pretrain.py`, `scripts/run_combinations.py`, `scripts/queue_subset.ps1`.

## D282 — Transfer checks standardised per dataset; Speech Commands leftovers (2026-11-23)
**Status:** Accepted
**Context:** On the data as distributed, both checks (D279) predicted (nearly) one class: TF-C accuracy 0.802 (the larger
class), TF-JEPA 0.816, against 0.950 and 0.953 published. SleepEEG has SD 18.9, Epilepsy is min-max scaled to [0, 1]
(SD 0.08), so an encoder pretrained on one sees almost constant inputs from the other. TS-TCC on Speech Commands ran out
of GPU memory in its attention over 2,002 steps; |FFT| and MiniRocket there ran out of RAM computing the SD.
**Decision (user):** rerun the checks with each dataset standardised per channel by its own training statistics (P7 per
dataset; `standardise: per_dataset`) — a departure from the official codes, which use the files as distributed. TS-TCC on
Speech Commands recorded as not fitting (as FreRA, D264). With no pretraining-only windows, the pretraining inputs are the
training windows themselves rather than a copy (same values; no method writes into its inputs).
**Alternatives:** TF-C's jitter of the official SleepEEG config (2 instead of 0.1) first; a smaller TS-TCC batch.
**Consequences:** `harness/transfer.py`, `tfc_ours.py`, `tfjepa_transfer.py`, the transfer configs (FD configs:
`standardise: none`), `scripts/pretrain.py`, `scripts/queue_subset.ps1`, TS-TCC and Speech Commands cards.
