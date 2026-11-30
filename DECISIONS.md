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
| D283 | 2026-11-23 | Disk full: the TF-JEPA Paderborn model files (10 × 3.4 GB) and Friday's superseded combination 0 deleted; the \|FFT\| baseline computed in chunks (same values) | Accepted |
| D284 | 2026-11-23 | TF-C check: run the official code on SleepEEG → Epilepsy first (its own config, data and protocol), our version tuned afterwards | Accepted |
| D285 | 2026-11-24 | Raw data moved out of the repo to `Documents/Data/raw/` (shared by several repos; rig recordings in `Documents/Data/`); scripts, tests and cards use that path directly; canonical and derived data stay in the repo | Accepted |
| D286 | 2026-11-24 | Tuning our TF-C on SleepEEG → Epilepsy, one change at a time: fine-tuning loss 'paper' or 'official' (official 2023 weighting), fine-tuning from a saved pretrained encoder; the official weighting did not help | Accepted |
| D287 | 2026-11-24 | TF-C's published transfer result not pursued further: not recreated by the official code or ours; TF-C stays unverified | Accepted |
| D288 | 2026-11-24 | FEI settings where paper, code and harness differ: 100 epochs fixed (no early stopping), the code's EMA rise 0.995 → 1, masks drawn fresh per batch instead of a pre-drawn pool, several channels through a first convolution with C inputs and one mask | Accepted |
| D289 | 2026-11-24 | FEI pretrained on each benchmark dataset's training windows, not once on SleepEEG as the paper | Accepted |
| D290 | 2026-11-24 | Spectral probe bands placed by hand per dataset (class spectra and η² per FFT bin, training windows only), fixed before any probe R² is seen, each with its reason in a file per dataset; replaces the 16 equal-width bands as the targets (amends D244, D270) | Accepted |
| D291 | 2026-11-24 | W-JEPA added to the benchmark subset (pretrained per dataset; checked on UCI-HAR in the paper's protocol, pretraining on its five other wearable datasets); TS-MTM and TSPulse considered and left out | Accepted (TS-MTM part superseded by D292) |
| D292 | 2026-11-24 | TS-MTM added after all: the ETTh1 script's settings on every dataset (seq_len = window length), last epoch, representation = forecast-path encoder output averaged over time (16 per channel), positions continued beyond 5,000; checked on ETTh1 forecasting; not run on Speech Commands (5.1 B parameters) | Accepted |
| D293 | 2026-11-24 | CRT, Series2Vec and FA-NT-Xent added (code settings; CRT patch 8 with windows cut to a multiple of 16 and its encoder's type-embedding bug fixed per token; Series2Vec's soft-DTW over channels kept; FA-NT-Xent at fs 128 and 2 epochs); checks on UCI-HAR (CRT, Series2Vec) and CHB-MIT (FA-NT-Xent); SleepGPT (hypnogram model) dropped | Accepted |
| D294 | 2026-11-25 | SleepGPT (Nature Communications 2026) added: pretrained per dataset (not the released weights), paper recipe (large model, 20 epochs mtm+itc+itm, then 100 epochs mtm) with the code's per-stage optimiser values, every window treated as one 30-s epoch of 15 patches (patch 2·(L//30), window cut), representation = time + frequency [CLS] | Accepted |
| D295 | 2026-11-25 | SleepGPT on the multichannel datasets (BasicMotions, UWave, UEA Epilepsy, UCI-HAR) with activation checkpointing per Transformer block: same results, less memory, more compute | Accepted |
| D296 | 2026-11-25 | Disk full again: `runs/archive/` emptied except the two FordA runs the TF-C ablation plots load (R3 TS2Vec, R4 T-Loss); 14 runs broken by the full disk deleted | Accepted |
| D297 | 2026-11-26 | Logistic regression is the only benchmark probe; other probes only as reproduction checks where the paper's number uses them, after asking (SVM kept for TS2Vec and TS-TCC on FordA, ridge for MiniRocket); W-JEPA's FordA SVM never converged | Accepted |
| D298 | 2026-11-26 | TF-C ECG dropped (its training labels do not belong to its signals); the PhysioNet/CinC 2017 training set converted instead: 5-s windows, recordings split 80 / 20 at random, stratified by class | Accepted |
| D299 | 2026-11-26 | 42 more UCR/UEA datasets: physical sensor recordings (type, raw signal, equal lengths, at least 5 training series per class, no missing values), one per set of recordings, very short and very large ones left out; odd lengths lose their last sample (as D278) | Accepted |
| D300 | 2026-11-26 | Paderborn at 32 kHz: low-pass and decimate by 2 (scipy `resample_poly`), windows 2,560 samples (80 ms as before); departs from the 64 kHz / 5,120 samples of D222; all Paderborn runs to be redone | Accepted |
| D301 | 2026-11-26 | TS-TCC not run on UEA RacketSports (30 samples: too few encoder steps for its temporal contrast) | Accepted |
| D302 | 2026-11-26 | Spectral probe: data-driven bands from the pooled training spectrum, no labels (99 % occupied bandwidth; peaks of the 120 Hz-smoothed spectrum, prominence 6 dB, width 120 Hz / 10 bins at 0.75 of the prominence; bands centred on the peaks, no overlap; fewer than 3 peaks: 3 equal-width bands); `data_bands.py`, `find_bands.py`; the probe still uses D244's bands | Accepted |
| D303 | 2026-11-26 | Spectral probe on the D302 bands (`bands: data_driven`, from each run's training windows; Paderborn per combination); relative target = band energy / power of all bins (the bands leave gaps); probe and η² rerun on FordA, CWRU, HUST, Paderborn; premise tests not rerun | Accepted |
| D304 | 2026-11-26 | Spectral probe target: relative band energy only (absolute, total, centroid dropped); probe extended to every benchmark dataset with finished SSL runs (configs from `make_configs.py`), Speech Commands left out (memory) | Accepted |
| D305 | 2026-11-27 | UCR ElectricDevices left out of the spectral probe: some series have no power in a band (relative energy log 0) | Accepted |
| D306 | 2026-11-30 | Quick tests of ideas in `studies/ideas/`, scored on a held-out 20 % of the training data; the test set is not used until an idea becomes a method | Accepted |
| D307 | 2026-11-30 | Spectral probe at each dataset's benchmark label budgets (1/10/100 %, 10/100 % or 100 %), unstratified subsets (D170); supersedes D246's all-training-windows-only | Accepted |
| D308 | 2026-11-30 | Speech Commands v2 dropped from the benchmark (about 3 GPU days left for FEI, W-JEPA, Series2Vec and SleepGPT); existing runs kept, not compared | Accepted |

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

## D283 — Disk space and the |FFT| baseline in chunks (2026-11-23)
**Status:** Accepted
**Context:** The work PC's disk was full (3.7 GB free of 953 GB); MiniRocket on Speech Commands failed writing its
features. |FFT| on Speech Commands ran out of RAM holding the complex spectrum of all 84,843 clips at once.
**Decision (user):** delete the `model.pt` of the 10 TF-JEPA Paderborn runs of 2026-11-23 (3.4 GB each; representations,
results and losses kept; only re-encoding needs them) and the whole superseded combination-0 run of 2026-11-20; 39 GB
free afterwards. |FFT| computes its spectrum in chunks of 1,024 series (identical values, checked).
**Alternatives:** clearing `runs/archive/` (36 GB) or old downloads (Downloads folder 145 GB).
**Consequences:** those runs cannot be re-encoded without retraining; `harness/baselines/fft.py`.

## D284 — Official TF-C code on SleepEEG → Epilepsy (2026-11-23)
**Status:** Accepted
**Context:** Our TF-C (paper loss) predicts one class on SleepEEG → Epilepsy with and without standardisation (D282): the
classifier's outputs stay at 0.49–0.51. The official code differs in its fine-tuning loss (classification + consistency +
0.1 × the two contrastive terms) and reports the best test accuracy over the epochs (D37).
**Decision (user):** first run the official code end to end on the pair, as distributed, with the official SleepEEG config
(batch 128, jitter 2) and one seed, to see whether 0.9495 can be recreated; our version is tuned afterwards. The adapter
takes the official config file from the YAML instead of fixing FD-A's (FD configs name it explicitly; same behaviour).
**Alternatives:** changing our fine-tuning first; recording TF-C as not verified.
**Consequences:** `harness/methods/tfc_official.py`, `tfc_official.py` (one-seed check), new config in
`studies/transfer_check/configs/`.

## D285 — Raw data outside the repo (2026-11-24)
**Status:** Accepted
**Context:** Raw data is a property of its source, not of this harness, and other repos should be able to use it.
**Decision (user):** raw downloads moved to `C:/Users/au808956/Documents/Data/raw/<dataset>/` (layout unchanged, P3/D213);
the Herning rig sessions and Jim-Tec recordings to `Documents/Data/`. Scripts, tests, EDA configs and cards now name
`C:/Users/au808956/Documents/Data/raw` directly (the converters already took the raw folder as an argument). `data/canonical/` and
`data/derived/` stay in the repo (their format is defined by this harness).
**Alternatives:** raw data inside the repo (not shareable); a directory junction `data/raw` (no edits, but a hidden
link to set up on every machine); an environment variable for the raw root.
**Consequences:** the September Herning raw file (`scope_20260901_112732.h5`) was deleted as obsolete, not moved;
its canonical copy and derived features remain in the repo. Herning references (test, EDA configs, card) still name
the deleted file. On another machine the path in those files must be changed.

## D286 — Tuning our TF-C on SleepEEG → Epilepsy (2026-11-24)
**Status:** Accepted
**Context:** The official TF-C code does not recreate 0.9495 on these files, with or without its debugging subset (its
fine-tuning reloads epoch 1's model every epoch; `studies/transfer_check/README.md`). Our TF-C predicts one class.
**Decision (user):** tune our version one change at a time, fine-tuning only, from the encoder pretrained in
`runs/20261123_142446_tfc_sleepeeg_epilepsy` (`pretrained_from`). Step 1: the official fine-tuning weighting,
S_TF + 0.1 (L_T + L_F) with the classification loss (`tfc.finetune.loss: official`; 'paper' = the pretraining loss, as
D41). Result: no better (accuracy 0.803 against 0.815 for the control; validation F1 one-class until about epoch 38).
**Alternatives:** more fine-tuning steps; selecting the epoch by validation loss; recording TF-C as not verified.
**Consequences:** `harness/methods/tfc.py` (`finetune_ssl_loss`), `tfc_ours.py` (`pretrained_from`), the three configs
that fine-tune (`loss: paper`, `pretrained_from: null`: unchanged behaviour), `tfc_sleepeeg_epilepsy_ft_official.yaml`.

## D287 — TF-C reproduction not pursued further (2026-11-24)
**Status:** Accepted
**Context:** On SleepEEG → Epilepsy the official TF-C code gives 0.198 (full data) and 0.802 (as shipped, debugging
subset), our TF-C 0.802–0.815, against 0.9495 published; the official fine-tuning weighting did not help (D286). On FD-A →
FD-B neither reproduced either (D44, D45).
**Decision (user):** stop: others also report that TF-C's results cannot be replicated. TF-C stays in the benchmark subset
(D276) as TF-C (positives), recorded as not verified against its paper. The scripts and configs stay for the record.
**Alternatives:** more fine-tuning steps (smaller batch, more epochs), epoch selection by validation loss (D286).
**Consequences:** `studies/transfer_check/README.md`, the TF-C card.

## D288 — FEI settings where paper, code and harness differ (2026-11-24)
**Status:** Accepted
**Context:** FEI (D276) is added. Paper and code: at most 100 epochs with early stopping on SleepEEG's validation loss;
paper EMA 0.995, code a linear rise 0.995 → 1; code draws 512,000 masks before training (16 GB on Speech Commands);
the official model takes one channel.
**Decision (user):** 100 epochs, fixed, everywhere incl. the transfer check; the code's EMA rise; masks drawn fresh per
batch with the official distribution; several channels through a first convolution with C inputs, one mask for all.
**Alternatives:** early stopping where a validation split exists, or on a held-out 20 % (new split; noisy on small
sets); fixed 0.995; the official pool; channel-independent as TF-JEPA (D155; 1,024 × C dimensions).
**Consequences:** `harness/methods/fei.py`, `configs/methods/fei.yaml`, the FEI card.

## D289 — FEI pretrained per dataset (2026-11-24)
**Status:** Accepted
**Context:** The FEI paper pretrains once on SleepEEG and transfers to every downstream dataset.
**Decision:** In the benchmark, FEI is pretrained on each dataset's training windows like every other method (P6,
P23; transfer is parked, D276). The paper's own setting is checked separately, SleepEEG → Epilepsy (D279).
**Alternatives:** SleepEEG pretraining for every dataset (transfer as a benchmark task, parked by the user).
**Consequences:** `configs/fei_<dataset>.yaml`; the FEI card.

## D290 — Spectral probe: bands placed by hand per dataset (2026-11-24)
**Status:** Accepted
**Context:** 16 equal-width bands from 0 to Nyquist do not follow the datasets' spectra (FordA: class
information only in the lowest bands; CWRU: nearly every band separates the classes; HUST, Paderborn: bands
of 1.6–2 kHz much wider than the spectral structure), so no subset of them gives meaningful targets.
**Decision:** The user places the band edges per dataset by inspection in `band_spectra.ipynb` (class spectra
and η² of the log power per FFT bin, training windows only): bands where the classes differ and flat bands
as controls. Bands are fixed before any probe R² on the representations is looked at, and recorded with a
reason per band in a file per dataset. Targets, probe and FFT reference otherwise as D244/D246.
**Alternatives:** a subset of the 16 bands by η² rank (the grid itself is the problem); a finer fixed grid
(same problem at another scale).
**Consequences:** per-bin η² added to `band_spectra.ipynb`; band files and `probe_spectral.py` reading them
follow once bands are placed; the 16-band results stay as they are.

## D291 — W-JEPA added; TS-MTM and TSPulse left out (2026-11-24)
**Status:** Accepted (TS-MTM part superseded by D292)
**Context:** Three more methods proposed for the subset (D276): W-JEPA (wavelet-token JEPA for wearable data, arXiv
2610.19411), TS-MTM (masked temporal-spectral modelling, KDD 2026, forecasting only, settings tuned per dataset) and
TSPulse (IBM pre-trained model; weights only, no pretraining code).
**Decision (user):** W-JEPA joins the subset, pretrained on each dataset's training windows like the others (the paper
pretrains on five other wearable datasets). It is checked on UCI-HAR in the paper's protocol: pretraining with the
adapter on PAMAP2, DSADS, MHealth, RealWorld and USC-HAD, then the official fine-tuning. TS-MTM and TSPulse are left out.
**Alternatives:** W-JEPA check with the released checkpoint (tests the fine-tuning only) or pretraining on UCI-HAR
alone; TSPulse with frozen released weights or the official classification fine-tuning; TS-MTM with the ETTh1 settings
and an ETTh1 forecasting check.
**Consequences:** `harness/methods/wjepa.py`, `configs/methods/wjepa.yaml`, `configs/wjepa_<dataset>.yaml`, the W-JEPA
card, the queue; P23.

## D292 — TS-MTM added after all (2026-11-24)
**Status:** Accepted
**Context:** D291 left TS-MTM out: a forecasting method whose scripts tune d_model, batch, epochs and periods per dataset,
with no classification representation and only forecasting results to check against.
**Decision (user):** TS-MTM joins the subset with the settings of `scripts/pretrain/ETTh1.sh` on every dataset
(seq_len = the window length); representation = the encoder output of the official forecast() path averaged over time
(d_model 16 per channel, periods per series as the official test); checked by ETTh1 forecasting with the official
fine-tuning. Following from these and earlier rules: the last epoch is kept (the code keeps the lowest validation
loss; no validation split, as FEI D288); positional embeddings continued beyond the official 5,000 samples (Paderborn);
not run on Speech Commands (5.1 B parameters, about 80 GB with Adam). The kernel and segment lengths need no scaling:
they only name the run in the code.
**Alternatives:** another script's settings; flattening time × d_model as the forecasting head (too large on long
windows); left out (D291).
**Consequences:** `harness/methods/tsmtm.py`, `configs/methods/tsmtm.yaml`, `configs/tsmtm_<dataset>.yaml`, the
TS-MTM card, `studies/transfer_check/tsmtm_etth1.py`, the queue; P23.

## D293 — CRT, Series2Vec and FA-NT-Xent added (2026-11-24)
**Status:** Accepted
**Context:** Four methods proposed for the subset: CRT (TNNLS 2023), Series2Vec (DMKD 2024), FA-NT-Xent (IJCNN 2025)
and SleepGPT. Paper and code differ for CRT (epochs, width) and Series2Vec (soft-DTW over time vs over channels;
optimiser; sizes); CRT's code needs lengths divisible by 16 at patch 8 and its encoder adds the type embeddings along
the batch axis; FA-NT-Xent's hard negatives use EEG bands at a fixed 128 Hz and its script trains 2 epochs.
**Decision (user):** all three join with their code's settings. CRT: patch 8, windows cut to a multiple of 16, the
type embeddings added per token in encode(); not run on Paderborn and Speech Commands (attention memory). Series2Vec:
the code as is. FA-NT-Xent: fs 128 on every dataset, 2 epochs; not run on Speech Commands. Checks: CRT on UCI-HAR with
the paper's protocol (random 80/10/10, official fine-tuning), Series2Vec on UCI-HAR with its linear probe, FA-NT-Xent
on CHB-MIT leave-one-patient-out. SleepGPT as first identified (medRxiv; sleep-stage sequences) dropped; the
Nature Communications SleepGPT (raw PSG, 2026) is a different model, decided separately.
**Alternatives:** CRT: patch length scaled to the window, patch 20, the paper's 300 epochs / width 256, the official
encoder at batch size 1; Series2Vec: soft-DTW over time (length ≤ 1,024 on CUDA, O(length²) per pair); FA-NT-Xent: real
sampling rates, EEG datasets only, 100 epochs, no check.
**Consequences:** adapters `crt.py`, `series2vec.py`, `fantxent.py`, their configs, cards and tests; checks in
`studies/transfer_check/`; queue and skip list; P23.

## D294 — SleepGPT added (2026-11-25)
**Status:** Accepted
**Context:** SleepGPT (Nature Communications 17:1198, 2026; code LordXX505/SleepGPT, open weights) is a time-frequency
Transformer built for 30-s PSG epochs at 100 Hz (15 patches of 200 samples, fixed EEG/EOG/EMG channel slots). Its paper
and code differ on the recipe (paper: ~134 M parameters, 20 + 100 epochs; shipped script: base model, 50 epochs,
resumed); it has no frozen-encoder protocol. Our windows are 100-16,000 samples with 1-9 channels.
**Decision (user):** pretrained per dataset on the training windows like every method (P6), not the released weights.
Each window is one "epoch" of 15 patches: patch = 2·(L // 30) (even: the code's half-patch hop must give 30 frames),
window cut to 15 patches (≤ 16 % of samples, TF-C 178-sample sets), n_fft raised to the patch above 256. Paper recipe:
large model, stage 1 20 epochs (mtm + itc + itm), stage 2 100 epochs (mtm); per-stage optimiser values from the code
(stage 1 config, stage-2 script), pending the paper's Supplementary Tables 17-18. Representation: time and frequency
[CLS] after the final norm, concatenated (1,536).
**Alternatives:** released weights frozen (windows resampled to 3,000, one PSG slot), or both; fixed small patch with
cutting, or resampling to 3,000; the code script's base model for 50 epochs; mean over all tokens.
**Consequences:** adapter `sleepgpt.py` (plus dotted stub packages in `external.py`), configs, card, tests, queue; P23;
new dependencies lightning, pytorch-lightning, timm. D293's "SleepGPT dropped" concerns the medRxiv model only.

## D295 — SleepGPT: activation checkpointing on the multichannel datasets (2026-11-25)
**Status:** Accepted
**Context:** The first SleepGPT run (BasicMotions, 6 channels) ran out of GPU memory in stage 1. Measured: about 0.9 GB
of stored activations per series in 32-bit (182 tokens through about six forward passes per step: reconstruction,
two contrast passes, matching with two hard negatives), so batch 40 needs about 20 GB even in 16-bit mixed precision,
plus 2.5 GB for weights and optimiser; UCI-HAR (9 channels) and stage 2 at batch 160 need more. Single-channel datasets
(32 tokens) fit. The official code has no checkpointing.
**Decision (user):** activation checkpointing (torch.utils.checkpoint, non-reentrant, random state restored for the
recomputation) per Transformer block on the four multichannel datasets; settings unchanged.
**Alternatives:** smaller batches there (changes results: fewer contrastive negatives, more steps); not running them.
**Consequences:** `activation_checkpointing` setting (false in `configs/methods/sleepgpt.yaml`, true in the four
dataset configs); test that a run with it gives the weights of a run without it; about a third more compute there.

## D296 — Disk space: archive emptied (2026-11-25)
**Status:** Accepted
**Context:** The work PC's disk was full again (34 MB free of 953 GB). From about 12:15 the GPU queue's runs failed
writing models and results (14 runs: SleepGPT UWave; all four new methods on UEA Epilepsy and Phoneme; CRT, Series2Vec
and SleepGPT on RefrigerationDevices; Series2Vec CWRU; CRT FordB), and the queue log lost lines.
**Decision (user):** delete those 14 broken run folders, and the 65 folders of `runs/archive/` except
`20261008_084722_ts2vec_forda` and `20261008_092321_tloss_forda` (loaded by `studies/tfc_ablation/configs/plots_forda*.yaml`);
36 GB free afterwards. The queue reruns the 14 by itself.
**Alternatives:** keep the archive and delete only its files over 1 GB; the whole archive (the FordA plots lose two rows);
the Downloads folder (145 GB at D283, outside the repo).
**Consequences:** the superseded CWRU (D218, D240), XJTU whole-minute (D247) and other archived runs are gone; cards
updated. `scripts/queue_subset.ps1` no longer re-evaluates the previous run after a failed one.

## D297 — Logistic regression is the only benchmark probe (2026-11-26)
**Status:** Accepted
**Context:** Every FordA config also ran TS2Vec's SVM protocol. On W-JEPA's nearly collapsed FordA representations its
1 % fit (36 series, C = ∞, no iteration limit in the official code) never finishes: the GPU queue hung there twice
(2026-11-24 18:05, 2026-11-25 14:38).
**Decision (user):** `logreg` is the only probe of the benchmark. Another probe only to check a paper's own number that
uses it, and only after asking: `svm_ts2vec` kept for TS2Vec (0.936) and TS-TCC (0.930) on FordA, `ridge_minirocket`
for MiniRocket (0.950). The other FordA configs list `logreg` only; existing results keep their SVM rows.
**Alternatives:** an iteration cap on the SVM fit (marked not converged); a time limit; dropping the SVM for W-JEPA only.
**Consequences:** 11 FordA method configs, P15, FordA card.

## D298 — CinC 2017 ECG replaces TF-C ECG (2026-11-26)
**Status:** Accepted
**Context:** Every method and both baselines scored 0.505 on TF-C ECG, the majority class. Checked 2026-11-25: in
TF-C's `train.pt` the labels do not belong to the signals (the classes look alike and cannot be told apart, even
by gradient boosting; labels are permuted between recordings), while `test.pt` is labelled correctly; 1,456 of its
1,904 test windows are also in `train.pt` (details: `docs/datasets/tfc_sets.md`). TF-C reports no classification
on ECG, so no published comparison is lost.
**Decision (user):** drop TF-C ECG from the benchmark; convert the challenge's 8,528 training recordings
(`REFERENCE-v3.csv` labels) as distributed. Windows: TF-C's non-overlapping 5-s segments (1,500 samples). No
official split exists (the test set is hidden): recordings split 80 / 20 at random, stratified by class, seed 0
(new `stratify` option of the random split; the unstratified D169 split is unchanged); `logreg` folds grouped by
recording.
**Alternatives:** evaluate TF-C ECG on its test file alone by CV (76 % of it is in the pretraining data); keep it.
**Consequences:** `harness/data/cinc2017.py`, `scripts/convert_cinc2017.py`, `harness/labels.py`, `harness/windows.py`,
`configs/datasets/cinc2017.yaml` and 13 method configs, card, test; queue: `tfc_ecg` replaced by `cinc2017`; the
TF-C ECG runs stay but are not part of the benchmark.

## D299 — More UCR/UEA datasets: physical sensor recordings (2026-11-26)
**Status:** Accepted
**Context:** The UCR/UEA subset (D275) held only the nine series the screening found periodic. The user asked for more.
**Decision (user):** rule (`eda/ucr_uea/physical_select.py`): a physical sensor type in the archive's dataset table
(ECG, EEG, EOG, EMG, MEG, EPG, HAR, motion, audio, speech, power use, sensor, hemodynamics), the series a signal over
time (not outlines, spectrograms or cepstra), equal lengths, at least 5 training series per class (the probe's
5-fold CV), no missing values (the reader stops on them); 60 of the 157 screened datasets qualify. Kept one per set of
recordings (not UWaveGestureLibraryAll/X/Y/Z, CricketX/Y/Z, GunPointMaleVersusFemale, GunPointOldVersusYoung,
FreezerSmallTrain, NonInvasiveFetalECGThorax2, WormsTwoClass, EOGVerticalSignal, DodgerLoopGame) and left out the very
short (PenDigits 8, ItalyPowerDemand 24 samples) and very large (FaceDetection, MotorImagery, EigenWorms): 42
datasets (list: `docs/datasets/ucr_uea.md`). As D275: official split, one window per series, standardised (P7),
label budgets where every class keeps 5 labels. Odd lengths lose their last sample, as UWaveGestureLibrary (D278),
for every method. Not run: CRT where the window is shorter than 64 samples (the official model fails),
FA-NT-Xent with 20 or fewer training series (its k_hard 20 negatives).
**Alternatives:** all 60; the duplicates kept; zero-padding odd lengths.
**Consequences:** `physical_select.py` and its CSV, 42 dataset configs and 546 method configs, `convert_ucr_uea.py`
(converts them by default), queue (after the current datasets) and skip list, card.

## D300 — Paderborn at 32 kHz (2026-11-26)
**Status:** Accepted
**Context:** Above about 14 kHz two healthy training bearings (K001, K003) hold about ten times the power of every
other bearing; K004/K005 (test) look like the damaged ones: a bearing/mounting effect, not a fault signature. The user
does not need content above 14 kHz and wants shorter series.
**Decision (user):** low-pass filter and decimate by 2, 64 → 32 kHz (the harness's resampling, scipy `resample_poly`
with its FIR anti-alias filter, cut-off at the new Nyquist 16 kHz); windows 2,560 samples, the same 80 ms (and number
of windows) as D222. Departs from D222 (and Lessmeier et al.'s 64 kHz); comparability with 64 kHz results is lost.
Note: the band was chosen after seeing it separate training from test bearings; the 14–16 kHz band stays, and the
bearing differences are broadband (also below 14 kHz), so the effect is reduced, not removed.
**Alternatives:** keep 64 kHz (D222); 5,120 samples at 32 kHz (160 ms, half the windows); a hard cut at 14 kHz.
**Consequences:** `configs/datasets/paderborn.yaml`; length values in the SimMTM and TS-TCC configs (as XJTU-SY,
2,560 samples); comments in CRT, TF-JEPA and TF-C configs; card. All Paderborn runs (every method, D263) to be redone;
whether TF-JEPA and CRT now fit is not checked.

## D301 — TS-TCC not run on RacketSports (2026-11-26)
**Status:** Accepted
**Context:** The first queue run failed (2026-11-26): 30 samples give 6 encoder output steps, and the official temporal
contrasting module (`external/tstcc/models/TC.py`) draws a start step below steps − timesteps = 0 (HAR config: 6
timesteps). Every other D299 dataset gives at least 8 steps.
**Decision:** recorded as not run (skip list, config note), as other shapes the official code cannot take (D292, D293, D299).
**Alternatives:** fewer timesteps (a change of the official settings for one dataset); padding the series.
**Consequences:** `scripts/queue_subset.ps1`, `configs/tstcc_uea_racketsports.yaml`.

## D302 — Spectral probe: data-driven bands (2026-11-26)
**Status:** Accepted
**Context:** The probe's 16 equal-width bands (D244) do not follow the spectra; picking bands by class contrast
(η², D270) would build the class structure into the targets. The user wants bands from the signal alone.
**Decision (user):** per dataset and channel, from the mean power spectrum of all training windows (no labels):
the 99 % occupied bandwidth (ITU-R SM.328); peaks with `scipy.signal.find_peaks` on the whole spectrum, smoothed by
a 120 Hz moving average of the power (10 bins without a sample rate; own value, = the minimum width), prominence
≥ 6 dB, width ≥ 120 Hz (10 bins), the width measured at 0.75 × prominence below the top; peaks whose top lies in
the occupied range are kept; bands centred on each peak, half the peak width, cut at the midpoint to the
neighbouring peak and at the range edges; fewer than 3 peaks: 3 equal-width bands over the occupied range
(option (a): accepted as the honest outcome where spectra have no distinct peaks). Band energies from the raw
spectrum. Rule in `studies/spectral_probe/data_bands.py`; all datasets with `find_bands.py`
(`results/data_bands.csv`, plots in `results/data_bands/`); `band_spectra.ipynb` for any dataset config.
**Alternatives:** peaks per class (labels; union picks class-specific peaks); prominence alone (keeps comb lines);
no smoothing (a hump counts only if its top is broad); widths scaled to the series length or a lower prominence
for short or smooth spectra.
**Consequences:** first run (2026-11-26): peak bands only on CWRU (4), Paderborn (6, at 32 kHz, D300) and XJTU-SY's
vertical channel (4); the other 56 datasets fall back to 3 equal-width bands. What the probe claims changes:
"is the energy in the dominant spectral components encoded", per band against the |FFT| reference. Not yet
used by `probe_spectral.py` (still D244's bands); switching it over is open.

## D303 — Spectral probe on the data-driven bands (2026-11-26)
**Status:** Accepted
**Context:** D302 defined data-driven bands; the probe still used D244's 16 equal-width bands. The D302 bands leave
gaps between peaks, so "the sum of the bands" and "the whole spectrum" are no longer the same.
**Decision (user):** the probe configs use `bands: data_driven`: the D302 bands of each channel, from the pooled
spectrum of each run's own training windows (no labels; Paderborn: per combination, its training bearings); a bin
is in a band if start <= f < end. Relative target = log(E_b / E) with E = power of all bins except DC (as
`power_share` in data_bands.csv; `total` = log E unchanged). `n_bands: k` still gives D244's bands (same targets
as before, to rounding). Probe and η² (D270) rerun on FordA, CWRU, HUST and Paderborn; the premise tests
(`classify_spectral.py`, not shown since D271) are not rerun.
**Alternatives:** E = sum over the selected bands (shares split among the peaks, gaps ignored); bands from the
CSV of `find_bands.py` (Paderborn's combination 0 only).
**Consequences:** `probe_spectral.py` (`define_bands`), `band_eta2.py`, `classify_spectral.py`, the five study
configs; `results/<name>.csv` and `<name>_eta2.csv` replaced (the D244 results stay in git). Paderborn is probed
on its 64 kHz runs until they are redone (D300).

## D304 — Spectral probe: relative band energy only, all benchmark datasets (2026-11-26)
**Status:** Accepted
**Context:** On CWRU, absolute band energy ranked the runs like relative (Spearman 0.92) and equals relative +
total in logs; total was at R² 0.96–1.00 for nearly every run; the centroid summarised the same shape. The
user wants the probes to predict the relative energy of the bands, on all benchmark datasets.
**Decision (user):** the only target is the relative band energy, log(E_b / E), of every data-driven band (D302,
D303) per channel. Configs for every dataset in `results/data_bands.csv` with a finished SSL run, made by
`studies/spectral_probe/make_configs.py` (latest finished run per method, MiniRocket as reference row; folds as
the dataset's benchmark probe). Speech Commands left out (16,000-sample windows x ~85,000 clips: ~11 GB before
any probe); TF-C ECG dropped (D298). UCR/UEA have no sample rate (`as_recorded`, D275): bands in cycles per sample.
**Alternatives:** keep all four target kinds (absolute and total add nothing; centroid optional).
**Consequences:** `targets: [relative]` in all configs; the FordA, CWRU and HUST results from 2026-11-26 still hold
the other kinds (ignored); `scripts/queue_spectral_probe.ps1` runs every config without results.

## D305 — Spectral probe: ElectricDevices left out (2026-11-27)
**Status:** Accepted
**Context:** On UCR ElectricDevices, some series have exactly zero power in a data-driven band (band 0: 3 of 8,926
training and 83 of 7,711 test series; band 1: 59 test series), so their relative energy is log 0. The probe
stops instead of adding a constant.
**Decision (user):** leave ElectricDevices out of the spectral probe.
**Alternatives:** drop the windows with an undefined target from that band's probe (about 1 % of the test windows;
the bands' R² would then cover different windows).
**Consequences:** `make_configs.py` skips it (`LEFT_OUT`); its config removed.

## D306 — Quick tests of ideas on held-out training data (2026-11-30)
**Status:** Accepted
**Context:** New models need small, quick tests. The harness has no validation split, and choosing ideas by
test score would break P19.
**Decision (user):** ideas live in `studies/ideas/` and are scored on one fold of a stratified 5-fold split of the
training data (20 %, fixed seed 0). Pretraining, standardisation and probes use the rest. Whole groups (e.g.
bearings) are held out where the dataset's probe folds are grouped, single windows where its protocol splits
windows at random, otherwise whole captures. An idea meets the test set only once it is a method in `harness/`.
**Alternatives:** score on the test set (optimistic for the chosen idea); cross-validate the probe on the training
data (the encoder has then been pretrained on the scored inputs).
**Consequences:** `studies/ideas/`; runs in `runs/ideas/`; scores not comparable with the standard runs. The folder
is an exception to one question per study (D11).

## D307 — Spectral probe at the benchmark's label budgets (2026-11-30)
**Status:** Accepted
**Context:** D246 fitted the spectral probes on all training windows only (the targets need no labels). The user
wants them also at the label budgets of the classification probe.
**Decision (user):** each dataset's spectral probe uses the label fractions of its benchmark probe (the runs'
`evaluation.label_fractions`: 1/10/100 % on FordA, HUST, Paderborn, UCI HAR, FordB, SleepEEG; 10/100 % on CWRU and
others; 100 % where the benchmark has no smaller budget, D133, D275). Labelled windows are an unstratified random
subset (D170, regression), drawn with seed 0; alpha chosen by cross-validation within the subset as before.
**Alternatives:** 1/10/100 % everywhere (the small datasets would leave too few windows); stratified subsets as the
classification probe (the targets are not classes).
**Consequences:** supersedes D246 (all training windows only; D246 is in the frozen archive). `label_fractions` in
all configs (hand-written and `make_configs.py`); every config reruns (`scripts/queue_spectral_probe.ps1` now reruns
configs whose results are older than the config).

## D308 — Speech Commands dropped from the benchmark (2026-11-30)
**Status:** Accepted
**Context:** About a week of GPU queue was left; Speech Commands (84,843 clips of 16,000 samples) was the largest part
(about 3 days for FEI, W-JEPA, Series2Vec and SleepGPT), with TS-TCC, TS-MTM, CRT, FA-NT-Xent and TF-JEPA already not
run there (D282, D292, D293, D276), and it is the dataset furthest from bearings.
**Decision (user):** drop it from the benchmark: no more runs; the existing runs (TS2Vec, TF-C, |FFT|, MiniRocket) stay
in `runs/` but are not part of benchmark comparisons, so every method is compared on the same datasets (D263).
**Alternatives:** run it last; drop only the slowest methods there.
**Consequences:** `scripts/queue_subset.ps1`, P23, Speech Commands card.
