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
| D309 | 2026-12-01 | Herning: relative Hamrock-Dowson minimum film thickness as a second label (`labels: herning_film`, `harness/film.py`) for the lubricant/load campaign; λ (roughness) later; oil properties partly estimated | Accepted; oil properties superseded by D352 |
| D310 | 2026-12-01 | Herning AE-UL coherence (EDA): envelopes only, per setpoint, modulation up to 2 kHz; UL 3–8 kHz, AE 36–44 and 50–560 kHz, because UL is heterodyned | Accepted |
| D311 | 2026-12-01 | The November Herning lubricant campaign is its own dataset `herning_lubricant` (5 MHz, 0.1-s sweeps, hybrid bearing); the September run stays `herning`; slip-ring twins converted as separate runs; SP channel not converted (broken) | Accepted |
| D312 | 2026-12-01 | `herning_lubricant`: sweeps at the 100 rpm target and below 38 °C keep their labels (bearing turns, 30 °C is a real step); cool-down and VFD off stay excluded; exclusion rules per dataset in `labels.EXCLUSIONS` | Accepted |
| D313 | 2026-12-01 | Herning AE-UL (EDA): per-sweep envelope cross-correlation, 250 Hz–2 kHz, delays ±5 ms, for shared bursts | Accepted |
| D314 | 2026-12-01 | `herning_lubricant`: AE and UL both downsampled by 4 (5 → 1.25 MHz), one factor so that they stay aligned | Accepted |
| D315 | 2026-12-01 | Herning AE-UL (EDA): cross-correlation of the windowed RMS series, mean per speed/temperature setpoint, shown as a surface at delay 0 | Accepted |
| D316 | 2026-12-01 | Sensor-complementarity study on `herning_lubricant`: MSSP statistics per octave band over whole sweeps after D314's decimation (AE 31.25–500 kHz, 4 bands; UL 0.625–20 kHz, 5 bands; feature set `mssp_decimated`); AE, UL and both with ridge; slip ring connected runs only | Accepted |
| D317 | 2026-12-02 | Sensor complementarity: five random 80/20 splits (seeds 0–4) instead of D169's one draw, for the spread of the AE/UL/both gap; Pearson r of the statistics with speed, temperature, load and h_rel (`studies/sensor_complementarity/`) | Accepted |
| D318 | 2026-12-02 | Sensor complementarity: Foodlube High Torq 150 at 14 and 60 kg added (8 connected runs, three oils; its 150 kg run not recorded yet); features rebuilt and all 15 configs rerun | Accepted |
| D319 | 2026-12-02 | Sensor complementarity: information split from the three test R² (variance partitioning; Gaussian PID with MMI redundancy) and CCA between the AE and UL statistics (PCA to 99 %, closed form; test-sweep canonical correlations and r with the conditions) | Accepted |
| D320 | 2026-12-02 | Sensor complementarity: also the log of the relative film thickness as target (`labels: herning_film_log`, 15 configs `_log`), and the ridge probes scored per oil (`per_oil.py`) | Accepted |
| D321 | 2026-12-02 | Sensor complementarity correlations: Spearman's ρ instead of Pearson's r; plus conditional ρ with speed, temperature and load, each within strata where the other two are at one setpoint (weighted mean over strata) | Accepted |
| D322 | 2026-12-02 | Sensor complementarity: the conditional ρ with load also holds the oil constant (strata: speed and temperature setpoint and oil) | Accepted |
| D323 | 2026-12-02 | Sensor complementarity: every conditional ρ holds all the other conditions and the oil constant (speed and temperature strata now lie within one run) | Accepted |
| D324 | 2026-12-02 | Sensor complementarity: conditional ρ also per oil, with the share of strata agreeing in sign and the ρ in the weakest oil, to see whether a statistic's relation holds in every oil | Accepted |
| D325 | 2026-12-02 | Sensor complementarity: LightGBM regression (library defaults) on the stored statistics next to ridge, both targets, all splits and budgets, per oil (`lightgbm_probe.py`); a study probe, not a harness baseline (D233 stands) | Accepted |
| D326 | 2026-12-02 | D99 withdrawn: runs for results need not start from a committed tree and get no warning; git.json still records the commit and uncommitted changes (supersedes D99) | Accepted |
| D327 | 2026-12-02 | Sensor complementarity: information split (D319) for both probes (ridge, LightGBM), both targets, all splits and budgets, over all test sweeps and within each oil; PID bits for LightGBM read as Gaussian-channel equivalents | Accepted |
| D328 | 2026-12-02 | Sensor complementarity: a third probe, ridge on the statistics with the RMS statistics log-transformed (power-law scaling), same splits, budgets, targets and per-oil scores (`log_rms_probe.py`); in the information split | Accepted |
| D329 | 2026-12-02 | Sensor complementarity CCA: structure coefficients (each statistic's correlation with its sensor's canonical variate, training sweeps) and a sign convention for the pairs, aligned across splits to split 0 | Accepted |
| D330 | 2026-12-02 | Sensor complementarity: held-out temperature steps (14 folds) and held-out loads (3 folds, i.e. runs) for ridge and LightGBM (`holdout.py`); `derive_features.py --update`; `run_all.ps1` recomputes the study when runs arrive | Accepted |
| D331 | 2026-12-02 | Paper 2 (shared-private JEPA): new study `studies/shared_private`; step 1 a synthetic two-sensor generator (planted shared and private AR(1) factors, linear mixing, white noise) and a linear reference (cross-sensor CCA, then past-future CCA of each sensor's residual) | Accepted |
| D332 | 2026-12-02 | Shared-private study, step 2: linear two-sensor JEPA (shared block only) on the synthetic data in two variants, EMA teacher and VICReg, differing only in the anti-collapse mechanism (`jepa_shared.py`) | Accepted |
| D333 | 2026-12-02 | Shared-private study, step 2: a third variant, W-MSE (hard batch whitening, Cholesky), and the energy of the embedding along each CCA direction as a diagnostic | Accepted |
| D334 | 2026-12-03 | Shared-private study, step 2: a fourth variant, SIGReg (LeJEPA Algorithm 1; the anti-collapse term of D-JEPA), λ 0.05 and 1024 directions | Accepted |
| D335 | 2026-12-03 | Shared-private study: first test on Herning, a random 10 % of Paper 1's sweeps (same split) as 100 x 1 ms windows of D165 features in the D316 bands; full model (shared + private blocks, masked prediction within a sweep, separation term), VICReg (user) with W-MSE as a switch | Superseded by D336 |
| D336 | 2026-12-03 | Shared-private study, Herning test: W-MSE as the anti-collapse term (the user meant W-MSE, not VICReg); otherwise as D335; VICReg stays as a switch | Accepted |
| D337 | 2026-12-03 | Shared-private study, Herning test input: one number per sensor and window, the log energy of the broadband signal (Paper 1's definition), windows of 0.5 ms (200 per sweep); replaces D335's D165 features in octave bands | Accepted |
| D338 | 2026-12-04 | Shared-private study: synthetic planted-bands test of the learned time-frequency front end; one shared latent (sets the energy of a shared band in both sensors, constant per sweep) and one private latent per sensor (own band), at different frequencies per sensor, white background noise only; K = 4 Gaussian filters per bank initialised at the top four octaves; arms fixed bank / one learnable bank per sensor (A) / two banks per sensor (B); success = filter response in the planted bands + block R² and leakage | Accepted |
| D339 | 2026-12-04 | Planted-bands test: add a nonlinear leakage probe (R² from a cubic polynomial of s, of the own private latent, and of both, onto each block), evaluation only, to check whether the private blocks hold nonlinear functions of s | Accepted |
| D340 | 2026-12-04 | Planted-bands test: identity predictor for the private block (context mean of p predicts the target mean directly) instead of a learned linear map, all arms; cross-sensor predictors unchanged | Accepted |
| D341 | 2026-12-04 | Planted-bands test: separation term = normalised HSIC (Gaussian kernels, median-heuristic bandwidth) between each sensor's c and p, replacing the squared correlation, all arms; weight unchanged | Accepted |
| D342 | 2026-12-04 | Planted-bands test, decisive test of the learnable front end: layout "many" (shared band + four private bands per sensor, more varying bands than filters) with a stopping rule fixed before the run: keep the learnable front end only if A or B beats the fixed bank on cubic(s) -> c by >= 0.10 in both sensors and has a shared filter >= 0.40 inside the shared band; one variant allowed (front-end lr x10), else drop it | Accepted |
| D343 | 2026-12-04 | Planted-bands test: rerun layout "many" with seeds 1-4 (a seed sets both the generated data and the training), all arms alike, D342's stopping rule applied per seed | Accepted |
| D344 | 2026-12-07 | Spectral probe: a ridge fit whose exact solution does not fit in memory (sklearn's SVD fallback at a tiny alpha) is solved with solver 'lsqr' instead, printed; Paderborn config on the 32 kHz runs (D300) | Accepted |
| D345 | 2026-12-07 | Sensor complementarity: oil as a fourth condition, Kruskal-Wallis ε² of each statistic across the oils within strata of fixed speed, temperature and load; runs assumed not to degrade the bearing | Accepted |
| D346 | 2026-12-07 | Paper 2 direction: performance over front-end interpretability; learnable filters dropped from the method (ablation at most); fixed physics-based front end in physical units with dataset metadata (constant-Q bands, a few fixed window lengths, log power + kurtosis per band and window); method = shared-private JEPA with identity private predictor and HSIC; next a Herning check without SSL | Accepted |
| D347 | 2026-12-08 | Sensor complementarity: statistics clustered (Ward) and projected by PCA on their signed conditional profile, ρ for speed, temperature, load and √ε² for oil | Accepted |
| D348 | 2026-12-08 | Shared-private study: stage 1 Herning check without SSL, part A: D335 sweeps; octave and 1/3-octave bands over Paper 1's ranges; windows 0.1-5 ms; log power (+ kurtosis from 0.5 ms), mean and SD over windows; ridge only on h_rel, overall and within oil; relational and coupling parts after A | Accepted; coupling part superseded by D349 |
| D349 | 2026-12-08 | Shared-private study, stage 1 coupling test: both energy cross-correlation at lags and burst-onset coincidence with onset-triggered averages (AE->UL and UL->AE), each against a circular time shift of one sensor (replaces D348's within-sweep window shuffle); settings asked later | Accepted |
| D350 | 2026-12-09 | Shared-private study, stage 1 probe: ln(h_rel) as a second target next to h_rel (Paper 1's two targets, D320), all feature sets and the Paper 1 reference; MAE also in h_rel units | Accepted |
| D351 | 2026-12-09 | Shared-private study, stage 1 coupling test part 1: broadband 0.5 ms log energies (D337); per sweep r(tau) for +-10 ms, r(0) against all 161 circular shifts of >= 10 ms, one-sided p; share of sweeps with p < 0.05 overall and per oil, load, speed and temperature quartile; onset part (burst detection) after this | Accepted |
| D352 | 2026-12-09 | Herning film label: α_film (Villamayor Table 8) with Roelands' temperature shape on the proxy's own viscosity; Keratech ν₁₀₀ = 4.29 (VI 100); densities from the SDS (proxy PAO4 for Hi-Power); expansion per proxy from Villamayor Table 1 | Accepted |
| D353 | 2026-12-09 | Shared-private study, coupling test: diagnostic of the side lobes in the mean r(tau): mean cross curve and each sensor's autocorrelation of the 0.5 ms broadband energies, lags +-20 ms, overall and per speed quartile, with the lags of their local maxima (fixed-frequency vs speed-dependent source) | Accepted |
| D354 | 2026-12-09 | Shared-private study: no bearing-geometry-dependent inputs (ball-pass or other structural frequencies) in the front end, as the geometry is not available for all data; the ball-pass-like modulation (D353) stays a finding; generic, geometry-free temporal structure only as a later option | Accepted |
| D355 | 2026-12-09 | Shared-private study, step 2 on Herning: input 1/3-octave log power per 0.5 ms window (AE 12, UL 15 bands; no kurtosis, departing from D346); identity private predictor (D340) with context and target whitened by one matrix; normalised HSIC separation (D341); probes also on ln h_rel; baseline ridge on the input's per-sweep mean + SD; encoder, blocks 4 + 4 and training unchanged | Accepted |
| D356 | 2026-12-09 | Paper 1 in `papers/paper1_ae_ul/`: one exported sweep table (only harness user), label, correlations, random splits and hold-outs as plain scripts; reproduces the study exactly; 9 runs (High Torq 150 kg added) | Accepted |
| D357 | 2026-12-09 | Paper 1 analysis plan: iso-film test (within runs tested, across runs descriptive), permutation tests with whole setpoints shuffled + BH + bootstrap intervals, LightGBM SHAP summed by sensor, band and statistic family | Accepted |
| D358 | 2026-12-09 | Paper 1 correlation tests: stratified permutation test of the weighted mean ρ with setpoints shuffled (9,999), BH over 154 statistics, bootstrap intervals over strata (9,999); load: sign share | Accepted; statistic superseded by D359 |
| D359 | 2026-12-09 | Paper 1 correlation tests with the measured operating point: setpoints' mean values shuffled, each sweep keeps its deviation | Accepted |
| D360 | 2026-12-09 | Paper 1: h_rel from measured speed and temperature, nominal load; strata by the setpoint nearest to the measured values; measured speed < 50 rpm excluded | Accepted |
| D361 | 2026-12-09 | Paper 1 iso-film test: bins of 0.1 in ln h_rel within runs, ρ with measured speed and temperature inside bins, tests as D358/D359, the label as reference | Accepted; temperature dropped by D362 |
| D362 | 2026-12-09 | Paper 1 iso-film test: speed only (ρ, test, interval), no ratios to the conditional ρ | Accepted |
| D363 | 2026-12-09 | Paper 1: LightGBM tuned per split, target and feature set (random search, 20 candidates, inner folds grouped by setpoint), 100 % labels, random splits | Accepted |
| D364 | 2026-12-09 | Paper 1 SHAP: tuned LightGBM, TreeSHAP on test sweeps, summed per D347 cluster (and its AE/UL members) and per sensor | Accepted |
| D365 | 2026-12-09 | Paper 1 SHAP also for the AE-only and UL-only tuned models | Accepted |
| D366 | 2026-12-10 | Measured speed for the whole `herning_lubricant` dataset (harness label, study speed covariates); the September run keeps D55's command speed | Accepted |
| D367 | 2026-12-11 | OE microphones vs AE/UL (`eda/herning/oe_microphone_eda.ipynb`): captures paired with the next sweep; Paper 1's 14 statistics at octave bands, microphones 32 kHz down 6 octaves + broadband 0.5-32 kHz; Paper 1's correlations and split/probes, each sensor alone | Accepted; AE/UL inputs by D372 |
| D368 | 2026-12-11 | OE microphone notebook: AE/UL also as the mean of each statistic over the 9 sweeps nearest the pair (same run and setpoints; `AE9`, `UL9`); conditional ρ with speed and temperature in strata of ≥5 pairs (Paper 1: 10), load left out | Accepted; averaging superseded by D369 |
| D369 | 2026-12-11 | OE microphone notebook: AE/UL averaged over the partner sweep's own visit of its setpoints (≤5 sweeps; `AE_visit`, `UL_visit`) instead of the 9 nearest sweeps, which copied rows between pairs | Accepted |
| D370 | 2026-12-11 | OE microphone notebook: Paper 1's held-out temperature steps and loads (`holdout.py`) on the pairs, six datasets alone, all training labels, pooled scores | Accepted |
| D371 | 2026-12-11 | OE microphone notebook: probes for measured speed and housing temperature (random split, six datasets); AE+UL, AE+mic, UL+mic, AE+UL+mic (AE_visit, UL_visit, mic_mch) on the random split and both held-out schemes | Accepted |
| D372 | 2026-12-16 | OE microphone notebook: AE/UL only as the visit means (`AE_visit`, `UL_visit`, D369); single-sweep AE/UL dropped, four datasets | Accepted |
| D373 | 2026-12-16 | OE microphone notebook: SHAP per sensor and per cluster of redundant statistics (1 − \|Spearman ρ\|, Ward, K by silhouette) instead of the D347 condition profile | Accepted |
| D374 | 2026-12-17 | Shared-private study: diagnostic after step 2, linear references at the JEPA's size on the step 2 input (per-sweep mean + SD): PCA to 4/8/16/32 dims and 8 per sensor (capacity); CCA shared (4 per sensor) + PCA of the residual as private (4 per sensor); harness ridge, 100 % labels (`diagnostic_capacity.py`) | Accepted |
| D375 | 2026-12-18 | Shared-private study, step 2 with larger blocks: 8 shared + 12 private per sensor (block sizes on the command line, `jepa_herning.py wmse 8 12`); input (D355), encoder, losses and training unchanged; before the temporal encoder | Accepted |
| D376 | 2026-12-18 | Shared-private study: linear separation term added to HSIC (`linsep`): per sensor the sum of squared canonical correlations between c and p over the batch (cross-covariance of the separately whitened blocks), weight 1; run with 8 + 12 blocks, everything else as D375 | Accepted |
| D377 | 2026-12-18 | Shared-private study: separation also between the private blocks p_AE and p_UL (`privsep`): normalised HSIC (weight 1) + sum of squared canonical correlations (weight 1), as D341/D376 for c and p; run with 8 + 12 blocks and `linsep`, everything else as D376 | Accepted |
| D378 | 2026-12-18 | Shared-private study: nonlinear probe next to ridge in `jepa_herning.py` (LightGBM, library defaults, as D325) on every representation, label fraction and target; sweep embeddings saved (`_embeddings.npz`); D377's configuration rerun to get it | Accepted |
| D379 | 2026-12-18 | Shared-private study: temporal encoder (`temporal`): TS2Vec's official TSEncoder per sensor (1x1 band mixing, 10 dilated conv blocks, hidden 64, kernel 3), input bands + mask channel, target windows zeroed in the context pass, targets from the unmasked sweep; losses (sweep level), input (D355) and training as D377 | Accepted |
| D380 | 2026-12-18 | Shared-private study: TS2Vec's output dropout (0.1) off in the temporal encoder (separation was met in training mode only, c_AE ~ p_AE 0.96 at evaluation); D379's results kept as `*_temporal_dropout*`; information split also at 10 % labels (ridge) in every run | Accepted |
| D381 | 2026-12-18 | Shared-private study: window-level shared block (`window`): 4 per window, used as its deviation from the sweep mean; AE's whitened deviations at t-1..t+1 predict UL's at t through a learned 1D convolution (kernel 3) and the reverse, W-MSE over all windows, weight 1; diagnostics: window-level test canonical correlations (trained, untrained, input deviations), probe on the window blocks' SD per sweep | Accepted |
| D382 | 2026-12-18 | Shared-private study: position check for the window block — canonical correlations of d_AE with d_UL from another sweep at the same window index, and the share of d's variance explained by window position; test deviations saved | Accepted |
| D383 | 2026-12-18 | Shared-private study: temporal encoder depth 3 (receptive field 61 windows, ±30) instead of TS2Vec's 10; window block, its loss and diagnostics on the interior windows 30..169 only, which cannot see the sweep's edges; depth-10 runs kept as `*_temporal_depth10*` | Accepted |
| D384 | 2026-12-18 | Shared-private study: checks of the D383 window block — linear CCA with the same ±30-window context as reference, and the AE-UL cross-spectrum over the sweep by speed range (computed outside the repo script) | Accepted |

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

## D309 — Relative film-thickness label for Herning (2026-12-01)
**Status:** Accepted; oil properties superseded by D352
**Context:** The new Herning campaign varies oil (Keratech 22, Foodlube Hi-Power 22, Foodlube Hi-Torque 150), load
(14/60/150 kg), rpm and temperature; κ (D55) ignores load and the pressure-viscosity coefficient α.
**Decision (user):** a second label, h_min at the operating point relative to a reference, from Hamrock & Dowson's
minimum film thickness with the rig's constant geometry and materials dropped: (η₀n)^0.68 α^0.49 F^−0.073; λ
(with roughness) waits. Usable from configs (`labels: herning_film`), studies/ideas and eda (`from harness import film`).
Claude's choices within it: rpm, temperature and exclusions as κ (D55); load = the run's nominal clamp load
(`expected_load_g`); ν₁₀₀ of Keratech 22 = 4.1 (harness value, D55; not on its TDS); α* at 50/80 °C from Villamayor
et al. (2023) Table 8 for the nearest oil (PARA#1, PAO4, PAO16), exponential in T; densities estimated (860/830/850
kg/m³, none on the datasheets), thermal expansion 6.5e-4 /K (typical value); reference Keratech 22, 1000 rpm, 40 °C,
60 kg (only scales the label).
**Alternatives:** κ only (no load or α); absolute h_min or λ (needs the geometry and roughness); Gold's α = s·ν^t.
**Consequences:** `harness/film.py`, `herning_film` in `harness/labels.py`; `windows.select` joins the run's
lubricant and extras (`run_lubricant`, `run_extras`); Herning card; tests in `tests/test_herning_film.py`.

## D310 — AE-UL coherence of Herning on envelopes only (2026-12-01)
**Status:** Accepted
**Context:** UL is the heterodyned output of a UE Systems Ultra-Trak 750 (40 ± 2 kHz, output about 2 kHz wide, per its
manual), so raw AE and UL at one frequency are not the same ultrasound.
**Decision:** compare Hilbert envelopes, per speed and temperature setpoint, modulation 50 Hz–2 kHz. UL band-passed at
3–8 kHz (own choice, around its 5.6 kHz hump), AE at 36–44 kHz (own choice, around 40 kHz) and 50–560 kHz (D165).
**Alternatives:** raw coherence (kept in the notebook for reference only); UL over D165's 1–126 kHz (mostly noise at
low speed).
**Consequences:** `eda/herning/envelope_coherence.ipynb` only; D165's bands for the methods are unchanged.

## D311 — The November lubricant campaign as its own dataset (2026-12-01)
**Status:** Accepted
**Context:** The campaign (`lubricant-endurance-2026-11`: Keratech 22 and Foodlube Hi-Power 22 at 14/60/150 kg,
Hi-Torque 150 to come) differs from the September validation run in bearing (SYJ25 hybrid B02), sample rate
(5 MHz vs 2.5 MHz), sweep length (0.1 s vs 0.2 s) and channels (an SP channel); stored features need one rate and
one length per dataset.
**Decision (user):** convert it as dataset `herning_lubricant`; the September run stays `herning`. The SP channel is
broken and not converted (AE and UL only, D25). The `_sliptwin` runs (slip ring lifted instead of connected,
`test_parameters.slip_ring`) are converted as separate runs; whether to use them is set per config.
**Alternatives:** one dataset `herning` filtered by run (breaks the one-rate rule of `derive_features.py`).
**Consequences:** `convert_herning.py` takes the dataset and status (D7) as arguments; the September-only note is kept
for that file only (`herning.NOTES`); `tests/test_herning.py` reads a source named by `HERNING_SOURCE`.

## D312 — Exclusions of the lubricant campaign (2026-12-01)
**Status:** Accepted
**Context:** D55's exclusions came from the September rig: no rotation at the 100 rpm target, temperatures below 38 °C
left out as in the MSSP code. In the campaign the bearing turns at the 100 rpm target (measured median 87 rpm, run
20261120) and the temperature steps are 30, 40, …, 100 °C; the 25 °C target is only the 10-sweep cool-down at the end.
**Decision (user):** for `herning_lubricant`, keep the 100 rpm sweeps and the sweeps below 38 °C; exclude only the
cool-down (temperature target 25) and rpm outside 50–3,600 (VFD off). `herning` keeps D55 unchanged.
**Alternatives:** D55's rules for both (about 13 % of the campaign's rotating sweeps without a label).
**Consequences:** `labels.EXCLUSIONS` per dataset, used by both Herning labels; `windows.select` also joins the run's
dataset (`run_dataset`); card `docs/datasets/herning_lubricant.md`.

## D313 — AE-UL envelope cross-correlation of Herning (2026-12-01)
**Status:** Accepted
**Context:** coherence (D310) dilutes short shared bursts over time and modulation frequency.
**Decision:** normalised cross-correlation of the envelopes (bands of D310) within each sweep, band-passed at 250 Hz–2 kHz
(lower edge own choice, upper the UL output bandwidth), delays ±5 ms (own choice); null: UL of the previous sweep of
the same setpoint.
**Alternatives:** burst detection and coincidence (needs thresholds; later, if wanted).
**Consequences:** `eda/herning/envelope_coherence.ipynb` only.

## D314 — Herning lubricant campaign downsampled by 4 (2026-12-01)
**Status:** Accepted
**Context:** how far the 5 MHz sweeps can be downsampled (average spectra in `eda/herning/herning_eda.ipynb`): relative
to standstill, AE exceeds the floor by 3 dB up to about 410 kHz (1600–3000 rpm), UL up to about 58 kHz.
**Decision (user):** one factor for AE and UL, 4 (1.25 MHz), so that their samples stay aligned.
**Alternatives:** AE by 4 and UL by 25 (different rates); 10 or more (loses AE above 200 kHz).
**Consequences:** used in the EDA notebook (`scipy.signal.decimate`, its default filter); the conversion and the canonical
data are unchanged. Open: the 500 kHz cutoff of that filter lies inside D165's top AE band (400–560 kHz).

## D315 — Herning AE-UL cross-correlation of windowed RMS (2026-12-01)
**Status:** Accepted
**Context:** a simple view of how AE and UL energy vary together over the operating points, one run at a time.
**Decision:** (user) cross-correlation of the windowed RMS series, averaged over the sweeps of each speed and temperature
setpoint, shown as a surface. (own choices) the surface is read at delay 0 by default; signals broadband after D314's
downsampling, sweep mean removed. Normalisation, sign and ±5 ms as D313; windows 1 ms without overlap (D165) by default.
**Alternatives:** the peak over ±5 ms (a setting; biased upwards); band-passed envelopes (D313).
**Consequences:** `eda/herning/herning_eda.ipynb` only.

## D316 — Filter-bank statistics for the AE/UL complementarity study (2026-12-01)
**Status:** Accepted
**Context:** The first study on `herning_lubricant` (draft article) asks whether AE and UL carry complementary
information about the lubrication condition. UL is heterodyned (D310) with little energy above 20 kHz (user).
**Decision (user):** per sweep, decimate each channel by 4 as D314 (5 → 1.25 MHz; `scipy.signal.decimate` defaults:
order-8 Chebyshev I, zero phase); octave bands halving down from the top, AE 31.25–500 kHz (4 bands; the top edge is
the decimation filter's passband edge) and UL 0.625–20 kHz (5 bands), plus the broadband set as D50/D181 (AE
31.25–500 kHz, UL 0–20 kHz); the 14 MSSP statistics (D49) over the whole filtered sweep. Probed with ridge (as D170)
for the relative film thickness (D309) from AE only, UL only and both; slip ring connected runs only (Keratech 22 and
Foodlube Hi-Power 22 at 14/60/150 kg); random 80/20 of sweeps (as D169). The windowed per-band RMS is for the SSL
methods later.
**Alternatives:** the September bands (D165); IEC 61260 base-10 octaves; UL up to 58 kHz (D314's floor); the lifted
(`_sliptwin`) runs too.
**Consequences:** feature set `mssp_decimated` (`harness/features/mssp_decimated.py`), stored in
`data/derived/herning_lubricant/mssp_decimated.h5`; `windows.cut_stored` can keep one sensor's columns of a stored
file; configs `configs/datasets/herning_lubricant.yaml`, `configs/mssp_herning_lubricant_{both,ae,ul}.yaml`.

## D317 — Spread over splits and correlations for the complementarity study (2026-12-02)
**Status:** Accepted
**Context:** The first run (D316, one split) gave ridge R² 0.931 (both), 0.859 (UL), 0.819 (AE) at 100 % labels; a
claim needs the spread of the gap, and the question whether the sensors follow different operating conditions.
**Decision (user):** repeat with split seeds 0–4 (departure from D169's one fixed draw, for this study; probe seed 0,
D239); Pearson's r of each statistic with speed, temperature, load and the relative film thickness over the study's
labelled sweeps. Probing speed, temperature and load, and a breakdown per oil and load, wait.
**Alternatives:** more probe seeds on one split (with `raw` they only change the 1 % and 10 % label subsets);
Spearman correlation.
**Consequences:** `configs/mssp_herning_lubricant_{both,ae,ul}_split{1-4}.yaml`; `studies/sensor_complementarity/`
(`run_splits.ps1`, `collect.py`, `correlations.ipynb`, `results/`); `studies/README.md`.

## D318 — Hi-Torque runs in the complementarity study (2026-12-02)
**Status:** Accepted
**Context:** Foodlube High Torq 150 runs at 14 kg (20261124_084811) and 60 kg (20261201_083638) were recorded and
converted (slip ring connected); its 150 kg run is not recorded yet. D316 used the six Keratech and Hi-Power runs.
**Decision (user):** add both to the study now (8 runs, three oils; Hi-Torque without 150 kg); rebuild the stored
features to include them and rerun all 15 configs (split seeds 0–4).
**Alternatives:** wait for the 150 kg run (balanced loads per oil).
**Consequences:** run list in `configs/datasets/herning_lubricant.yaml`; `run_splits.ps1` reruns configs older than the
features file; `collect.py` stops if the runs use different rig runs. The relative film thickness of Hi-Torque
reaches about 11 (VG 22 oils: about 3), so its sweeps dominate the target's upper range.

## D319 — CCA and information split for the complementarity study (2026-12-02)
**Status:** Accepted
**Context:** D317's probes give the test R² of AE, UL and both; open: how much of what they explain is shared or
unique, and whether the directions AE and UL share follow the film thickness or the operating conditions.
**Decision (user):** both analyses on split seeds 0–4. (own choices, from standards) Information split from the three
test R² per split and label fraction, no new fits: variance partitioning (Borcard et al. 1992) and a Gaussian partial
information decomposition with MMI redundancy (Barrett 2015). CCA between the AE and UL statistics: training
standardisation as the probes, PCA per sensor to 99 % of the training variance (as SVCCA), closed-form CCA on the
training sweeps; canonical correlations and r with speed, temperature, load and h_rel on the test sweeps.
**Alternatives:** regularised CCA (a penalty to choose); other PID redundancy measures (for Gaussian variables and a
one-dimensional target they reduce to MMI); nonlinear versions.
**Consequences:** `studies/sensor_complementarity/{information_split,cca}.py`, `results/{information_split,cca_pairs}.csv`,
README steps 3–4. Both read linear structure only, and the label is a function of the conditions (D309), so neither
separates film sensing from condition sensing (README).

## D320 — Log target and per-oil scores for the complementarity study (2026-12-02)
**Status:** Accepted
**Context:** With High Torq 150 added (D318), ridge R² at 100 % labels fell from 0.93/0.86/0.82 (both/UL/AE, VG 22 oils
only) to 0.60/0.48/0.38; High Torq's h_rel reaches about 11 against about 3 for the VG 22 oils.
**Decision (user):** (1) probe ln(h_rel) as well: the Hamrock-Dowson film thickness is a product of powers, so its log
is linear in the logs of the operating conditions; (2) score the probes per oil. (Own choices) per oil: the same
label subset and ridge fit as `evaluate.py`, recomputed from the stored representations (seed 0); R² within each oil
on the target's own scale, and MAE and mean error in h_rel units for both targets (log predictions exponentiated) so
the targets compare on one scale.
**Alternatives:** a non-linear probe; standardising the target per oil.
**Consequences:** `labels.herning_film_log`; `configs/mssp_herning_lubricant_{both,ae,ul}_log[_split{1-4}].yaml`;
`run_splits.ps1` runs both targets; `collect.py` has a target column; `studies/sensor_complementarity/per_oil.py`
(`results/per_oil.csv`, `per_oil_summary.csv`).

## D321 — Spearman and conditional correlations in the complementarity study (2026-12-02)
**Status:** Accepted
**Context:** D317's correlations were Pearson's r and marginal; the features follow the conditions non-linearly, and
each condition's correlation should not include the other two.
**Decision (user):** Spearman's ρ (ties: mean rank, as scipy), marginal and conditional on the other two conditions.
(own choices) conditional ρ: within strata where the other two are at one setpoint (rpm and temperature targets,
nominal load), mean over strata weighted by sweeps; strata need ≥ 10 sweeps; oil not held constant.
**Alternatives:** partial rank correlation (ranks regressed on the other conditions; assumes linear rank relations).
**Consequences:** `correlations.ipynb`; `results/correlations.csv` now holds ρ, `results/conditional_correlations.csv`.

## D322 — Load correlation within one oil (2026-12-02)
**Status:** Accepted
**Context:** In D321's conditional ρ with load, each stratum compared runs of different oils, and High Torq 150 has no
150 kg run, so the load ρ partly compared oils.
**Decision (user):** for load, hold the oil constant too: strata of one speed and temperature setpoint and one oil
(three loads for the two VG 22 oils, two for High Torq 150). Speed and temperature stay as D321.
**Alternatives:** D321 as it was (oil mixed into the load ρ).
**Consequences:** `correlations.ipynb`, `results/conditional_correlations.csv` (1,260 load strata instead of 420).

## D323 — Conditional correlations with all other conditions held (2026-12-02)
**Status:** Accepted
**Context:** After D322 only load was conditioned on the oil; the speed and temperature strata still mixed oils and so
compared runs.
**Decision (user):** for each of speed, temperature and load, hold all the others and the oil constant. Load and oil
fix the run, so the speed and temperature strata lie within one run each (112 and 240 strata).
**Alternatives:** D321/D322 (oil mixed into the speed and temperature ρ).
**Consequences:** `correlations.ipynb`, `results/conditional_correlations.csv`. Load as D322.

## D324 — Consistency of the conditional correlations across oils (2026-12-02)
**Status:** Accepted
**Context:** D323's conditional ρ is a mean over strata; it does not show whether a statistic's relation is the same
in every oil, which is what generalisation across oils needs.
**Decision (user):** from the same strata, the conditional ρ per oil; (own choices) the share of strata, weighted by
sweeps, whose ρ has the sign of the conditional ρ; and the "weakest oil" ρ (smallest per-oil ρ in that direction).
**Alternatives:** the spread (SD) of the per-oil ρ; a held-out-oil probe (the real generalisation test; not done).
**Consequences:** `correlations.ipynb` (last cell), `results/conditional_by_oil.csv`.

## D325 — LightGBM regression in the complementarity study (2026-12-02)
**Status:** Accepted
**Context:** The ridge probe is linear; with three oils the relative film thickness is far from linear in the
statistics (D320: High Torq underpredicted, within-oil R² low for the h_rel target).
**Decision (user):** a LightGBM regression on the same statistics. (Own choices) LightGBM's library defaults (100 trees,
31 leaves, learning rate 0.1, at least 20 samples per leaf; random_state 0), no tuning; the stored standardised
statistics of each run, the same label subsets as `evaluate.py`; both targets, split seeds 0–4, all three budgets;
scored like `per_oil.py`. A study probe only: D233 (no LightGBM harness baseline) is unchanged.
**Alternatives:** D157's scaled `min_data_in_leaf` (superseded); tuning on folds.
**Consequences:** `lightgbm` dependency in `pyproject.toml`; `studies/sensor_complementarity/lightgbm_probe.py`
(`results/lightgbm.csv`, `lightgbm_summary.csv`).

## D326 — No committed tree required for runs (2026-12-02)
**Status:** Accepted
**Context:** D99 asked that runs meant for the report start from a committed tree and printed a warning otherwise.
**Decision (user):** withdraw D99: no such requirement and no warning. `git.json` still records the commit and whether
the tree had uncommitted changes (the run index marks them, D98).
**Alternatives:** keep D99.
**Consequences:** warning removed from `harness/runs.py`; `docs/protocol.md` P24; D99 marked superseded in
`decisions_archive/`.

## D327 — Information split for all probes and per oil (2026-12-02)
**Status:** Accepted
**Context:** D319's information split read only the ridge R² over all test sweeps; LightGBM (D325) and the per-oil
scores (D320) were added since.
**Decision (user):** compute it for ridge and LightGBM, both targets, all split seeds and budgets, over all test sweeps
and within each oil. (Own choices) inputs `per_oil.csv` and `lightgbm.csv`; an unexplained part 1 − R²(both) added;
for LightGBM the PID bits are the Gaussian-channel equivalent of the test R², not an exact mutual information.
**Alternatives:** ridge only (D319).
**Consequences:** `information_split.py`; `results/information_split.csv`, `results/information_split_summary.csv`.

## D328 — Ridge with log-transformed RMS statistics (2026-12-02)
**Status:** Accepted
**Context:** Ridge (R² 0.60/0.78 for h_rel/ln h_rel, both sensors) trails LightGBM (0.94); the film thickness is a
product of powers of the conditions and the band RMS grows steeply with speed and load, so a linear fit may lack the
log scale. The MSSP statistics (D49) are not logged; departure for this study only.
**Decision (user):** a third probe: ridge on the statistics with ln of the RMS statistics (the 11 '... rms' columns),
both targets, split seeds 0-4, all budgets, per oil. (Own choices) the statistics recovered from each run's stored
standardised representations and its standardisation.json; ridge, label subsets and scores as `per_oil.py`.
**Alternatives:** log of every positive statistic (frequency statistics have a weaker case: within an octave band they
vary by at most a factor 2; shape statistics only a statistical one); a new feature set in the harness.
**Consequences:** `studies/sensor_complementarity/log_rms_probe.py` (`results/log_rms.csv`, `log_rms_summary.csv`);
`information_split.py` reads it as probe `ridge_log_rms`.

## D329 — Structure coefficients and signs of the canonical pairs (2026-12-02)
**Status:** Accepted
**Context:** D319's CCA gave each pair's correlations with the conditions but not which statistics and bands make it up;
a pair's sign is arbitrary and flipped between splits, so means over splits shrank towards 0.
**Decision (user):** structure coefficients: on the training sweeps, the correlation of each standardised statistic
with its sensor's canonical variate (the usual reading of a CCA; raw weights are unstable under collinearity).
(Own convention) signs: in split 0 the largest |AE coefficient| of each pair is positive; in splits 1-4 each pair
points the same way as split 0's pair of that number (positive inner product of the coefficients).
**Alternatives:** raw canonical weights; mean |r| over splits; sklearn's svd_flip on the weights.
**Consequences:** `cca.py` (`results/cca_structure.csv`; `cca_pairs.csv` now with aligned signs).

## D330 — Held-out conditions, and recomputing the study as runs arrive (2026-12-02)
**Status:** Accepted
**Context:** All results so far use random splits of sweeps, so every test sweep has training sweeps from the same run
at almost the same operating point (QUESTIONS.md Q1: such a split is solved by the operating point alone). D56 planned
a temperature hold-out for Herning, details open. High Torq's 150 kg run is still to come.
**Decision (user):** (1) leave one temperature step out (all 14 steps in turn, across all runs; 30 and 100 °C are
extrapolation) and (2) leave one load out (14/60/150 kg; load varies between runs, so held-out runs), for ridge and
LightGBM on AE, UL and both, both targets, the config's label budgets. (Own choices, from standards) standardisation
with the training sweeps; ridge alpha on 5 folds grouped by temperature step (as D59's grouping by hold;
`evaluate.ridge_grouped`); LightGBM defaults (D325); scores per fold and pooled over the folds of a scheme, overall and
per oil. New runs: `derive_features.py --update` copies stored rows and computes only new captures; `check_runs.py`
stops while a connected run is missing from the run list; `run_all.ps1` reruns the study.
**Alternatives:** leave one oil out (High Torq's film range lies far outside the VG 22 oils'); a middle temperature
block only (QUESTIONS.md Q1).
**Consequences:** `studies/sensor_complementarity/{holdout,check_runs}.py`, `run_all.ps1`,
`results/holdout.csv`, `holdout_pooled.csv`; `scripts/derive_features.py`; `tests/test_derive_features_update.py`;
README.

## D331 — Shared-private study, step 1: synthetic data and linear reference (2026-12-02)
**Status:** Accepted
**Context:** Paper 2 is a shared-private JEPA for two synchronous sensors (Project doc
`claude/paper2-shared-private-jepa-brief.md`); its ladder starts with synthetic data whose shared and private parts are
known, and the linear solution the method should match.
**Decision (user):** start the study with that step. (Own choices) shared and private factors as independent AR(1)
processes (coefficient 0.9, unit variance), 2 shared and 2 private per sensor, 12 channels per sensor with Gaussian
mixing and white noise (SD 0.5), a linear label using all factors (true shares 0.54 / 0.27 / 0.14 / noise 0.05);
200 + 50 sequences of 100 steps, split by sequence, seed 0. Reference: CCA between the sensors for the shared block,
then past-future CCA (Akaike 1975) of each sensor's residual for the private block; least-squares probes.
**Alternatives:** CCA only (no private reference); a nonlinear generator first (harder to read).
**Consequences:** `studies/shared_private/` (`synthetic.py`, README); `studies/README.md`.

## D332 — Shared-private study, step 2: EMA and VICReg variants (2026-12-02)
**Status:** Accepted
**Context:** Step 2 of the ladder (D331): does a cross-sensor JEPA with the shared block only find the CCA subspace?
A JEPA needs an anti-collapse mechanism; the EMA teacher is the JEPA standard, whitening matches the linear theory.
**Decision (user):** run both and compare them. (Own choices) linear encoders to a 2-dimensional block and linear
predictors in both directions; MSE prediction loss in both variants (TS-JEPA uses L1 on layer-normalised targets,
which is degenerate in 2 dimensions); AdamW lr 1e-3, weight decay 0.01, 100 epochs, batch 256; EMA momentum schedule
from TS-JEPA; VICReg terms with the paper's coefficients; RankMe as the collapse measure. Seed 0.
**Alternatives:** EMA only (the standard); whitening only (the theory's case).
**Consequences:** `studies/shared_private/jepa_shared.py`, README; `synthetic.py` gets `make_data()` (refactor,
same output).

## D333 — Shared-private study, step 2: W-MSE variant (2026-12-02)
**Status:** Accepted
**Context:** In D332's runs both EMA and VICReg collapsed dimensionally (RankMe about 1 of 2). Hard whitening makes
the embedding's covariance the identity, so dimensions cannot coincide, and its linear minimiser is the CCA subspace.
**Decision (user):** add W-MSE (Ermolov et al., ICML 2021) as a third variant, keeping EMA and VICReg. (Own choices)
whitening of the whole batch with the Cholesky factor of its covariance, + 1e-6 on the diagonal; no L2 normalisation
after whitening (W-MSE has it; in 2 dimensions it keeps only the angle); same predictors, MSE loss and optimiser as
the other variants. Diagnostic added for all variants: squared covariance of the embedding with each CCA variate.
**Alternatives:** replace VICReg by W-MSE; larger embeddings with an expander.
**Consequences:** `studies/shared_private/jepa_shared.py`, README (results and the analysis of the collapse).

## D334 — Shared-private study, step 2: SIGReg variant (2026-12-03)
**Status:** Accepted
**Context:** D-JEPA (arXiv 2611.16639), the closest prior shared-private JEPA, uses SIGReg from LeJEPA as its
anti-collapse term; step 2 had tested EMA, VICReg and W-MSE (D332, D333).
**Decision (user):** add SIGReg as a fourth variant. Settings from LeJEPA (arXiv 2511.08544): Algorithm 1 (random
unit directions resampled every step, Epps-Pulley statistic against N(0, 1) with 17 points on [-5, 5]), loss
(1 - λ) · prediction + λ · SIGReg with λ = 0.05 and 1024 directions (the paper's recommended starting values), no
teacher, targets with gradient. (Own choices) SIGReg averaged over the two sensors' embeddings; the characteristic
function written with cos and sin instead of complex exponentials (same value, about 4x faster on a CPU).
**Alternatives:** none run; fewer directions would be faster in 2 dimensions but depart from LeJEPA's value.
**Consequences:** `studies/shared_private/jepa_shared.py`, README.

## D335 — Shared-private study: first test on Herning (2026-12-03)
**Status:** Superseded by D336
**Context:** The user wants to see whether the shared-private JEPA works on real data: whether the shared and private
blocks differ, and how well probes on them predict the relative film thickness (D309). Sweeps are stationary,
independent recordings, so the private block uses masked prediction within a sweep (user, 3 Dec).
**Decision (user):** a small subset of Herning; VICReg as the anti-collapse term (cheaper than SIGReg). (Own choices)
a random 10 % of the training and of the test sweeps of Paper 1's split (D317, seed 0); input per sweep 100 windows
of 1 ms with D165's four features in each D316 octave band after D316's decimation; per-sensor per-window MLP
(64-64) to 4 shared + 4 private dimensions (4 = Paper 1's CCA pairs with test rho > 0.7), sweep embedding = mean
over windows; linear predictors; cross-sensor prediction of the sweep-mean shared blocks; private: a random 70 % of
a sweep's windows (TS-JEPA's mask ratio) predicted from the other 30 % as means; separation = squared Frobenius
norm of the c-p correlation matrix (as D-JEPA), weight 1; VICReg terms 25/25/1 on all four blocks; AdamW lr 1e-3,
weight decay 0.01, batch 256, 100 epochs, seed 0; W-MSE available as a switch (same cost; matched CCA in step 2).
Evaluation: harness ridge probes at 1/10/100 % labels for film thickness, speed, temperature, load; block
diagnostics (RankMe, test canonical correlations between blocks); baselines on the same sweeps.
**Alternatives:** all sweeps (longer feature extraction); D316's windowed RMS only (fewer features); W-MSE or SIGReg
as the default.
**Consequences:** `studies/shared_private/herning_features.py`, `jepa_herning.py`, README;
`data/derived/herning_lubricant/shared_private_subset.npz`.

## D336 — Shared-private study, Herning test with W-MSE (2026-12-03)
**Status:** Accepted
**Context:** D335 took VICReg as the anti-collapse term; the user meant W-MSE, the cheap variant that matched the
linear reference in step 2 (D333), where VICReg collapsed on small blocks (D332).
**Decision (user):** W-MSE as the default anti-collapse term of the Herning test; everything else as D335. VICReg
stays available as a switch (`jepa_herning.py vicreg`).
**Alternatives:** VICReg (D335); SIGReg (matched too, but about 50 times slower in step 2).
**Consequences:** `studies/shared_private/jepa_herning.py` (default variant), README.

## D337 — Shared-private study, Herning input: broadband log energy in 0.5 ms windows (2026-12-03)
**Status:** Accepted
**Context:** D335 used D165's four features in each D316 octave band per 1 ms window, chosen by Claude without asking.
**Decision (user):** start simple: per sensor and window only the log energy (natural log of the mean square) of the
broadband signal, windows of 0.5 ms. (Standard) broadband as Paper 1 defines it after its decimation by 4 (D316): AE
band-passed to 31.25-500 kHz, UL low-passed to 20 kHz, filtered over the whole sweep; 625 samples per window, 200
windows per 0.1 s sweep. Everything else as D335/D336.
**Alternatives:** D165's four features per octave band (D335); log RMS per octave band (D316's plan).
**Consequences:** `studies/shared_private/herning_features.py`, `jepa_herning.py` (docstrings, baseline name),
README; the derived file is rewritten by the next run of herning_features.py.

## D338 — Shared-private study: synthetic planted-bands test (2026-12-04)
**Status:** Accepted
**Context:** Paper 2's core claim for the learned time-frequency front end (version B: a shared-path and a private-path
filter bank per sensor) is that the banks move to where shared and private information lie; test it on data where
these frequencies are planted, before Herning.
**Decision (user):** shared information at sweep level (a latent s sets the energy of a shared band in both sensors,
constant within a sweep); one shared latent and one private latent per sensor, one band each, the shared band at
different frequencies in AE and UL; white background noise only; K = 4 filters per bank, initialised log-spaced
(top four octaves, as Paper 1's octave bands); success = filter response inside the planted bands plus block R²
(c -> s, p -> own private latent) and leakage (p -> s, c -> private latent), against a fixed bank and version A.
Own choices (in `planted_bands.py`): band positions AE 0.15/0.40, UL 0.25/0.08 of Nyquist, constant-Q FWHM 0.2;
Gaussian-in-frequency filters on window periodograms; block sizes 1; losses and training as D336.
**Alternatives:** window-level shared modulation (needs a window-level L_cross) or both; two latents per kind; tones,
coloured noise or trap variants; K = 8 or random initialisation; filter centres only or block R² only as criterion.
**Consequences:** new `studies/shared_private/planted_bands.py`; README section.

## D339 — Planted-bands test: nonlinear leakage probe (2026-12-04)
**Status:** Accepted
**Context:** First D338 run: UL's private latent is lost in every arm (p_UL -> b R² ≈ 0) and B's private banks drift
towards the shared bands. Hypothesis: L_sep and the linear leakage R² only see linear correlation, so p may hold a
nonlinear function of s (e.g. s^2), rewarded by masked prediction because it is constant within a sweep.
**Decision (user):** check the hypothesis before changing the method: add a nonlinear leakage probe to the evaluation.
Own choice: least squares from a cubic polynomial (x, x^2, x^3) of s, of the own private latent, and of both
(additive), onto each block; test R².
**Alternatives:** larger front-end learning rate or longer training (all arms alike); a nonlinear separation term
(e.g. HSIC), a method change, deferred until the cause is known.
**Consequences:** `planted_bands.py` evaluation and docstring; generator, model and training unchanged.

## D340 — Planted-bands test: identity private predictor (2026-12-04)
**Status:** Accepted
**Context:** D339 run and debugging: UL's private block holds no sweep information in any arm. The learned linear
private predictor started negative for UL (-0.99, -0.99, -0.49); since the context and target means of p from the
same sweep always correlate positively, a negative weight pushes the encoder to remove sweep information, and
training sticks at weight 0, no sweep information (study README).
**Decision (user):** identity predictor for the private block in all arms: loss MSE of the standardised context and
target means, 2 - 2 corr. Cross-sensor predictors stay learned (different encoders can flip sign).
**Alternatives:** learned predictor initialised at +1 (can still drift negative); check seeds 0-4 first.
**Consequences:** `planted_bands.py` (Model.priv, docstring). `jepa_herning.py` (D335-D337) still has the learned
private predictor (4 x 4); not changed.

## D341 — Planted-bands test: HSIC separation (2026-12-04)
**Status:** Accepted
**Context:** D340 run: UL's private block holds s (cubic R² 0.94-0.97) instead of b, as functions of s that are
linearly uncorrelated with c (fixed/A: p linear and c nonlinear in s; B: the reverse); the squared-correlation L_sep
cannot see this.
**Decision (user):** HSIC as the separation term. Own choices: normalised HSIC (HSIC(K, L) / sqrt(HSIC(K, K)
HSIC(L, L))) with Gaussian kernels on the batch-standardised blocks, bandwidth by the median heuristic (Gretton et
al.), replacing the squared correlation (its linear-kernel special case), weight SEP = 1 unchanged, all arms.
**Alternatives:** condition the private prediction on a stop-gradient c (D-JEPA); larger private block.
**Consequences:** `planted_bands.py` computes its own loss (W-MSE branch of `jepa_herning.py` with the identity
private predictor and HSIC); `jepa_herning.py` unchanged.

## D342 — Planted-bands test: decisive test of the learnable front end (2026-12-04)
**Status:** Accepted
**Context:** D341 run: blocks separate in every arm, but the fixed octave bank already separates the two latents per
sensor, so learnable filters cannot show a benefit; same-octave bands do not change that (generator check, README).
The user asked whether the direction is worth pursuing; agreed: one decisive test with a stopping rule set beforehand.
**Decision (user):** layout "many": per sensor the shared band (AE 0.15, UL 0.25) and four private bands with
independent latents (AE 0.12, 0.19, 0.30, 0.45; UL 0.08, 0.20, 0.31, 0.55; own choice of positions), so more bands
vary than there are filters (generator check: s from the octave filters R² 0.22-0.35, from one matched filter about
0.70). Everything else as D338-D341; `planted_bands.py many`, layout "two" unchanged.
Stopping rule (set before the run; numbers own choice): keep the learnable front end if one learnable arm (A or B)
has, in both sensors, (1) R² cubic(s) -> c at least 0.10 above the fixed arm and (2) a shared-path filter (B: shared
bank; A: its bank) with >= 0.40 of its response inside the shared band (octave start: at most 0.20). If not, one
variant: front-end learning rate x10 for A and B, same rule; if still not met, drop the learnable front end from
Paper 2 and continue with fixed bands (the brief's fallback). B vs A is reported, not part of the rule.
**Alternatives:** same-octave layout (does not defeat the fixed bank); stop the direction now.
**Consequences:** `planted_bands.py` (LAYOUTS, command-line layout, several private latents in generator and
evaluation); results `results/planted_bands_many*.csv`.

## D343 — Planted-bands test: seeds 1-4 for the decisive layout (2026-12-04)
**Status:** Accepted
**Context:** D342's stopping rule was met by A with seed 0 only; B did not beat A. The user raised robustness.
**Decision (user):** rerun layout "many" with seeds 1-4, all arms (fixed, A, B) alike. Own choice: one seed sets
both the generated data and the training (initialisation, batches, masks). D342's rule is applied per seed and
reported as the number of seeds that pass, per arm.
**Alternatives:** seeds for the training only (same data); attribution in A or the Herning test first.
**Consequences:** `planted_bands.py` takes the seed as a second argument; results
`results/planted_bands_many_seed<k>*.csv`; seed 0 keeps its file names.

## D344 — Spectral probe: memory fallback for ridge; Paderborn at 32 kHz (2026-12-07)
**Status:** Accepted
**Context:** The D307 rerun stopped on SleepEEG x W-JEPA at 100 %: at a tiny alpha sklearn's ridge falls back to an
exact SVD of the standardised Z (296,844 x 3,840, 8.5 GB) and ran out of memory. Paderborn failed because its config
listed the 64 kHz runs, which no longer exist (D300).
**Decision (user asked for the runs; the fallback is own choice):** a ridge fit that raises MemoryError is solved with
solver 'lsqr' (sklearn defaults), the same ridge problem solved iteratively; printed when it happens. Every other fit
is unchanged. The Paderborn config lists the 32 kHz standard runs of the benchmark subset (10 methods x 10
combinations; CRT not on Paderborn, D293); MiniRocket added when its 32 kHz runs have finished.
**Alternatives:** leave out the alphas that do not fit (changes the grid); one eigendecomposition per fold for all
alphas (faster, exact, but a rewrite of the probe).
**Consequences:** `probe_spectral.fit_ridge`; `configs/paderborn.yaml`. The 64 kHz Paderborn results (2026-11-27)
are replaced by the rerun.

## D345 — Conditional effect of oil in the complementarity study (2026-12-07)
**Status:** Accepted
**Context:** D323 gives each statistic's conditional ρ with speed, temperature and load; oil was missing. Oil is
categorical, so Spearman's ρ does not apply.
**Decision (user):** oil as a fourth condition: within strata of one speed setpoint, temperature setpoint and load, the
Kruskal-Wallis H across the oils as the rank effect size ε² = H/(n − 1) (Tomczak & Tomczak 2014; η² on ranks, comparable
to ρ² of the other conditions); weighted mean over strata as D323. A stratum holds one run per oil, so ε² compares runs;
the runs are taken not to degrade the bearing (user). (Own choices) strata as D323 (at least 10 sweeps, at least two
oils); ties and tie correction as `scipy.stats.kruskal`.
**Alternatives:** η² on the raw values (not rank-based, unlike the other conditions); no oil condition.
**Consequences:** `correlations.ipynb` (new cells after the conditional ρ); `results/conditional_correlations.csv`
gains the column `oil_epsilon2`.

## D346 — Paper 2 direction: fixed physics-based front end (2026-12-07)
**Status:** Accepted
**Context:** Planted-bands seeds (D343): learnable filters beat coarse fixed octaves on the shared block in 5/5 seeds
but localise on the shared band in 1/5; before a flexible network, filters only move as far as a bottleneck forces
them and solutions are not unique (duplicates, cancelling combinations). Discussion 4-7 Dec (Project brief).
**Decision (user):** the goal is performance on this type of data, not front-end interpretability. Learnable filters
are dropped from the method (at most an ablation; window length and bands never learned together). The front end is
fixed and physics-based, in physical units (Hz, seconds) with dataset metadata supplied (sampling rate, valid band
per sensor, UL heterodyne frequency, speed): constant-Q bands over each sensor's valid band, a few fixed window
lengths, log power and kurtosis per band and window. The method is the shared-private JEPA with the identity private
predictor (D340) and HSIC (D341); further blocks (window-level shared, periodic) only if the data show such structure.
Next: a Herning check without SSL of which bands, window lengths and statistics carry film-thickness information
(within oils) and whether AE and UL co-vary at window level.
**Alternatives:** learnable filter bank (D338-D343); learnable partition or time scales; full spectrum with sparse
gates.
**Consequences:** Project brief updated; check design (band grid, window lengths, statistics) asked one at a time.

## D347 — Signed condition profile for clustering and PCA of the statistics (2026-12-08)
**Status:** Accepted
**Context:** `correlations.ipynb` groups the 154 statistics by how they follow the conditions (dendrogram heatmap) and
projects them to 2 dimensions (PCA); this needs one profile per statistic.
**Decision (user):** profile = signed conditional ρ (D323) for speed, temperature and load, and √ε² (D345) for oil
(no sign; on the scale of |ρ|). Ward linkage on Euclidean distances; PCA to 2 components, columns not standardised (all
on the scale of ρ, own choice); the conditions' loadings drawn as arrows.
**Alternatives:** unsigned profile (ρ², ε²): mirrored statistics together; correlation among the statistics over the
sweeps (redundancy rather than response); oil left out or ε² unchanged.
**Consequences:** `correlations.ipynb` (clustering and PCA cells); no runs.

## D348 — Shared-private study: stage 1 Herning check without SSL, part A (2026-12-08)
**Status:** Accepted; coupling part superseded by D349
**Context:** D346: before fixing the JEPA input, check which bands, window lengths and statistics carry film-thickness
information (within oils), without SSL.
**Decision (user):** D335 sweeps and Paper 1's split; band grids over Paper 1's ranges (D316), octave (AE 4, UL 5) and
1/3 octave (AE 12, UL 15); windows 0.5, 1, 2, 5 ms with log power and kurtosis, 0.1 and 0.25 ms log power only; per
sweep the mean and SD over windows; ridge only (no LightGBM), h_rel, test R² overall and within each oil; compare
power vs + kurtosis, octave vs 1/3 octave, AE vs UL vs both, window lengths; Paper 1's statistics as reference.
Own choices: 1/3 octaves by the ratio 2^(1/3) halving from the top (each Paper 1 octave split in three); 0.25 ms =
312 samples; kurtosis per window as Paper 1's (D49); SD with ddof 1. Planned after part A has been looked at (D263),
settings asked then: relational features (autocorrelation at lags, modulation spectrum of band energy, burst
inter-arrival), within-sensor autocorrelation and cross-sensor coupling (lagged cross-correlation of short-window
energies, AE-burst-triggered UL averages), each against a within-sweep shuffle.
**Alternatives:** LightGBM (excluded by the user); base-10 (ANSI/IEC) third-octave centres; per-band window lengths
T_k = nu/(2 B_k) (proposed rule, not chosen yet).
**Consequences:** `studies/shared_private/stage1_features.py`, `stage1_probe.py`; README section; no card changes.

## D349 — Shared-private study: stage 1 AE-UL coupling test (2026-12-08)
**Status:** Accepted
**Context:** User's expectation: AE-UL coupling is not only rotational; some transient bursts start at the same time
in both sensors but last differently long (modulation differs). D348's energy cross-correlation alone mixes onset and
duration, and a within-sweep window shuffle breaks the bursts' own autocorrelation (null too narrow).
**Decision (user):** both measures, from the same short-window energies: (1) lagged cross-correlation of the
sensors' window energies; (2) burst-onset coincidence (share of onsets in one sensor with an onset in the other
within +-Delta) and onset-triggered averages of the other sensor's energy, AE->UL and UL->AE. Null for both: circular
time shift of one sensor's sweep against the other's (keeps each sensor's bursts and durations, breaks the
alignment). Settings (onset rule, Delta, window length, lags, number of shifts) asked one at a time later.
**Alternatives:** cross-correlation only; window shuffle as null (D348).
**Consequences:** replaces D348's planned coupling part; built after the log-h_rel probe step; README updated.

## D350 — Shared-private study: log target in the stage 1 probe (2026-12-09)
**Status:** Accepted
**Context:** Stage 1 part A (D348): within-oil R² of h_rel negative or near zero for two oils, for the stage 1
features and Paper 1's statistics alike; Paper 1's ridge on ln(h_rel) is positive within those oils (D320).
**Decision (user):** `stage1_probe.py` probes both h_rel and ln(h_rel) (Paper 1's two targets, D320) for every feature
set and the Paper 1 reference; R² and MAE on each target's scale, and MAE in h_rel units (log predictions
exponentiated).
**Alternatives:** h_rel only (D348); a nonlinear probe (LightGBM excluded by the user).
**Consequences:** `results/stage1_ridge.csv` gets a target column (h_rel rows unchanged); rerun of the probe only.

## D351 — Shared-private study: coupling test part 1, energy cross-correlation (2026-12-09)
**Status:** Accepted
**Context:** D349 (both measures, circular-shift null; settings open). Part 1 needs no burst detector, so it is built
first (user); the onset part follows after looking at it.
**Decision (user: input; own choices, accepted: the rest):** input = the existing broadband log energy in 0.5 ms
windows (D337), all 3,300 D335 sweeps (no split). Per sweep r(tau), Pearson correlation of e_AE(t) and e_UL(t + tau)
on the overlap, tau = -20..20 windows (+-10 ms); null = r(0) after every circular shift of e_UL by 20..180 windows
(161 shifts, >= 10 ms); p = (1 + #null >= r(0)) / 162, one-sided. Summary: share of sweeps with p < 0.05, median
r(0) vs median null, overall and per oil, load, speed quartile, temperature quartile; mean r(tau) over sweeps.
**Alternatives:** new 0.1 ms energies (finer timing, new extraction); random shifts; two-sided test.
**Consequences:** `studies/shared_private/stage1_coupling.py`; results/stage1_coupling_{sweeps,lags}.csv.

## D352 — Herning film label: oil properties revised (2026-12-09)
**Status:** Accepted
**Context:** D309's oil properties were partly unsourced: α\* instead of the film coefficient, an exponential α(T)
(own choice), Keratech ν₁₀₀ = 4.1 (implies VI 74, low for a white mineral oil), estimated densities and expansion.
**Decision (user):** α = α_film (Villamayor et al. 2023, Table 8; defined by Bair, Liu & Wang 2006 for film formulas)
of the same proxies (PARA#1, PAO4, PAO16); temperature shape from Roelands, α(T) = k(ln η_proxy(T) + 9.67), with the
proxy's own viscosity (ASTM D341 through its Table 1 ν₄₀, ν₁₀₀; within 1 % of Table 1 at 30-100 °C) and k fitted to
α_film at 50 and 80 °C (within 1.4 %). Not carried over to the oils' viscosity: Roelands overstates the grade effect
(PARA#1 → PARA#2 +11 %, PAO4 → PAO16 +22 %), so α of the somewhat thicker oils is 1-2 % low (h ≤ 1 %).
Keratech ν₁₀₀ = 4.29 (ASTM D2270 inverted at VI 100; mineral oils 95-105, PARA#1 has 99). Hi-Power: current TDS
(21.8/4.8 cSt, VI 147). ρ₁₅: SDS midpoint (Keratech 845, Hi-Torque 855 kg/m³), Hi-Power PAO4 819 (its SDS gives only
≈ 0.9); expansion per proxy from Table 1 (7.4/7.7/7.2·10⁻⁴ /K).
**Alternatives:** α\* (D309); AGMA 925 α = k·η^s (4-17 % below α_film for these oils); exponential α(T);
interpolation between grades at fixed T (Gold's power law; +0.4-1 % in h); proxy densities (PARA#1 863, PAO16 838 lie
outside the products' SDS ranges); measuring the oils' density (best, not available).
**Consequences:** `harness/film.py`, `tests/test_herning_film.py`, Herning cards. h_rel changes by −1 to +3 %; every
result on `herning_film` needs a rerun (`run_all.ps1`), best together with the High Torq 150 kg run.

## D353 — Shared-private study: origin of the side lobes in the coupling curve (2026-12-09)
**Status:** Accepted
**Context:** D351 result: besides the peak at lag 0, the mean r(tau) over all sweeps has side lobes (about -2.5 and
+6.5 ms, dips at +2.5 and +10 ms) that survive the average over 100-3000 rpm, so possibly a fixed-frequency source
(e.g. mains at 50 Hz and harmonics) common to both sensors, which would be a nuisance, not bearing information.
**Decision (user; settings own choices):** `stage1_coupling.py` also writes the mean cross curve and each sensor's
autocorrelation (same 0.5 ms energies), lags +-40 windows (+-20 ms), overall and per speed quartile, and prints the
lags of their local maxima. Same lags in every quartile -> fixed-frequency source; lags moving with speed ->
mechanical. D351's test (r(0), p, +-10 ms) unchanged.
**Alternatives:** periodogram of the energy sequences (same information); band-wise cross-correlation (needs new
band energies; later).
**Consequences:** results/stage1_coupling_curves.csv; README.

## D354 — Shared-private study: no geometry-dependent inputs (2026-12-09)
**Status:** Accepted
**Context:** D353: both sensors' energies are modulated at about 3.7-4.0 x the shaft frequency, consistent with an
outer-race ball-pass frequency (9 balls, d_pw 38 mm). Using it needs the bearing geometry.
**Decision (user):** no inputs that need the bearing geometry (ball-pass, cage, spin frequencies; modulation at those
frequencies) in the front end: the geometry is not available for all data, so a method built on it would not
transfer. The modulation stays a finding about the data. Temporal structure only geometry-free, as a later option
(a temporal encoder, or a generic modulation spectrum of band energy).
**Alternatives:** modulation amplitude at BPFO and harmonics per band (needs geometry and speed); order tracking
(needs speed; angle-domain windows).
**Consequences:** next is step 2 (order-free JEPA on 1/3-octave power); README.

## D355 — Shared-private study: step 2 on Herning with the stage 1 input (2026-12-09)
**Status:** Accepted
**Context:** Stage 1 (D348, D350): 1/3-octave log power is the best input under a linear probe; window length
matters little; kurtosis adds nothing at 1/3 octave. D340/D341 were tested only on synthetic data so far.
**Decision (user: window, statistics; the rest from earlier decisions):** input = log power per 1/3-octave band
(AE 12, UL 15) in 0.5 ms windows, 200 per sweep (`stage2_features.py`); power only, no kurtosis (departs from D346).
`jepa_herning.py`: identity private predictor (D340); with W-MSE the context and target means are whitened with one
matrix, mean and Cholesky factor from both stacked (own choice); separation = normalised HSIC (D341). Probes also on
ln h_rel (D350); new baseline: ridge on the input's per-sweep mean and SD over windows (stage 1's bar for this
input); Paper 1's statistics and the untrained encoder as before. Encoder (per-window MLP, mean pooling, no window
interaction), blocks 4 + 4, W-MSE, AdamW, 100 epochs, seed 0 unchanged. Results in jepa_herning_third_<variant>*.
**Alternatives:** 1 or 2 ms windows; log power + kurtosis (D346); separate whitening of context and target.
**Consequences:** new `stage2_features.py`; `jepa_herning.py` updated (old input's results kept under
jepa_herning_<variant>*); README.

## D356 — Paper 1 in its own folder, from one exported sweep table (2026-12-09)
**Status:** Accepted
**Context:** Paper 1's analyses ran through the SSL harness (30 configs, pretrain.py and evaluate.py, runs/ folders)
and imported it everywhere, so harness changes (e.g. D352) silently changed the paper's inputs.
**Decision (user):** `papers/paper1_ae_ul/`: `export_sweeps.py` (the only harness user) writes one table per sweep
(operating point, 154 statistics; `data/derived/herning_lubricant/paper1_sweeps.parquet`, with the git commit); the
label (`film.py`, a copy of D352), correlations, random splits and hold-outs are plain scripts on that table. Ridge
fitted directly as the harness's evaluate.ridge; inputs standardised with the training sweeps (LightGBM depends on
it). Checked: on the study's 8 runs with the D309 label every number of the study is reproduced (to 1e-11). Runs:
the 9 slip-ring-connected runs, now with High Torq 150 kg (2026-12-08).
**Alternatives:** move the study folder only (still harness-dependent); a separate repository.
**Consequences:** new folder and README; `/papers/*/cache/` in .gitignore; `studies/sensor_complementarity/` is kept
as it was (no longer updated).

## D357 — Paper 1 analysis plan: iso-film test, permutation tests, grouped SHAP (2026-12-09)
**Status:** Accepted
**Context:** h_rel is a function of speed, temperature, load and oil, so a conditional ρ with h_rel is undefined and
a probe's R² cannot tell film sensing from condition sensing; the conditional ρ have no significance tests yet.
**Decision (user):** (1) iso-film test: within each run, sweeps binned by ln h_rel, ρ of each statistic with speed
inside a bin (speed and temperature move together at constant film), weighted mean over bins and runs; film-like =
large conditional ρ with speed and temperature, iso-film ρ near 0. Within runs as the tested result; across runs
(load, oil) descriptive only (one run per oil and load). (2) Permutation tests for the conditional ρ with speed,
temperature and the iso-film ρ: whole setpoints shuffled within strata, Benjamini-Hochberg over the 154 statistics;
bootstrap intervals over strata as the main result; load and oil not tested (unit = run). (3) SHAP of LightGBM
(its TreeSHAP, predict with pred_contrib) summed by sensor, band and statistic family. Comparison with the D347
clusters: not decided yet. Settings (bin width, permutations, bootstrap draws) asked when built.
**Alternatives:** conditional ρ with h_rel; p-values only; SHAP per statistic or by redundancy clusters.
**Consequences:** new scripts in `papers/paper1_ae_ul/` (to build).

## D358 — Paper 1: settings of the conditional-correlation tests (2026-12-09)
**Status:** Accepted; test statistic superseded by D359
**Context:** D357 asked for the test settings when built (`papers/paper1_ae_ul/correlation_tests.py`).
**Decision (user: counts and load; own choice, stated: the setpoint statistic):** speed and temperature: stratified
permutation test of the weighted mean Spearman ρ, two-sided, setpoint values shuffled among the setpoints of each
stratum (strata as D323), 9,999 permutations, p = (1 + b)/(1 + 9,999) (Phipson & Smyth 2010), Benjamini-Hochberg
over the 154 statistics per condition (q < 0.05); 95 % percentile bootstrap intervals from 9,999 resamples of the
strata. The test's ρ uses the setpoint (rpm_target, temperature_step), not the measured value, so whole setpoints
are the exchangeable units (housing temperature drifts within a setpoint; differs from the notebook's ρ by ≤ 0.008).
Load: no test; share of strata whose ρ has the sign of the weighted mean.
**Alternatives:** measured values in the test; cluster bootstrap over runs (9 units); p-values only.
**Consequences:** `results/correlation_tests.csv`; 148/154 statistics significant for speed, 147/154 for temperature,
so the intervals and effect sizes carry the result.

## D359 — Paper 1: correlation tests on the measured operating point (2026-12-09)
**Status:** Accepted
**Context:** D358 tested ρ with the setpoint values; the user prefers the measured values (closer to the real
conditions; the housing temperature drifts within a setpoint, in High Torq 150 at 60 kg by ~50 C in the last step).
**Decision (user):** the test statistic is the conditional ρ with the measured rpm and housing temperature (the
notebook's ρ); the null shuffles the setpoints' mean measured values among the setpoints of a stratum, each sweep
keeping its deviation from its setpoint's mean (own construction, so whole setpoints stay the exchangeable units).
Permutations, bootstrap, BH and load as D358.
**Alternatives:** setpoint values (D358).
**Consequences:** `correlation_tests.py`, `results/correlation_tests.csv` (same counts of significant statistics).

## D360 — Paper 1: measured speed in the label, strata by nearest setpoint (2026-12-09)
**Status:** Accepted
**Context:** D55 took the speed from the frequency-converter command (the measured rpm was unreliable on the old rig);
on this campaign the measured rpm is 7 rpm below the command (median; 12 % low at 100 rpm), ±10 rpm per sweep, and
lags one sweep at a setpoint change. Housing temperature drifts off its step (23 % of sweeps nearer another step).
**Decision (user):** for Paper 1, h_rel from the measured speed and housing temperature and the nominal load (the
load cell is not used: no reading at 150 kg, drift with temperature). Sweeps measured outside 50-3600 rpm are excluded
(D312's limits on the measured speed: 12 sweeps reading 0 rpm). Strata and setpoint units of the conditional analyses,
and the temperature hold-out folds: the speed setpoint and temperature step nearest to the measured values.
**Alternatives:** command speed (D55); load cell for 14/60 kg; strata by setpoints (D323); measured-value quantile bins.
**Consequences:** `export_sweeps.py` (rpm_measured, rpm_command), `common.py` (h_rel, speed_bin, temperature_bin),
`correlations.ipynb`, `correlation_tests.py`, `holdout.py`, `labels.ipynb`; 37,114 sweeps; all results to rerun.

## D361 — Paper 1: iso-film test settings (2026-12-09)
**Status:** Accepted; temperature dropped by D362
**Context:** D357's iso-film test needed a bin width; the user looked at h_rel per run (`labels.ipynb`).
**Decision (user: width; as D358/D359: the rest):** bins of 0.1 in ln h_rel within each run (about 42 per run; 325
bins with at least 10 sweeps and two speed bins, 99 % of the sweeps; the excluded bins are the ends of each run's
range, reached at one speed only). Weighted mean ρ with measured speed and with measured temperature inside the
bins; permutation test with the speed (temperature) bins as units, BH, bootstrap intervals as D358/D359. Reference:
the label itself through the same computation (+0.06 with speed, −0.10 with temperature: h_rel is not exactly
constant inside a bin).
**Alternatives:** width 0.05 (leakage +0.04), 0.2 (+0.11); continuous partial correlation on ln h_rel.
**Consequences:** `iso_film.py`, `results/iso_film.csv`; the across-run comparison is still to design.

## D362 — Paper 1: iso-film test with speed only (2026-12-09)
**Status:** Accepted
**Context:** D361 computed the iso-film ρ with speed and with temperature; inside a film bin the two are nearly the
same (speed and temperature rise together, ρ +0.97).
**Decision (user):** report only the iso-film ρ with speed, its test and interval (keep the paper clean); no ratios to
the conditional ρ.
**Alternatives:** both conditions (D361).
**Consequences:** `iso_film.py` computes speed only; `results/iso_film.csv`.

## D363 — Paper 1: LightGBM with tuned hyperparameters (2026-12-09)
**Status:** Accepted
**Context:** LightGBM ran with library defaults (D325) while ridge has its alpha chosen by cross-validation; the
paper's claim is a gap (both sensors vs one), so the single-sensor models must not be under-fitted by default settings.
**Decision (user: tune, nested, grouped folds; own choices: space and count):** per split seed, target and feature set
at 100 % labels, scikit-learn RandomizedSearchCV on the training sweeps only, 20 candidates (random_state 0), R²,
5 inner folds grouped by setpoint (run x speed bin x temperature bin; near-duplicate sweeps). Space over the parameters
LightGBM's tuning guide names: num_leaves 8-128, min_child_samples 5-199, learning_rate 0.01-0.3 (log),
n_estimators 100-500, colsample_bytree and subsample 0.5-1 (subsample_freq 1), reg_lambda 1e-3-10 (log); ranges own
choices around the defaults, capped for cost (one search ~6 min on 2 cores). Random splits first; hold-outs later if
the result calls for it.
**Alternatives:** defaults only (D325); larger spaces or early stopping; tuning once and reusing (leaks across splits).
**Consequences:** `lightgbm_tuned.py`, `results/lightgbm_tuned*.csv`. First search (seed 0, ln h_rel, both): inner
CV R² 0.949 (defaults 0.927), test R² 0.958 (defaults 0.936).

## D364 — Paper 1: SHAP summed per condition-profile cluster (2026-12-09)
**Status:** Accepted
**Context:** D357 planned SHAP of LightGBM summed by sensor, band and statistic; the user wants to compare what the
model uses with the pre-regression clusters (D347) instead.
**Decision (user: clusters; own choices, stated: sum, sensor share):** the tuned both-sensors LightGBM (D363) per
split and target, refitted on the training sweeps; TreeSHAP of the test sweeps (LightGBM pred_contrib). Per group the
mean over sweeps of |sum of the members' SHAP values| (SHAP is additive; a mean per feature would shrink with cluster
size because correlated members split the credit). Groups: the D347 clusters (same cut as correlations.ipynb, written
to results/clusters.csv), each also by its AE and UL members; and all AE vs all UL statistics. No band or statistic
sums.
**Alternatives:** sums by sensor, band and statistic (D357); redundancy clusters (feature-feature correlation); mean
SHAP per cluster.
**Consequences:** `shap_clusters.py`; `correlations.ipynb` writes `results/clusters.csv`; runs after
`lightgbm_tuned.py`.

## D365 — Paper 1: SHAP also for the single-sensor models (2026-12-09)
**Status:** Accepted
**Context:** D364 computed SHAP for the combined (both-sensors) model only.
**Decision (user):** SHAP also for the AE-only and UL-only models, each with its own tuned parameters (D363), summed
per cluster (their members) and per sensor as D364; shows whether a sensor relies on other statistics alone than in
the combined model.
**Alternatives:** combined model only (D364).
**Consequences:** `shap_clusters.py` loops over the three feature sets; outputs get a `features` column.

## D366 — Measured speed for the whole lubricant campaign (2026-12-10)
**Status:** Accepted
**Context:** D55 took the speed from the frequency-converter command because the measured rpm was unreliable on the
September rig. On the November rig it is reliable (D360's check), and D360 switched Paper 1 to it; the harness label
and the studies' speed covariates still used the command.
**Decision (user):** dataset `herning_lubricant` uses the measured speed (`telem_rpm_meas`) everywhere: the harness
labels (`herning_film`, κ) and exclusions (50-3600 rpm on the measured speed, as D360), and the speed covariate of
the studies. The September run (`herning`) keeps D55.
**Alternatives:** both datasets (departs from D55 where its reason holds); docs only, code later.
**Consequences:** `harness/labels.py` (`SPEED`, `herning_rpm`); `tests/test_herning_film.py`; Paper 1's
`export_sweeps.py` computes `rpm_command` itself; speed covariate in `studies/sensor_complementarity` (`cca.py`,
`correlations.ipynb`), `studies/shared_private/herning_features.py`; stored labels, caches and results of those
studies are from the command speed until rerun.

## D367 — OE microphones against AE and UL in Paper 1's pipeline (2026-12-11)
**Status:** Accepted; single-sweep AE/UL replaced by the visit means (D372)
**Context:** The scope files also hold OE captures from two microphones (machine, ambient; 80 kHz, 0.93 s, about one
per 5 min, not simultaneous with the sweeps). Do they carry the film-thickness information that AE and UL carry?
**Decision (user: grid, band range, split; own choices, stated: pairing, broadband):** Paper 1's 9 runs; each running
capture (D312, D360) paired with the sweep after it (`near_sweep`), kept when that sweep is in Paper 1's table at the same
setpoints; label and conditions from that sweep. Paper 1's 14 statistics over the whole signal at octave bands for all
four sensors: AE/UL from Paper 1's table; microphones 32 kHz (0.8 x Nyquist, as AE's top, D316) down 6 octaves to
0.5 kHz, broadband 0.5-32 kHz (AE's rule). Marginal Spearman's ρ with speed, temperature, load, h_rel; Paper 1's
random 80/20 split (seed 0), ridge (CV alpha) and LightGBM (defaults), all labels, h_rel and ln h_rel; each sensor alone.
**Alternatives:** 1/3-octave bands (for all four, or the microphones only); top 32 kHz down 5 octaves or UL's bands;
an explicit 60/20/20 split.
**Consequences:** `eda/herning/oe_microphone_eda.ipynb`; dataset card `herning_lubricant` (Open).

## D368 — OE microphones: matched duration for AE/UL, conditional correlations on small strata (2026-12-11)
**Status:** Accepted; the 9-sweep averaging superseded by D369
**Context:** In D367 a microphone capture lasts 0.93 s against a sweep's 0.1 s, and with one capture per ~5 min the
strata of Paper 1's conditional correlations (≥10 sweeps) are empty for temperature (5-8 pairs) and load (1-3).
**Decision (user: both additions, minimum 5, speed and temperature; own choices, stated: how to average):** AE and UL
also as two more datasets (`AE9`, `UL9`): per pair the mean of each Paper 1 statistic over the 9 sweeps (~0.93 s /
0.1 s) nearest in time to the partner sweep at the same run and setpoints, from Paper 1's table. Conditional
Spearman's ρ as Paper 1 (D322, D323) with strata of at least 5 pairs, for speed and temperature; load left out.
**Alternatives:** statistics over the concatenated signals of the 9 sweeps (sweeps are 12 s apart); Paper 1's minimum
of 10 (speed only); minimum 5 with load (25 strata, 131 pairs).
**Consequences:** `eda/herning/oe_microphone_eda.ipynb` (six datasets in every step).

## D369 — OE microphones: AE/UL averaged over the partner sweep's visit (2026-12-11)
**Status:** Accepted
**Context:** D368 averaged AE/UL over the 9 sweeps nearest the partner sweep at the same setpoints. Each setpoint pair
is visited twice per run (up and down ramp, 5 sweeps each). In 86 cases two captures fall on the two visits (172 of
1,427 pairs), and both got almost the same 9 sweeps, so almost the same AE/UL row and label ended up in training and test.
**Decision (user):** average over the sweeps of the partner sweep's own visit (consecutive sweeps at its setpoints in
Paper 1's table; 4-6 sweeps, 5 for 1,419 pairs, ~0.5 s); no sweep in two pairs (checked). Still one row per pair, mean of
statistics. Datasets renamed `AE_visit`, `UL_visit`.
**Alternatives:** sweeps as separate rows (about 9x more training rows than the microphones, and a test set of 0.1 s
rows; fair only if the microphone captures are also cut into 0.1 s pieces); a grouped split; dropping the 172 pairs.
**Consequences:** `eda/herning/oe_microphone_eda.ipynb`; D368's AE9/UL9 scores are not used.

## D370 — OE microphones: held-out temperature steps and loads (2026-12-11)
**Status:** Accepted
**Context:** On random splits (D367-D369) a sensor can score by recognising the operating point; the question is
whether the microphones still match AE/UL when a condition is unseen.
**Decision (user):** Paper 1's held-out schemes (D330, `holdout.py`: its `SCHEMES` and `fit_predict`, ridge with CV
grouped by temperature bin, LightGBM defaults) on the 1,427 pairs, each of the six datasets alone, all training labels,
both targets; scores of the pooled held-out predictions, all and per oil, and R² per fold.
**Alternatives:** probing speed and temperature; Paper 1's iso-film test (D357).
**Consequences:** `eda/herning/oe_microphone_eda.ipynb` (last section).

## D371 — OE microphones: probing the conditions, sensor combinations (2026-12-11)
**Status:** Accepted
**Context:** Whether the microphones' h_rel scores come from recognising the operating conditions, and whether
AE, UL and a microphone complement each other.
**Decision (user: both; own choices, stated: targets, sets):** (1) ridge and LightGBM for measured speed (rpm) and
housing temperature (°C), raw units, on the random split, each of the six datasets alone (Paper 1 has no condition
probes). (2) the singles and AE+UL, AE+mic, UL+mic, AE+UL+mic, features side by side, with AE = `AE_visit`, UL =
`UL_visit` (closest to a capture's duration) and mic = `mic_mch` (the user left the microphone open); random split and
both held-out schemes (D370), h_rel and ln h_rel; gain = R² of a combination minus that of its best member.
**Alternatives:** single-sweep AE/UL in the combinations; the ambient microphone; held-out schemes for the condition probes.
**Consequences:** `eda/herning/oe_microphone_eda.ipynb` (last section).

## D372 — OE microphones: AE/UL only from the capture's visit (2026-12-16)
**Status:** Accepted
**Context:** D367-D371 compared the microphones with single-sweep AE/UL (the partner sweep, 0.1 s) and with the
visit means (D369). The capture is recorded within the partner sweep's visit (same setpoints, seconds before it).
**Decision (user):** AE and UL are used only as the mean of each statistic over the sweeps of that visit (`AE_visit`,
`UL_visit`): the sweeps recorded at the same visit as the microphone capture. Single-sweep AE/UL dropped; four
datasets (AE_visit, UL_visit, mic_mch, mic_amb) in every step.
**Alternatives:** keeping single-sweep AE/UL as a reference (D367-D371).
**Consequences:** `eda/herning/oe_microphone_eda.ipynb`; results of the remaining datasets unchanged.

## D373 — OE microphones: SHAP grouped by sensor and by clusters of redundant statistics (2026-12-16)
**Status:** Accepted
**Context:** Single-statistic SHAP (Paper 1's TreeSHAP, D364) splits credit among correlated statistics, so a sensor
with many redundant statistics looks weaker than one with a single clean statistic. Paper 1 groups SHAP by its
condition-profile clusters (D347), but on the 1,427 microphone pairs the load and oil strata hold 1-3 pairs (D368).
**Decision (user):** cluster the 252 statistics of AE, UL and `mic_mch` by redundancy: distance 1 − |Spearman ρ| between
statistics over all pairs, Ward linkage (scikit-learn's recipe for correlated features), K by the highest mean silhouette
on the same distances over K = 2-12 (Paper 1's range). Group importance (D364's mean |sum of SHAP|) per cluster in the
singles AE, UL, mic and in AE+UL+mic, per sensor in AE+UL+mic, and per cluster and sensor within AE+UL+mic. Own
choices, stated: LightGBM with library defaults (D325) on the random split (seed 0); targets speed, temperature,
ln h_rel; sensor share = sensor importance / sum over the three sensors.
**Alternatives:** D347's profile reduced to speed and temperature (plus marginal load); both clusterings side by side.
**Consequences:** `eda/herning/oe_microphone_eda.ipynb` (last section). The silhouette still rises at K = 12 (0.28), so K
sits at the range's edge; a wider range would give more, smaller clusters.

## D374 — Shared-private study: capacity vs objective after step 2 (2026-12-17)
**Status:** Accepted
**Context:** Step 2 on Herning (D355) was negative: all blocks (16 numbers per sweep) 0.52 on ln h_rel, the untrained
encoder 0.57, ridge on the input's mean + SD (54 numbers) 0.84. Three candidate reasons: too few dimensions, a
cross-sensor objective that rewards speed, HSIC that does not bite.
**Decision (user: run it; settings own choices):** linear references on the same input summary, fitted on the
training sweeps: PCA to 4, 8, 16, 32 dimensions and 8 per sensor (capacity); CCA between the sensors' summaries for
the shared part (4 directions per sensor) and the top 4 principal components of each sensor's residual for the
private part (the JEPA's block sizes). Harness ridge, 100 % labels, test R² for ln h_rel, h_rel, speed,
temperature, load.
**Alternatives:** larger JEPA blocks directly; private part by within-sweep predictability (as synthetic.py).
**Consequences:** `studies/shared_private/diagnostic_capacity.py`, results/d374_diagnostic.csv; README.

## D375 — Shared-private study: step 2 with larger blocks (2026-12-18)
**Status:** Accepted
**Context:** D374: the JEPA's 4 + 4 blocks per sensor are the main limit (exact linear shared/private at 4 + 4 gives
0.52 on ln h_rel, as the JEPA; PCA-32 0.76, all 54 input numbers 0.84). More than four shared directions are strongly
correlated across the sensors (training canonical correlations 5th 0.69, 6th 0.62).
**Decision (user: sizes and order as suggested by Claude):** rerun step 2 with 8 shared + 12 private per sensor
(8 + 12 + 12 = 32 distinct dimensions, PCA-32's size). Block sizes are now command-line arguments of
`jepa_herning.py` (default 4 + 4, D355's file names); other sizes add `_c<k>p<k>` to the result files. Everything
else unchanged: D355's input (1/3-octave log power, 0.5 ms windows, Paper 1's ranges), per-window MLP with hidden
width 64, mean pooling, W-MSE, identity private predictor, HSIC, training. Done before, and separately from, the
temporal encoder (1×1 band mixing + 1D convolutions over windows, user 18 Dec), so a gain can be attributed to
capacity or to temporal structure (D263).
**Alternatives:** the temporal encoder first or both together (gain not attributable); other sizes (e.g. 6 shared);
a wider hidden layer (not changed: one refinement at a time).
**Consequences:** `jepa_herning.py` (block sizes as arguments); results/jepa_herning_third_wmse_c8p12*.csv; README.
Open before the temporal encoder: UL's 1/3-octave bands below about 10 kHz have bandwidth × window length below 1 at
0.5 ms (lowest band 0.08), so their per-window power is mostly estimation noise; fine for sweep means, not for
window-level structure. The UL grid (e.g. the 3.2 kHz bandwidth floor) is to be settled before that swap.

## D376 — Shared-private study: linear separation term (2026-12-18)
**Status:** Accepted
**Context:** D375 (8 + 12 blocks): c and p linearly near-identical in both sensors (top test canonical correlation
1.00), private blocks correlated across the sensors (up to 0.88), while the HSIC term ended at 0.048; the trained
blocks beat an untrained encoder of the same size by at most 0.04. Reading: HSIC with one Gaussian kernel over the
whole block (median bandwidth) does not register a few copied directions among 8-12.
**Decision (user: fix separation before the temporal encoder; the term and weight as suggested by Claude):** add
SEP_LIN × Σ_sensors ‖Ŵ_cᵀ Ŵ_p / (B − 1)‖²_F, with Ŵ_c, Ŵ_p the batch-whitened c and p (W-MSE's Cholesky whitening),
which is the sum of their squared canonical correlations over the batch (checked numerically; under independence
about K_SHARED·K_PRIVATE/B ≈ 0.37 at 8 × 12 and B = 256, not 0). HSIC kept for nonlinear dependence. SEP_LIN = 1
(own choice, as SEP). Switch `linsep` on the command line (`jepa_herning.py wmse 8 12 linsep`); the term is logged
in every run (column `lin`). Blocks 8 + 12, input and everything else as D375.
**Alternatives:** D-JEPA's mean squared linear cross-correlation of unwhitened blocks (scale-dependent); HSIC per
pair of dimensions or with several bandwidths; a larger SEP weight on HSIC alone.
**Consequences:** `jepa_herning.py`; results/jepa_herning_third_wmse_c8p12_linsep*.csv; README.

## D377 — Shared-private study: separation between the private blocks (2026-12-18)
**Status:** Accepted
**Context:** D376 separated c and p within each sensor (top canonical correlation 0.29), but the private blocks are
correlated across the sensors (p_AE ~ p_UL 0.92, 0.74, 0.59, ...) and speed is split over c and p (0.52 each, 0.94
together). Independence within a sensor does not keep cross-sensor content out of the private blocks.
**Decision (user: add the term; HSIC and linear as suggested by Claude):** with `privsep`, add between p_AE and p_UL
the same two terms used between c and p: normalised HSIC (weight SEP = 1, D341) and the sum of squared canonical
correlations over the batch (weight SEP_LIN = 1, D376; about K_PRIVATE²/B ≈ 0.56 under independence at 12 × 12,
B = 256). Reason for both: the model defines the private blocks as independent, nonlinear dependence included, and
one rule for every pair that must be independent; on Herning the linear term is expected to do most of the work
(whole-block HSIC barely acted, D375). Both terms logged in every run (`sep_pp`, `lin_pp`). Run:
`jepa_herning.py wmse 8 12 linsep privsep`; everything else as D376.
**Alternatives:** linear term only; also c_AE vs p_UL and c_UL vs p_AE (implied approximately when c_AE ≈ c_UL and
c ⊥ p within each sensor, so not added).
**Consequences:** `jepa_herning.py`; results/jepa_herning_third_wmse_c8p12_linsep_privsep*.csv; README.

## D378 — Shared-private study: nonlinear probe and saved embeddings (2026-12-18)
**Status:** Accepted
**Context:** After D377 the blocks reproduce the conditions about as well as ridge on the input mean + SD (speed
0.96 vs 0.97, temperature 0.87 vs 0.89, load 0.88 vs 0.90) and beat an untrained encoder of the same size by 0.06
on ln h_rel. h_rel is a deterministic function of speed, temperature, load and oil, so the question is whether the
front end is already the ceiling and the linear probe the limit (LightGBM on Paper 1's statistics: 0.94 on h_rel).
**Decision (user: run the check; probe settings from D325):** `jepa_herning.py` fits LightGBM (LGBMRegressor with
the library's defaults, random_state 0, as studies/sensor_complementarity/lightgbm_probe.py) next to the harness
ridge on every representation (blocks, untrained encoder, input mean + SD, Paper 1's statistics), label fraction and
target; column `probe` in the probe table; the information split stays on ridge. Sweep embeddings (trained and
untrained, train and test) are saved to `<stem>_embeddings.npz`, so later probes need no retraining. Run D377's
configuration again (`wmse 8 12 linsep privsep`), which overwrites its files with the same ridge numbers (up to
GPU nondeterminism) plus LightGBM.
**Alternatives:** tuned LightGBM (D363); kNN or an MLP probe.
**Consequences:** `jepa_herning.py`; README.

## D379 — Shared-private study: temporal encoder (2026-12-18)
**Status:** Accepted
**Context:** User (18 Dec): per-sensor encoder over bands × windows, a 1x1 band-mixing layer first, then standard 1D
convolutions over the windows; input masking with zeroed target windows and a mask channel for the within-sweep
private prediction. Built after the block size (D375) and separation (D376, D377) changes, one change at a time.
**Decision (user: the design and the go-ahead; Claude: the standard pieces):** with `temporal`, each sensor's encoder
is TS2Vec's official TSEncoder (external/ts2vec/models/encoder.py; its input projection is the 1x1 band mixing, then
10 dilated convolution blocks, hidden width 64, kernel 3, dropout 0.1 — TS2Vec's defaults), output K_SHARED +
K_PRIVATE per window; TS2Vec's own random latent masking off (mask='all_true'). Input per window: the bands plus a
mask channel (1 = masked). Context pass of the private loss: the target windows (TS-JEPA's random 70 % per sweep,
as before) zeroed and flagged; the target set's p and every other embedding (sweep means, shared block, evaluation)
from the unmasked sweep, as TS-JEPA's target encoder sees the whole series. Checked: masked windows have no effect on
the context pass. Losses stay at sweep level (D377), input stays D355's (Claude's suggestion, option 1: the band
mixing pools the noisy narrow UL bands; front end changed only if the temporal encoder shows UL is the limit),
blocks 8 + 12, training as before. Window-level losses (shared, private) are the next step, not part of this one.
**Alternatives:** TS2Vec's NaN path (zeroing after the projection, no mask channel); target from a context-zeroed
pass; a shallower plain convolution stack; UL with longer windows or fewer bands.
**Consequences:** `jepa_herning.py`; results/jepa_herning_third_wmse_c8p12_linsep_privsep_temporal*; README.

## D380 — Shared-private study: dropout off in the temporal encoder; split at 10 % labels (2026-12-18)
**Status:** Accepted
**Context:** D379: within-AE separation held in training (`lin` 1.05 for both sensors) but not at evaluation (c_AE ~
p_AE 0.97 on the test sweeps, 0.96 on the training sweeps and 0.97 in batches of 256, all in evaluation mode).
TS2Vec's TSEncoder applies dropout (0.1) to its output in training only; its noise is independent between c and p
and, after whitening, can hide their dependence in low-variance directions (explanation not tested yet; the rerun
tests it). Under LightGBM every representation reaches about 0.91 on ln h_rel (D378), so the film label cannot
judge the encoder; the user also wants the ridge at 10 % labels used.
**Decision (user):** the temporal encoder's output dropout is replaced by the identity (departs from TS2Vec's
default; checked: training and evaluation outputs now equal). The D379 run's files are renamed
`*_temporal_dropout*`; `temporal` now means without dropout. The information split (shared, unique AE, unique UL) is
computed from the ridge probes at 10 % as well as 100 % labels in every run; the probe tables already hold ridge at
1, 10 and 100 %.
**Alternatives:** keep the dropout and compute the separation terms on two passes; separation in evaluation mode.
**Consequences:** `jepa_herning.py`; results renamed; README.

## D381 — Shared-private study: window-level shared block (2026-12-18)
**Status:** Accepted
**Context:** User's two-scale aim (17 Dec): shared information also at window level (synchronous events). Build
order (D263): sweep c, p (done) → window shared → window private. The film label cannot judge this block (D378), so
it is judged by window-level diagnostics. Coupling in the input (D351, D353): weak on average (r(0) significant in 23
% of sweeps, median 0.055), cross peak at 0 to +0.5 ms at low speed, ball-pass-like modulation.
**Decision (user: go ahead; settings Claude's, own choices, simplest first):** with `window`, the encoder outputs a
third block w of K_WINDOW = 4 per window (own choice: weak coupling). It is used only as d_t = w_t − mean_t(w_t), its
deviation from the sweep mean, so it cannot hold the sweep's state, which c carries and which would make window
prediction trivial. Loss: AE's batch-whitened d at windows t−1, t, t+1 predicts UL's whitened d at t through a
learned linear map (1D convolution, kernel 3: ±0.5 ms covers the coupling peak), and the reverse; W-MSE whitening
over all windows of the batch (B × 200 rows); weight 1 as the sweep-level cross term; W-MSE only. No separation term
for w (its sweep mean is zero by construction, so it has no sweep-level dependence on c or p). Diagnostics: test
canonical correlations between d_AE and d_UL at lag 0 over all test windows (fitted on training windows) for the
trained and the untrained encoder and for the input's own deviations from the sweep mean (AE bands vs UL bands, the
linear reference); a probe on the window blocks' SD over windows per sweep and sensor (their activity).
**Alternatives:** window block as the deviation of c itself (no extra block); a wider lag window or a learned delay
(CardioState-JEPA); a separation term between d and the per-window c, p; more window dimensions.
**Consequences:** `jepa_herning.py`; results/..._temporal_window*; README.

## D382 — Shared-private study: position check for the window block (2026-12-18)
**Status:** Accepted
**Context:** D381 run: window-level test canonical correlations d_AE ~ d_UL 0.995, 0.989, 0.985, 0.982 for the
trained encoder, against 0.54, 0.14, 0.09, 0.08 for the input's own deviations and 0.32 for the untrained encoder;
the window loss fell from 1.04 to 0.04. Too high for noisy window powers. Suspected shortcut: TS2Vec's 10 dilated
layers reach the zero padding at the sweep's edges from every window, so the output can encode the window's
position; a function of position is identical in both sensors and survives subtracting the sweep mean.
**Decision (user: run the check; Claude: the check):** in the window diagnostics, also (1) canonical correlations of
d_AE with d_UL taken from the next sweep at the same window index (np.roll over sweeps), for trained, untrained and
input deviations: a pure position code stays high, synchronous events drop to about 0; (2) per sensor, the share of
the test deviations' variance explained by the window index alone (variance of the mean over sweeps at each index /
total). Checked on a planted code (four sine functions of position times a sweep amplitude, plus noise): another
sweep 0.89, position share 0.89. Test deviations saved in the embeddings file (`test_d_AE`, `test_d_UL`). No change
to the method; rerun `... temporal window`.
**Alternatives:** go straight to a fix (local receptive field and loss on interior windows only, or centring over
sweeps at each window index).
**Consequences:** `jepa_herning.py`; README.

## D383 — Shared-private study: local receptive field and interior windows for the window block (2026-12-18)
**Status:** Accepted
**Context:** D382 run: the window block is a position code. d_AE ~ d_UL 0.995 also with UL from another sweep,
window position explains 0.99 of its variance, every test sweep follows the same stepped curve. With depth 10 the
encoder's receptive field (8,189 windows) reaches the zero padding at both sweep edges from every window, so each
window can encode its position, which is identical in AE and UL. The input's own window deviations show real
coupling: 0.54 within the sweep, 0.04 across sweeps.
**Decision (user: depth 3 as suggested by Claude):** the temporal encoder uses depth 3 (TSEncoder's `depth`;
departs from TS2Vec's default 10): blocks 0..3 with two kernel-3 convolutions at dilation 2^i each, receptive field
61 windows (±30 windows, ±15 ms; covers one ball-pass period above about 520 rpm). The window block is used only on
the interior windows 30..169 (140 of 200), whose receptive field stays inside the sweep: its deviation is taken from
the interior windows' mean, and the window loss, the window-level canonical correlations (input deviations on the
same windows), the position check and the window-SD probe use these windows only. Checked: for interior windows the
encoder's output moves exactly with a shifted input (difference 0.0), an edge window's does not (0.17). Sweep-level
blocks still average over all 200 windows (a pure position code averages to a constant there). Runs with depth 10
(D380, D382) renamed `*_temporal_depth10*`; `temporal` now means depth 3. Rerun both `... temporal` (sweep level
with the new depth) and `... temporal window`.
**Alternatives:** depth 2 (±14 windows, 172 interior windows); subtracting the mean over sweeps at each window index
(leaves a code whose amplitude depends on the sweep); circular padding (the seam is a position marker shared by both
sensors).
**Consequences:** `jepa_herning.py`; results renamed; README.

## D384 — Shared-private study: checks of the window block (2026-12-18)
**Status:** Accepted
**Context:** D383: the window block's AE-UL test canonical correlations (0.81, 0.76, 0.75, 0.72) exceed the lag-0
input reference (0.56, 0.15), but the encoder sees ±30 windows of context and the reference none; and it is not
known what the shared content is.
**Decision (user: run the checks; settings Claude's):** (1) linear CCA between AE and UL input deviations (same
standardisation, interior windows, deviation from the interior mean) with each window's ±30 neighbours (all bands ×
61 lags; covariances accumulated over the training sweeps; ridge 1e-3 × mean variance), tested on the test sweeps
and against UL from another sweep. (2) Per test sweep the magnitude of the AE-UL cross-spectrum over the interior
windows (Hann, 14.3 Hz resolution) of the window block's first canonical pair and of the input's band-mean
deviations, normalised per sweep, averaged by measured speed (<1000, 1000-2000, ≥2000 rpm). Computed in a Claude
Science notebook from the saved test embeddings and the input files, not in `jepa_herning.py`.
**Results:** (1) 0.806, 0.756, 0.685, 0.684 (another sweep ≤ 0.036): the block matches linear-with-context on two
directions, exceeds it by 0.035-0.066 on two. (2) Block cross-power at the lowest bin (14.3 Hz) for every speed
range; input cross-power peaks near 3.8 × shaft frequency. The block holds slow common fluctuations, not the
ball-pass-like modulation.
**Correction (same day):** the cross-spectrum magnitude per sweep equals the product of the two amplitude spectra,
so it shows co-located power, not coupling. Recomputed as magnitude-squared coherence over the sweeps of each
speed range: the block's ball-pass component is coherent (0.66 at 157 Hz above 2000 rpm; input 0.20), though small
in power; the input's coherence is highest at the lowest bin (0.53-0.57 above 1000 rpm). Numbers in the README.
**Consequences:** README; figure window_block_cross_spectrum.png sent in chat (shows the product spectrum, not
coherence).
