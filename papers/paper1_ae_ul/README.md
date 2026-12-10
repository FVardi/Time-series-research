# Paper 1: do AE and UL carry complementary information about the lubricant film? (D356)

Everything for the paper in one place. Every analysis starts from one exported table of sweeps; only
`export_sweeps.py` uses the harness. The earlier study (`studies/sensor_complementarity/`) is where this came from;
this folder reproduced its numbers exactly on its 8 runs with the D309 label and the command speed, before D360
(checked 2026-12-09: ridge and LightGBM on the random splits and hold-outs, correlations, conditional correlations and
ε², to 1e-11 or better).

Data: Herning lubricant campaign, the 9 slip-ring-connected runs (`common.RUNS`): Keratech 22, Foodlube Hi-Power 22
and Foodlube High Torq 150 at 14, 60 and 150 kg (High Torq 150 kg added, 2026-12-08 run). One sweep = 0.1 s at
5 MHz; cool-down, VFD off and measured speed below 50 rpm excluded (D312, D360). Features: 14 MSSP statistics per band after decimation by 4, AE
broadband + 4 octaves, UL broadband + 5 octaves: 154 per sweep (D316). Label: relative Hamrock-Dowson minimum film
thickness h_rel and ln h_rel (`film.py`, D309 with the oil properties of D352; written up in
`report/chapters/hamrock_dowson_calculation.tex`), from the measured speed and housing temperature and the nominal
load (D360). Strata of the conditional analyses: the speed setpoint and temperature step nearest to each sweep's
measured values (D360).

## Steps (from the repository root)

All scripted steps in order, with a log in `results/run_all.log`: `powershell -ExecutionPolicy Bypass -File
papers\paper1_ae_ul\run_all.ps1` (see its header to run it in its own window).

0. **Export the sweeps** (after new runs: convert them and update the stored features first, as the study's
   `run_all.ps1` steps 1-3):

       uv run python papers/paper1_ae_ul/export_sweeps.py

   Writes `data/derived/herning_lubricant/paper1_sweeps.parquet` (one row per sweep: run, oil, load, measured and
   commanded rpm, setpoints, housing temperature, 154 statistics) and `paper1_sweeps.json` (git commit, runs, rows).
1. **Correlations** (`correlations.ipynb`): Spearman ρ of every statistic with speed, temperature, load and h_rel;
   conditional ρ within strata (D321-D323); oil ε² (D345); clustering and PCA of the condition profiles (D347).
   Writes `results/correlations.csv`, `results/conditional_correlations.csv`, `results/clusters.csv`. Clear outputs before committing (D100).
   **Tests of the conditional correlations** (D357-D360): `uv run python papers/paper1_ae_ul/correlation_tests.py`
   -> `results/correlation_tests.csv`: speed and temperature, stratified permutation test of the weighted mean ρ with
   the measured conditions (the setpoints' mean values shuffled within strata, 9,999 permutations, Benjamini-Hochberg
   over the 154 statistics) and bootstrap intervals over strata (9,999); load, the share of strata with the mean's
   sign. Under a minute.
   **Labels per run** (`labels.ipynb`): h_rel against sweep number and its histogram, per run.
   **Iso-film test** (D357, D361, D362): `uv run python papers/paper1_ae_ul/iso_film.py` -> `results/iso_film.csv`: within each
   run, bins of 0.1 in ln h_rel; per statistic the weighted mean ρ with speed inside the bins, tested
   and with intervals as the correlation tests; reference row `ln h_rel` (what a perfect film follower would get).
   About two minutes.
2. **Ridge and LightGBM on random splits** (D317, D320, D325): `uv run python papers/paper1_ae_ul/random_splits.py`
   -> `results/random_splits.csv`, `results/random_splits_summary.csv` (per oil, paired gaps both - AE/UL).
   **LightGBM tuned** (D363): `uv run python papers/paper1_ae_ul/lightgbm_tuned.py` -> `results/lightgbm_tuned.csv`,
   `results/lightgbm_tuned_summary.csv`: per split, target and feature set a random search (20 candidates) on the
   training sweeps with inner folds grouped by setpoint, at 100 % labels; the both - AE/UL gaps after tuning. About
   6 minutes per search on 2 cores, 30 searches (fewer minutes with more cores).
3. **Held-out temperature steps and loads** (D330): `uv run python papers/paper1_ae_ul/holdout.py`
   -> `results/holdout.csv`, `results/holdout_pooled.csv`. About half an hour on CPU.
4. **SHAP per cluster** (D357, D364, D365; after `lightgbm_tuned.py` and `correlations.ipynb`, which writes
   `results/clusters.csv`): `uv run python papers/paper1_ae_ul/shap_clusters.py` -> `results/shap_clusters.csv`,
   `results/shap_clusters_summary.csv`, `results/shap_features.csv`: the tuned LightGBM (both sensors, AE only, UL
   only) per split and target, TreeSHAP on the test sweeps, summed per condition-profile cluster (in the combined
   model also by AE and UL members) and per sensor; mean and SD over the splits. About 15 minutes on 2 cores.

Parked (user, 2026-12-09): the iso-film comparison across runs (other oil or load at the same film and speed). A
rank effect size (ε²) does not work there (two tight clusters per stratum separate fully even for the label itself);
the candidate is interpolating each run's statistic along ln h_rel at fixed speed and comparing the runs at equal film
in percentile points.

## Files

| File | What |
|---|---|
| `common.py` | runs, seeds, budgets, feature sets, targets; `load_sweeps()` (table + h_rel) |
| `film.py` | the label: copy of `harness/film.py` (D352) with the ASTM D341 function; change both together |
| `export_sweeps.py` | step 0, the only harness user |
| `correlations.ipynb` | step 1 |
| `correlation_tests.py` | step 1, tests and intervals |
| `labels.ipynb` | the label per run (for the iso-film bins) |
| `iso_film.py` | step 1, iso-film test |
| `random_splits.py` | step 2 |
| `lightgbm_tuned.py` | step 2, LightGBM with tuned hyperparameters |
| `shap_clusters.py` | step 4, SHAP per cluster and sensor |
| `holdout.py` | step 3 (imports the split helpers and scores from `random_splits.py`) |

Notes:
- The label is a function of speed, temperature, load and oil, so the probes alone cannot tell film sensing from
  condition sensing; the iso-film test (D357) addresses this.
- Load and oil vary only between runs (one run per oil and load), so their effects include anything else that
  differs between runs (mounting, day).
- Within each temperature step the speed goes up from 100 to 3000 rpm and back down (5 sweeps per speed each way).
- High Torq 150 at 60 kg: in the last step (target 100 C) the housing temperature fell from about 95 to 43 C during
  the down-ramp; h_rel follows the measured temperature, but those sweeps belong to the 100 C setpoint.
- Loads are nominal (D360); the load cell is not used (no reading at 150 kg; it drifts with temperature).
- The measured speed lags one sweep at a setpoint change (the first sweep of a setpoint reads the previous speed);
  binning puts such sweeps with the speed they ran at.
- Ridge at small budgets on split 1 gives a few extreme predictions (MAE in h_rel units explodes for the log target);
  known from the study, not looked into.
