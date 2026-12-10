# Sensor complementarity: do AE and UL carry complementary information? (D316-D319)

**Moved (D356):** Paper 1 now runs from `papers/paper1_ae_ul/` (one exported sweep table, no harness configs); this
folder is kept as it was and is no longer updated.

Held-out conditions (D330, `holdout_pooled.csv`, 100 % labels, LightGBM, ln h_rel / h_rel): unseen temperature
steps R² both 0.911 / 0.828, UL 0.824 / 0.648, AE 0.799 / 0.703; both is best in all 14 folds (gaps 0.06-0.14
inside, larger at 30 and 100 C). Unseen loads (= unseen runs) R² both 0.476, AE 0.422, UL 0.263 (ln h_rel); the
150 kg fold (extrapolation, VG 22 oils only) fails, at 60 kg both = AE, High Torq underpredicted by about 1.4 h_rel
when one of its two runs is held out.

Status: five splits on 8 runs done for both targets (D318, D320), with per-oil scores. At 100 % labels:
- h_rel: R² both 0.601 ± 0.023, UL 0.482 ± 0.014, AE 0.382 ± 0.013; gaps both − UL +0.119 ± 0.013, both − AE
  +0.218 ± 0.025, 5 of 5 splits (also at 10 %).
- ln h_rel: R² both 0.775 ± 0.006, UL 0.649 ± 0.007, AE 0.600 ± 0.006; gaps +0.126 ± 0.005 and +0.175 ± 0.007, 5 of 5.
- Per oil, MAE in h_rel units (both; h_rel / ln target): Keratech 0.42 / 0.20, Hi-Power 0.47 / 0.21, High Torq
  0.81 / 1.00; High Torq is underpredicted (mean error -0.50 / -0.70). Both beats each sensor in every oil.
- Split 1 is unstable at small budgets: at 1 % (h_rel; both, UL) and at 10 % (ln target; both, UL) a few High Torq
  test sweeps get extreme predictions. Not looked into yet.
- LightGBM (D325), 100 % labels: R² h_rel both 0.940 ± 0.003, AE 0.872 ± 0.010, UL 0.845 ± 0.005; ln h_rel both
  0.938 ± 0.002, UL 0.876 ± 0.002, AE 0.864 ± 0.004. Both beats each sensor in 5 of 5 splits at every budget and
  target (gaps 0.06-0.15). MAE in h_rel units 0.185 (ridge 0.537); High Torq R² 0.92, mean error -0.15. No
  instability at small budgets.
Earlier, on the six VG 22 runs only (D316, one split): R² both 0.931, UL 0.859, AE 0.819.

Data: `herning_lubricant`, the eight slip-ring-connected runs (Keratech 22 and Foodlube Hi-Power 22 at 14/60/150 kg,
Foodlube High Torq 150 at 14/60 kg; D318),
33,001 labelled sweeps; label: relative film thickness (D309). Features: the 14 MSSP statistics per octave band
over whole sweeps after decimation by 4 (`mssp_decimated`, D316): AE 70, UL 84.

1. **Probes over five splits** (D317): ridge on AE only, UL only and both, at 1/10/100 % labels, for random 80/20
   splits with seeds 0-4. Seed 0 is the standard run (`configs/mssp_herning_lubricant_{both,ae,ul}.yaml`); seeds 1-4
   are `configs/mssp_herning_lubricant_{v}_split{s}.yaml`. Run them and collect:

       powershell -ExecutionPolicy Bypass -File studies\sensor_complementarity\run_splits.ps1

   `collect.py` writes `results/splits.csv` (one row per split, feature set, label fraction) and
   `results/summary.csv` (mean and SD over the splits; paired gaps both − AE and both − UL, with how many splits are
   positive). CPU only, minutes per config.
   **Log target** (D320): the same 15 configs with ln(h_rel) as target (`_log`, `labels: herning_film_log`);
   `run_splits.ps1` runs both targets.
3. **Per oil** (D320): `per_oil.py` refits each run's ridge exactly as `evaluate.py` and scores the test sweeps per
   oil (R² within the oil, MAE and mean error in h_rel units for both targets): `results/per_oil.csv`,
   `results/per_oil_summary.csv`. Run last by `run_splits.ps1`.
4. **Correlations** (D317, D321): `correlations.ipynb`, Spearman's ρ of every statistic with speed, temperature, load
   and the relative film thickness, over all the study's labelled sweeps (`results/correlations.csv`); and the
   conditional ρ with each of speed, temperature and load while all the others and the oil are held constant
   (D322, D323; `results/conditional_correlations.csv`), and for oil the Kruskal-Wallis ε² within strata of fixed
   speed, temperature and load (D345; column `oil_epsilon2`); per oil, with the share of strata agreeing in sign
   (D324; `results/conditional_by_oil.csv`). For looking only. Clear outputs before committing (D100).

3. **Information split** (D319, D327): `information_split.py`, after `run_splits.ps1` and `lightgbm_probe.py`. From
   the three test R² per probe (ridge, LightGBM), target, split, label fraction and oil (all sweeps and within each
   oil): variance partitioning (unique AE, unique UL, shared, unexplained; R² units) and a Gaussian partial information
   decomposition with MMI redundancy (bits). No new fits; writes `results/information_split.csv` and
   `results/information_split_summary.csv`.

       uv run python studies/sensor_complementarity/information_split.py

4. **CCA between the sensors** (D319): `cca.py`, after `run_splits.ps1`. Per split seed: PCA per sensor to 99 % of
   the training variance, CCA on the training sweeps; on the test sweeps the canonical correlations and each canonical
   variate's r with speed, temperature, load and h_rel; writes `results/cca_pairs.csv`. Structure coefficients (each
   statistic's correlation with its variate; signs aligned across splits, D329): `results/cca_structure.csv`.
   Seconds per split.

       uv run python studies/sensor_complementarity/cca.py

6. **LightGBM** (D325): `lightgbm_probe.py` fits LightGBM (library defaults) instead of ridge on the same statistics
   and label subsets, both targets, all splits and budgets, scored per oil like `per_oil.py`: `results/lightgbm.csv`,
   `results/lightgbm_summary.csv`; prints LightGBM next to ridge. Needs `uv sync` once (new dependency).

       uv run python studies/sensor_complementarity/lightgbm_probe.py

7. **Ridge with log RMS** (D328): `log_rms_probe.py` refits ridge as `per_oil.py`, but with ln of the 11 RMS
   statistics (recovered from each run's stored representations and `standardisation.json`); both targets, all
   splits and budgets, per oil: `results/log_rms.csv`, `results/log_rms_summary.csv`. Run before
   `information_split.py`, which reads it as probe `ridge_log_rms`.

       uv run python studies/sensor_complementarity/log_rms_probe.py

7. **Held-out conditions** (D330): `holdout.py` holds out each temperature step (14 folds, across all runs; 30 and
   100 °C are extrapolation) and each load (14/60/150 kg; load varies between runs, so these are held-out runs), and
   fits ridge (alpha on folds grouped by temperature step) and LightGBM on AE, UL and both, both targets, all budgets.
   `results/holdout.csv` (per fold, overall and per oil), `results/holdout_pooled.csv` (pooled over a scheme's folds);
   prints the pooled R² and the gaps both − AE, both − UL. About half an hour on CPU.

**When a new run arrives** (e.g. High Torq at 150 kg): copy it into `Documents/Data/AU Herning test rig/` and run

    powershell -ExecutionPolicy Bypass -File studies\sensor_complementarity\run_all.ps1

It converts the new file, stops and names the run ID if a slip-ring-connected run is not in
`configs/datasets/herning_lubricant.yaml` yet (add it there and start again), adds only the new sweeps to the stored
features (`derive_features.py --update`), and reruns every probe, the information split, the CCA and the hold-outs.
Then run `correlations.ipynb` by hand.

Notes:
- The label is a function of speed, temperature, load and oil (D309), so neither the probes nor steps 3-4 can tell
  film sensing from condition sensing; that needs held-out oils or a comparison with probes for the conditions
  (not done).
- Load varies only between runs (three values, two runs each), so its correlations compare runs and include
  anything else that differs between them.
- Not done yet (user, 2026-12-02): probing speed, temperature and load; breakdown per oil and load.
