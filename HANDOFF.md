# HANDOFF — Paper 1: AE/UL sensor complementarity, Herning lubricant campaign (2026-12-08)

## GOAL
Fløderik (PhD, Aarhus University) is writing Paper 1: do passive acoustic emission (AE) and heterodyned ultrasound (UL)
carry complementary information about a lubrication film label? Current task: a more elaborate feature analysis
(conditional correlations with every operating condition → significance tests → clustering of features by condition,
contrasting AE and UL).

## CONTEXT
- Repo: C:\Users\au808956\Documents\Repos\Time-series-research (Windows, `uv run python ...`). Reached through the device
  bridge as $HOME/mnt/Time-series-research. The bridge VM has pandas/numpy/matplotlib/pdflatex but NO scipy, sklearn
  or h5py: Claude cannot run the study on real data; the user runs it. Lockfile pins pandas 3.0.6, numpy 2.5.3,
  scipy 1.18.1 (pandas 3: groupby.apply drops the grouping column; test code against these versions, e.g. in a venv
  in the cloud container).
- Repo rules (CLAUDE.md): standards by default; ask only where none exists (explain setup first, recommend, one
  question at a time); log user choices/departures in DECISIONS.md (check highest D-number first; entry in template +
  index line); minimal commented code; simplest version first; don't edit the user's checklist in report/; notebooks
  committed with outputs cleared (D100).
- Data (`herning_lubricant`): 8 runs — Keratech 22 and Foodlube H1 Power 22 at 14/60/150 kg, Foodlube High Torq 150
  at 14/60 kg (150 kg run not recorded yet). 33,001 sweeps of 0.1 s. Within a run: speed setpoints 100–3000 rpm ×
  14 temperature steps (30, 40, 45, …, 100 °C); load and oil change only between runs (run = mounting/day).
- Label: relative Hamrock–Dowson film thickness h_rel (D309), also ln h_rel (D320). Deterministic in speed,
  temperature, load, oil.
- Features (D316): 14 MSSP statistics per band after decimation by 4; AE broadband 31.25–500 kHz + 4 octaves (70),
  UL 0–20 kHz + 5 octaves from 0.625 kHz (84).
- Study folder: studies/sensor_complementarity/ (README.md lists every step and script); results in results/*.csv.

## DECISIONS MADE
- Paper 1 = complementarity only, no SSL (user). Probes: ridge, ridge with log RMS (D328), LightGBM defaults (D325).
- Splits: random 80/20 seeds 0–4 (D317); held-out temperature step / held-out load (D330).
- Information split for all probes and per oil (D327); CCA structure coefficients + sign alignment (D329).
- Report: chapter report/chapters/herning_results.tex holds ONLY section headings and 10 generated tables with
  captions; user writes all prose himself (user). D269: no generated results document; numbers copied from CSVs.
- D345 (user): oil as 4th condition — Kruskal–Wallis ε² = H/(n−1) (= η² on ranks) across oils within strata of fixed
  speed setpoint, temperature setpoint and load; user assumes runs do not degrade the bearing.

## CURRENT STATE
- Done and in report: random splits, per oil, information split, held-out temperature/load, single-statistic
  correlations, CCA.
- correlations.ipynb: conditional Spearman ρ for speed, temperature (strata within one run) and load (strata = 2–3
  runs of one oil) (D321–D324); new oil cells (D345) after the conditional-ρ cell. First version crashed
  (`KeyError: "['sensor'] not in index"`, pandas 3 groupby.apply); fixed and tested on synthetic data with the
  pinned versions. User has NOT yet confirmed a successful real run; oil results not seen yet. Writes column
  `oil_epsilon2` in results/conditional_correlations.csv.
- HANDOFF.md (this file) is new and untracked.

## KEY ARTIFACTS
Run the notebook (repo root):
    uv run --extra eda jupyter nbconvert --to notebook --execute --inplace studies/sensor_complementarity/correlations.ipynb
Other study commands: run_all.ps1 (reruns everything as runs arrive), log_rms_probe.py, information_split.py, cca.py.
Report tables were built by a throwaway script (not in repo) from: per_oil[_summary].csv, log_rms[_summary].csv,
lightgbm[_summary].csv, information_split_summary.csv, holdout[_pooled].csv, correlations.csv,
conditional_correlations.csv, conditional_by_oil.csv, cca_pairs.csv, cca_structure.csv.

## CLAIMS & CONFIDENCE
- Both sensors beat each single sensor for all probes in random splits (gain 0.06–0.25 R²) and in all 14 held-out
  temperature folds (LightGBM; ridge on ln h_rel) — established (results CSVs).
- Shared-part size and which sensor is "more unique" depend on the probe/target — established.
- Held-out loads: R² ≈ 0.5 (ln h_rel), complementarity inconsistent; High Torq underpredicted 1.0–1.5 — established;
  cause = run/mounting differences + 150 kg extrapolation + one High Torq run left — argued.
- CCA shared directions follow speed, load, temperature; temperature pair = impulsiveness stats on both sensors —
  established.
- Temperature may be confounded with time within a run (steps run in order) — suspected, not checked.

## OPEN ISSUES
- Significance (suggested, not confirmed): only speed and temperature are testable (units = setpoints). Proposed:
  permutation within strata shuffling whole setpoints (keep ~10 repeated sweeps together), test statistic = weighted
  mean ρ, Benjamini–Hochberg over 154 statistics, bootstrap intervals over strata as the main effect-size result.
  Load and oil: unit is the run (2–3 per stratum; Spearman over 3 values cannot reach p < 0.05; strata reuse the
  same 8 runs) → no honest significance test; report sign consistency (D324) instead.
- Clustering (suggested, not confirmed; user said "might"): (a) hierarchical clustering of statistics by their
  conditional-effect profile (ρ speed, ρ temp, ρ load, ε² oil), then AE/UL composition per cluster — recommended
  first; (b) clustering by within-stratum feature–feature correlation (redundancy groups).
- High Torq 150 kg run missing; all numbers change when added. Optional: script to regenerate report tables.
- Ridge 1 % labels unstable (split 1).

## NEXT STEPS
1. Get the user's result of the fixed oil cells (ε² per sensor, top statistics); fix anything that fails.
2. Ask the user to confirm the significance plan above; then implement in correlations.ipynb with a D-entry.
3. Then clustering option (a), with a D-entry.

## WORKING PREFERENCES
Often on mobile: concise, lead with the answer. Mathematician (information theory background); wants understanding
and honest assessments; explain setup before asking; one question at a time; standards by default; never present own
choices as from a paper; never fabricate. Writes report descriptions himself — give sections/tables only. Asks for
plain explanations of procedures (how splits/CV work) — answer concretely with examples.
