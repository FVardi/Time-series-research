# HANDOFF — Paper 1 (AE/UL complementarity): film label, pipeline, probes, hold-outs (2026-12-08)

## GOAL
Fløderik (PhD, Aarhus University) is writing Paper 1: do passive acoustic emission (AE) and heterodyned ultrasound
(UL) carry complementary information about the lubrication condition of a ball bearing? This brief covers the label,
data pipeline, probes and hold-out tests built in this chat. (A separate HANDOFF.md from another chat covers the
feature analysis; read both.)

## CONTEXT
- Repo: `C:\Users\au808956\Documents\Repos\Time-series-research` (harness for SSL time-series research; rules in
  CLAUDE.md: standards by default, ask only where none exists, log user decisions in DECISIONS.md, minimal readable
  code). Raw data: `Documents\Data\AU Herning test rig\<date>\scope_<date>.h5`. Runs are made on the user's Windows PC
  (`uv run ...`, PowerShell); Claude works via device_bash on the mounted folders.
- Dataset `herning_lubricant` (November campaign): SKF SYJ25 hybrid B02; AE + UL at 5 MHz, 0.1-s sweeps, 4,273 per run;
  SP channel broken (not converted). UL is a heterodyned output (UE Ultra-Trak 750; little energy > 20 kHz).
  Temperature controlled/measured on the housing; steps 30, 40, 45 … 100 °C; rpm 0–3000; cool-down target 25 at the end.
- Runs used (slip ring connected, 8): Keratech 22 at 14/60/150 kg; Foodlube H1 Power 22 at 14/60/150 kg; Foodlube
  High Torq 150 at 14/60 kg. Keratech also has `_sliptwin` runs (slip ring lifted), not used. 33,001 labelled sweeps.
- Label (D309): relative Hamrock–Dowson minimum film thickness, geometry constant so
  h_rel = (η0·n)^0.68 · α^0.49 · F^-0.073, divided by its value at Keratech 22, 1000 rpm, 40 °C, 60 kg.
  η0 = ρ(T)·ν(T) (ASTM D341 through ν40, ν100); α* exponential in T through measured 50/80 °C values
  (Villamayor et al. 2023, Lubricants 11(2):55, Table 8: PARA#1 15.2/12.8, PAO4 13.2/11.0, PAO16 14.6/12.8 GPa⁻¹).
  rpm = VFD command × 59.5; load = run's nominal `test_parameters.expected_load_g`. Estimated: densities
  (860/830/850 kg/m³), thermal expansion 6.5e-4/K, Keratech ν100 = 4.1 cSt (harness value). Log target ln(h_rel) also used (D320).
- Features (D316, feature set `mssp_decimated`): decimate ×4 (scipy defaults, zero phase) → 1.25 MHz; octave bands
  halving from the top, AE 31.25–500 kHz (4), UL 0.625–20 kHz (5), plus broadband (AE 31.25–500, UL 0–20 kHz);
  14 MSSP statistics per band over the whole sweep → AE 70, UL 84 values per sweep.

## DECISIONS MADE (user)
- Campaign is its own dataset `herning_lubricant` (D311); exclusions: only cool-down + VFD off; 100 rpm and <38 °C kept (D312).
- Study: AE only / UL only / both; ridge (D316) and LightGBM library defaults (D325); 5 random 80/20 splits (D317);
  connected runs only; High Torq added (D318); log target + per-oil scoring (D320).
- Held-out tests (D330): leave-one-temperature-step-out (14 folds) and leave-one-load-out (3 folds = held-out runs).
- D99 withdrawn (D326): no committed tree needed for runs.
- Evidence for the paper (Claude's recommendation, user agreed): incremental test R² (both − single, spread over splits)
  as primary, conditional correlations as mechanism, CCA optional; drop variance partitioning / MMI-PID as headline.
- λ (absolute Λ) deferred; would need ball diameter, groove radii, contact angle, E′ (hybrid: ceramic balls + "1 steel
  ball"), ball load, combined roughness.

## CURRENT STATE / CLAIMS & CONFIDENCE
- Random splits, 100 % labels, LightGBM R² (h_rel): both 0.940, AE 0.872, UL 0.845; ln: 0.938/0.864/0.876; both best in
  5/5 splits, every budget, both probes, each oil — *established on random splits*.
- Ridge much lower (both 0.601 h_rel; 0.775 ln) → strongly nonlinear relation — *established*.
- Held-out temperature steps (LightGBM, ln): both 0.911, UL 0.824, AE 0.799; both best in all 14 folds, gap larger at
  30/100 °C — *established*.
- Held-out loads/runs (LightGBM, ln): both 0.476, AE 0.422, UL 0.263; 150 kg fold fails (load extrapolation, VG 22 only),
  60 kg: both ≈ AE; High Torq underpredicted ~1.4 h_rel when one of its 2 runs held out — generalisation across
  runs/loads *not established*; load and run are confounded.
- Mechanism (other chat's conditional Spearman ρ): AE tracks temperature at fixed speed/load/oil (62.5–125 kHz RMS ρ 0.86),
  UL little (max 0.62); both track speed and load — *argued*. CCA: shared directions follow speed/load/temperature, not
  film (max |r| ≈ 0.3) — *argued*.
- Commits: work appears committed (git log e3ebc41); verify with `git status`.

## KEY ARTIFACTS (paths)
- Label: `harness/film.py` (OILS, REFERENCE, relative_film_thickness); `harness/labels.py` (herning_film, herning_film_log,
  EXCLUSIONS); `windows.select` joins run_dataset/run_lubricant/run_extras.
- Features: `harness/features/mssp_decimated.py`; stored `data/derived/herning_lubricant/mssp_decimated.h5`;
  `scripts/derive_features.py ... --update` (copies stored rows, computes new captures only).
- Configs: `configs/datasets/herning_lubricant.yaml` (run list), `configs/mssp_herning_lubricant_{both,ae,ul}[_log][_split1-4].yaml`.
- Study `studies/sensor_complementarity/`: run_splits.ps1, collect.py, per_oil.py, lightgbm_probe.py, holdout.py,
  check_runs.py, run_all.ps1 (+ other chat's correlations.ipynb, information_split.py, cca.py, log_rms_probe.py);
  results in `results/` (summary.csv, per_oil_summary.csv, lightgbm_summary.csv, holdout_pooled.csv, holdout.csv).
- Recompute everything after new runs: `powershell -ExecutionPolicy Bypass -File studies\sensor_complementarity\run_all.ps1`
  (stops once to ask for the new run ID in the run list; then run correlations.ipynb by hand).

## OPEN ISSUES
- High Torq 150 kg run not yet recorded/converted (not in Data folder as of 2026-12-08).
- Run vs load confound; only one run per oil×load. Possible test (suggested, not confirmed): train on connected runs,
  test on Keratech lifted twins (unseen run, seen oil/load).
- Housing temperature ≠ contact inlet temperature; estimated oil properties; ridge split-seed-1 instability at small budgets.
- D-numbers are shared with other chats: always check the highest D in DECISIONS.md before adding one.

## NEXT STEPS
1. When the 150 kg High Torq run arrives: copy to Data folder, run run_all.ps1, add the run ID when asked, rerun; report results.
2. Decide (user) whether to run the sliptwin unseen-run test.
3. Presentation of results, conclusion, discussion for Paper 1.

## WORKING PREFERENCES
- Standards by default; ask only where no standard exists, one question at a time, after explaining the setup.
- Minimal, readable, commented code; never invent parameter values and present them as sourced.
- Simplest version first; refinements only when asked; extras for all methods or none.
- Figures only in notebooks with outputs cleared; user keeps own checklist and writes the results document.
- Short, direct answers; explain the maths when asked.
