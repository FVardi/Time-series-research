# Herning lubricant campaign (AU, November 2026) — own data, provisional

**Source:** `Documents/Data/AU Herning test rig/<date>/scope_<date>.h5`, campaign `lubricant-endurance-2026-11`
(D311): SKF SYJ25 hybrid B02; Keratech 22 at 14/60/150 kg, each also with the slip ring lifted (`_sliptwin`,
`test_parameters.slip_ring`); Foodlube Hi-Power 22 at 14/60/150 kg; Foodlube Hi-Torque 150 (`Foodlube High Torq 150` in the metadata) at
14/60 kg (2026-11-24, 2026-12-01), 150 kg to come. Per run
4,273 sweeps of 0.1 s; AE and UL at 5 MHz as 16-bit codes; the SP channel is broken and not converted.
rpm swept 0–3,000 at temperature steps 30, 40, 45, …, 100 °C (housing). Status `provisional` (D7).
**Conversion:** `scripts/convert_herning_lubricant.ps1` (one `convert_herning.py` call per file).

## Target
`labels: herning_film` (D309): relative Hamrock–Dowson minimum film thickness from the measured rpm (D366; the
September run keeps the VFD command × 59.5, D55),
housing temperature, the run's oil and nominal clamp load (`harness/film.py`). Oil properties (D352): α_film of a
proxy base oil (Villamayor et al. 2023) with Roelands' temperature shape; densities from the SDS; Keratech ν₁₀₀
from VI 100. κ (`labels: herning`) also works.
Excluded sweeps: cool-down (temperature target 25) and measured rpm outside 50–3,600 (VFD off; D312, D366); 100 rpm
and < 38 °C are kept (D312).

## Sample rate
AE and UL both downsampled by 4 to 1.25 MHz (D314), inside the feature set; the canonical data stay at 5 MHz.

## Inputs (D316)
Feature set `mssp_decimated`: per sweep, each channel decimated by 4 (D314; `scipy.signal.decimate` defaults), then
the broadband set and octave bands (AE 31.25–62.5, 62.5–125, 125–250, 250–500 kHz, so the top edge is the decimation
filter's passband edge; UL 0.625–1.25, …, 10–20 kHz; UL is heterodyned, D310), order-5 zero-phase Butterworth, and
the 14 MSSP statistics over the whole sweep → (1, 154) per sweep (AE 70, UL 84). Stored in
`data/derived/herning_lubricant/mssp_decimated.h5`.

## Evaluation (first study: sensor complementarity, D316)
- Runs: slip ring connected only (eight runs: Keratech 22 and Hi-Power 22 at 14/60/150 kg, High Torq 150 at 14/60 kg;
  D318); 33,001 labelled sweeps.
- Split: random 80/20 of the labelled sweeps, one fixed draw (as D169).
- `raw` on the statistics (AE only, UL only, both): `ridge` and floor_mean, R² and MAE, label budgets 1/10/100 %
  (as D170). Configs `mssp_herning_lubricant_{both,ae,ul}.yaml`.

## Open
- OE microphones (two, 80 kHz, ~160 captures per run, not simultaneous with the sweeps): compared with AE/UL in Paper 1's pipeline in `eda/herning/oe_microphone_eda.ipynb` (D367-D373); not a harness input.
- Windowed per-band RMS as the SSL input (later).
- The label is a function of oil, temperature, rpm and load: options to separate lubrication from operating point
  (probing rpm and temperature, temperature hold-out) are not built.

History: D309, D311, D312, D314, D316, D318, D352, D367, D368, D369, D370, D371, D372, D373.
