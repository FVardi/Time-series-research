# UCR / UEA archives: screening for periodic structure and spectral class information

Our own screening (2026-11-19), not a benchmark; measures and thresholds are our choices.
`spectral_screen.py` reads the .ts files in `C:/Users/au808956/Documents/Data/raw/ucr_archive/` and `C:/Users/au808956/Documents/Data/raw/uea_archive/` and writes
`spectral_screen.csv` (one row per dataset). `tsc_dataset_table.json`: the dataset table of
timeseriesclassification.com (`JSON/datasetTable.json`, downloaded 2026-11-19), source of the `Type` column.

    uv run python eda/ucr_uea/spectral_screen.py C:/Users/au808956/Documents/Data/raw eda/ucr_uea/spectral_screen.csv

Measures (see the script's docstring): `acf_peak` (highest autocorrelation after the first zero crossing, lags
up to half the length), `periodic_frac` (share of training series with `acf_peak` ≥ 0.5), `cycles`,
`flatness`, `low_share` (power share of the lowest 5 % of frequencies), and nearest-centroid test accuracy on
32 log band powers (`spec_acc`, phase dropped) against the same on the raw values (`raw_acc`) and the
majority class (`majority`).

## Findings (2026-11-19)
- All 158 datasets are classification (both archives are classification archives). 157 screened; UEA
  InsectWingbeat not (200 channels of 2–22 values per case, too short for the measures).
- Most series hold one event or one shape, not a repeating signal: median `periodic_frac` is 0 for every type
  except HEMODYNAMICS and AUDIO. IMAGE (32 datasets) are outlines of shapes turned into series and SPECTRO
  (13) are spectra over wavelength: their x-axis is not time, so a spectrum of them is not a spectral content
  in the physical sense.
- Periodic (`periodic_frac` ≥ 0.3) and physical time series: FordA, FordB (engine noise), UEA Epilepsy and
  BasicMotions (wrist / body motion), PigArtPressure, PigCVP (blood pressure, heartbeats), RefrigerationDevices
  (power use), Phoneme (audio), ShakeGestureWiimoteZ; ACSF1 is periodic at a period of 4 samples (power
  readings of appliances). Adiac, DiatomSizeReduction, SwedishLeaf, Car are image outlines (a closed contour
  repeats once per revolution).
- The spectrum alone separates the classes at least as well as the raw values, and well above the majority
  class, on: BasicMotions, Plane, Trace, Epilepsy, TwoLeadECG, GunPointOldVersusYoung, BirdChicken,
  CinCECGTorso, ECGFiveDays, SonyAIBORobotSurface1, CharacterTrajectories, PigArtPressure, SpokenArabicDigits,
  OSULeaf, Car, DistalPhalanxTW, ToeSegmentation2, ShakeGestureWiimoteZ, MelbournePedestrian,
  PickupGestureWiimoteZ, PigCVP, PigAirwayPressure.
- Lengths: 33 datasets shorter than 100 samples, 71 between 100 and 499, 53 of 500 or more.
