"""Convert UCR / UEA archive datasets (.ts files) to the canonical format (D275).

Usage (from the repo root): the archive folder root, the canonical root, then dataset names (default: the
nine of D275 and UWaveGestureLibrary, D276):
    uv run python scripts/convert_ucr_uea.py C:/Users/au808956/Documents/Data/raw data/canonical
    uv run python scripts/convert_ucr_uea.py C:/Users/au808956/Documents/Data/raw data/canonical FordB BasicMotions
Datasets already converted are skipped.
"""

import os
import sys

from harness.data import canonical, ucr_uea

# The periodic physical datasets chosen from the screening (eda/ucr_uea/README.md; D275).
SUBSET = ["FordB", "ACSF1", "PigArtPressure", "PigCVP", "RefrigerationDevices", "Phoneme", "ShakeGestureWiimoteZ",
          "Epilepsy", "BasicMotions",
          "UWaveGestureLibrary"]  # D276: instead of TF-C's Gesture
# Physical sensor recordings chosen by the user's rule (eda/ucr_uea/physical_select.py, physical_candidates.csv; D299).
SUBSET += ["Computers", "ElectricDevices", "FreezerRegularTrain", "HouseTwenty", "LargeKitchenAppliances", "PowerCons",
           "ScreenType", "SmallKitchenAppliances", "AtrialFibrillation", "CinCECGTorso", "ECG200", "ECGFiveDays",
           "NonInvasiveFetalECGThorax1", "TwoLeadECG", "FingerMovements", "HandMovementDirection", "SelfRegulationSCP1", "SelfRegulationSCP2",
           "EOGHorizontalSignal", "InsectEPGRegularTrain", "Cricket", "ERing", "GunPoint", "GunPointAgeSpan",
           "Libras", "NATOPS", "RacketSports", "ArticularyWordRecognition", "Haptics", "InlineSkate",
           "ToeSegmentation1", "ToeSegmentation2", "Worms", "Earthquakes", "Lightning2", "Lightning7",
           "MoteStrain", "SonyAIBORobotSurface1", "SonyAIBORobotSurface2", "StarLightCurves", "Trace", "Wafer"]


def convert(raw_root, root, names=None):
    for name in names or SUBSET:
        archive, folder = ucr_uea.find(raw_root, name)
        ds = ucr_uea.dataset_id(archive, name)
        if os.path.exists(canonical.run_dir(root, ds, ds)):
            print(f"skip {name} ({ds} exists)")
            continue
        tables, signals = ucr_uea.read(folder, archive, name)
        print(f"Converting {archive} {name} -> {ds} ({len(tables['captures'])} series)")
        canonical.write_run(root, ds, ds, tables, signals)
    print("Done.")


if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2], sys.argv[3:] or None)
