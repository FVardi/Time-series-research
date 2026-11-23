"""Convert UCR / UEA archive datasets (.ts files) to the canonical format (D275).

Usage (from the repo root): the archive folder root, the canonical root, then dataset names (default: the
nine of D275 and UWaveGestureLibrary, D276):
    uv run python scripts/convert_ucr_uea.py data/raw data/canonical
    uv run python scripts/convert_ucr_uea.py data/raw data/canonical FordB BasicMotions
Datasets already converted are skipped.
"""

import os
import sys

from harness.data import canonical, ucr_uea

# The periodic physical datasets chosen from the screening (eda/ucr_uea/README.md; D275).
SUBSET = ["FordB", "ACSF1", "PigArtPressure", "PigCVP", "RefrigerationDevices", "Phoneme", "ShakeGestureWiimoteZ",
          "Epilepsy", "BasicMotions",
          "UWaveGestureLibrary"]  # D276: instead of TF-C's Gesture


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
