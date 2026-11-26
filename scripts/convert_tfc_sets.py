"""Convert the six TF-C datasets (SleepEEG, Epilepsy, HAR, Gesture, ECG, EMG) to the canonical format (D272).

Usage (from the repo root):
    uv run python scripts/convert_tfc_sets.py C:/Users/au808956/Documents/Data/raw data/canonical            # all six
    uv run python scripts/convert_tfc_sets.py C:/Users/au808956/Documents/Data/raw data/canonical epilepsy   # only the named ones

Each set is read from C:/Users/au808956/Documents/Data/raw/tfc_<name>/ and written as run <name> of dataset 'tfc_sets'.
SleepEEG (569,100 windows) takes the longest.
"""

import os
import sys

from harness.data import canonical, tfc_sets


def convert(raw_root, root, names=None):
    for name in names or list(tfc_sets.SETS):
        folder = os.path.join(raw_root, f"tfc_{name}")
        tables, signals = tfc_sets.read(folder, name)
        print(f"Converting {folder} -> {canonical.run_dir(root, tfc_sets.DATASET, name)} "
              f"({len(tables['captures'])} windows)")
        canonical.write_run(root, tfc_sets.DATASET, name, tables, signals)
    print("Done.")


if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2], sys.argv[3:] or None)
