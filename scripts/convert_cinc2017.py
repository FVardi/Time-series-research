"""Convert the PhysioNet/CinC Challenge 2017 training set to the canonical format (D298).

Folder: REFERENCE-v3.csv and training2017/ (the unzipped training2017.zip), both from
physionet.org/content/challenge-2017/1.0.0.

Usage (from the repo root):
    uv run python scripts/convert_cinc2017.py C:/Users/au808956/Documents/Data/raw/cinc2017 data/canonical
"""

import sys

from harness.data import canonical, cinc2017


def convert(folder, root):
    tables, signals = cinc2017.read(folder)
    print(f"Converting {folder} -> {canonical.run_dir(root, cinc2017.DATASET, cinc2017.RUN_ID)} "
          f"({len(tables['captures'])} recordings)")
    canonical.write_run(root, cinc2017.DATASET, cinc2017.RUN_ID, tables, signals)
    print("Done.")


if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2])
