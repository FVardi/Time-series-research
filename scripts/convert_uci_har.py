"""Convert UCI HAR (the nine inertial signals, official subject split) to the canonical format (D273).

Usage (from the repo root):
    uv run python scripts/convert_uci_har.py "C:/Users/au808956/Documents/Data/raw/uci_har/UCI HAR Dataset" data/canonical
"""

import sys

from harness.data import canonical, uci_har


def convert(folder, root):
    tables, signals = uci_har.read(folder)
    print(f"Converting {folder} -> {canonical.run_dir(root, uci_har.DATASET, uci_har.RUN_ID)} "
          f"({len(tables['captures'])} windows)")
    canonical.write_run(root, uci_har.DATASET, uci_har.RUN_ID, tables, signals)
    print("Done.")


if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2])
