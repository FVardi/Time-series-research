"""Convert Speech Commands v0.02 to the canonical format (D274): one run per folder (35 words, background noise).

Usage (from the repo root):
    uv run python scripts/convert_speech_commands_v2.py C:/Users/au808956/Documents/Data/raw/speech_commands_v2 data/canonical
    uv run python scripts/convert_speech_commands_v2.py C:/Users/au808956/Documents/Data/raw/speech_commands_v2 data/canonical yes no   # only these

Folders already converted are skipped, so an interrupted conversion can be restarted.
Stops if a clip is in both lists, or if a listed clip is missing.
"""

import os
import sys

from harness.data import canonical, speech_commands_v2 as sc


def convert(folder, root, words=None):
    split_of = sc.official_split(folder)
    present = {f"{w}/{f}" for w in sc.folders(folder) for f in os.listdir(os.path.join(folder, w))}
    missing = [p for p in split_of if p not in present]
    if missing:
        raise FileNotFoundError(f"{len(missing)} listed clips are missing, e.g. {missing[:3]}")
    for word in words or sc.folders(folder):
        run = canonical.run_dir(root, sc.DATASET, word)
        if os.path.exists(os.path.join(run, "runs.parquet")):  # tables are written last (canonical.write_run)
            print(f"skip {word} (already converted)")
            continue
        if os.path.exists(run):
            raise FileExistsError(f"{run} is an unfinished conversion; delete it by hand and run again")
        tables, signals = sc.read(folder, word, split_of)
        print(f"Converting {word}: {len(tables['captures'])} clips")
        canonical.write_run(root, sc.DATASET, word, tables, signals)
    print("Done.")


if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2], sys.argv[3:] or None)
