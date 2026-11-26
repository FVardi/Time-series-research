"""Select UCR/UEA datasets of physical sensor recordings for the benchmark (user's rule, 2026-11-26; D299).

Rule (our choice, not a standard): a dataset is a candidate when
  1. its type in the timeseriesclassification.com table (tsc_dataset_table.json) is a physical sensor recording:
     ECG, EEG, EOG, EMG, MEG, EPG, HAR, MOTION, AUDIO, SPEECH, DEVICE (power use), SENSOR, HEMODYNAMICS;
  2. the series are the recorded signal over time, not derived features or outlines (NOT_RAW below);
  3. all series have one length (length_min == length_max in spectral_screen.csv);
  4. every class has at least 5 training series (the logreg probe's 5-fold CV);
  5. no missing values ('?' in the .ts files; the archive reader stops on them, D275);
  6. it is not in the benchmark already.
The measures (periodic_frac, spec_acc, ...) are those of spectral_screen.py, read from spectral_screen.csv.

Usage:
    uv run python eda/ucr_uea/physical_select.py C:/Users/au808956/Documents/Data/raw eda/ucr_uea/physical_candidates.csv
"""

import collections
import csv
import json
import os
import sys

from spectral_screen import read_ts  # same .ts reader as the screening

TYPES = {"ECG", "EEG", "EOG", "EMG", "MEG", "EPG", "HAR", "MOTION", "AUDIO", "SPEECH", "DEVICE", "SENSOR",
         "HEMODYNAMICS"}
NOT_RAW = {  # typed as sensors in the table, but the series are not a signal over time
    "Car": "outline of a car (image)", "Plane": "outline of a plane (image)",
    "JapaneseVowels": "LPC cepstrum coefficients", "SpokenArabicDigits": "MFCC coefficients",
    "PhonemeSpectra": "spectrogram", "Heartbeat": "spectrogram of heart sounds",
    "DuckDuckGeese": "spectral features of audio", "InsectWingbeat": "spectral features of audio",
}
IN_BENCHMARK = {"FordA", "FordB", "ACSF1", "RefrigerationDevices", "Phoneme", "Epilepsy", "BasicMotions",
                "UWaveGestureLibrary"}
HERE = os.path.dirname(os.path.abspath(__file__))


def has_missing(path):
    """True if a data line of the .ts file holds a missing value ('?')."""
    with open(path, encoding="utf-8", errors="replace") as f:
        return any("?" in line for line in f if line[:1] not in "#@")


def smallest_class(path):
    """Fewest training series of any class in a .ts file."""
    counts = collections.Counter(label for _, label in read_ts(path))
    return min(counts.values())


if __name__ == "__main__":
    raw, out_csv = sys.argv[1], sys.argv[2]
    types = {r["Dataset"]: r["Type"] for r in json.load(open(os.path.join(HERE, "tsc_dataset_table.json")))}
    screen = list(csv.DictReader(open(os.path.join(HERE, "spectral_screen.csv"))))
    folders = {"UCR": "ucr_archive/Univariate_ts", "UEA": "uea_archive/Multivariate_ts"}
    rows = []
    for r in screen:
        name = r["dataset"]
        why = []  # reasons for leaving it out; empty = candidate
        if types.get(name) not in TYPES:
            why.append(f"type {types.get(name)}")
        if name in NOT_RAW:
            why.append(NOT_RAW[name])
        if r["length_min"] != r["length_max"]:
            why.append("unequal lengths")
        if name in IN_BENCHMARK:
            why.append("in the benchmark")
        n_min = ""
        if not why or why == ["in the benchmark"]:
            base = os.path.join(raw, folders[r["archive"]], name, name)
            n_min = smallest_class(base + "_TRAIN.ts")
            if n_min < 5:
                why.append(f"{n_min} training series in the smallest class")
            if has_missing(base + "_TRAIN.ts") or has_missing(base + "_TEST.ts"):
                why.append("missing values")
        rows.append({"archive": r["archive"], "dataset": name, "type": types.get(name), "n_train": r["n_train"],
                     "n_test": r["n_test"], "channels": r["channels"], "length": r["length_max"],
                     "classes": r["classes"], "smallest_class": n_min, "periodic_frac": r["periodic_frac"],
                     "spec_acc": r["spec_acc"], "raw_acc": r["raw_acc"], "majority": r["majority"],
                     "candidate": not why, "left_out": "; ".join(why)})
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{sum(r['candidate'] for r in rows)} candidates of {len(rows)} datasets -> {out_csv}")
