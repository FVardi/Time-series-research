"""Compute and store a feature set for every capture of a dataset (D172, D181).

Usage:
    uv run python scripts/derive_features.py <canonical root> <dataset> <feature set> <output file> [--update]
    e.g. uv run python scripts/derive_features.py data/canonical herning band data/derived/herning/band_features.h5
         uv run python scripts/derive_features.py data/canonical herning mssp data/derived/herning/mssp_stats.h5
         uv run python scripts/derive_features.py data/canonical herning subbands data/derived/herning/subband_power.h5

Feature sets (harness/windows.py, FEATURE_SETS): band = per-window band features (D165), mssp = MSSP
statistics per band over the whole capture (D181), subbands = per-window 1/12-octave sub-band power,
stored as float32 (D186). Reads the canonical signals (read-only, D5)
capture by capture and writes the features, with the settings used, into one HDF5 file
(harness/features/stored_features.py). Configs read it with windows: features_file. Every capture is stored,
labelled or not, so the split and labels can change without recomputing. Rerun after any change to
the feature definitions (loading stops if the settings differ).

With --update as a fifth argument, an existing file made with the same settings is extended: rows of captures it
already holds are copied, only new captures (e.g. a newly converted run) are computed (D330). The new file is written
next to the old one and replaces it at the end.
"""

import json
import os
import sys

import h5py

from harness.features import stored_features
from harness.data import canonical
from harness.windows import FEATURE_SETS


def stored_rows(path, settings):
    """{(run_id, capture_id): row} of an existing stored file; stops if it was made with other settings."""
    with h5py.File(path, "r") as f:
        if json.loads(f.attrs["settings"]) != json.loads(json.dumps(settings)):
            raise ValueError(f"{path} was made with other settings; recompute without --update")
        return {k: i for i, k in enumerate(zip(f["run_id"].asstr()[:], f["capture_id"].asstr()[:]))}


def main(root, dataset, feature_set, path, update=False):
    module = FEATURE_SETS[feature_set]
    meta = canonical.load_metadata(root, dataset)
    channels = list(meta["channels"].channel.unique())
    fs = meta["channels"].sample_rate_hz.unique()
    if len(fs) != 1 or meta["captures"].n_samples.nunique() != 1:
        raise ValueError("all channels need one sample rate and all captures one length")
    caps = meta["captures"]
    first = canonical.load_captures(root, dataset, caps.run_id[0], [caps.capture_id[0]], channels)
    row_shape = module.compute(first, channels, fs[0]).shape[1:]  # (windows, feature channels)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print(f"{feature_set}: {len(caps)} captures x {row_shape} from {channels} -> {path}", flush=True)
    dtype = getattr(module, "STORE_DTYPE", "float64")  # float32 only where the feature set asks for it (D186)
    settings = module.settings(channels, fs[0])
    old = stored_rows(path, settings) if update and os.path.exists(path) else {}  # D330: rows to copy
    print(f"  {len(old)} copied from the existing file, {len(caps) - sum(k in old for k in zip(caps.run_id, caps.capture_id))} to compute", flush=True)
    target = path + ".new" if old else path
    src = h5py.File(path, "r") if old else None
    with stored_features.create(target, len(caps), row_shape, settings, module.names(channels), dtype=dtype) as f:
        for i, c in enumerate(caps.itertuples()):
            j = old.get((c.run_id, c.capture_id))
            if j is not None:  # already stored with the same settings: copy
                f["features"][i] = src["features"][j]
            else:
                x = canonical.load_captures(root, dataset, c.run_id, [c.capture_id], channels)  # (1, samples, channels)
                f["features"][i] = module.compute(x, channels, fs[0])[0]
            f["run_id"][i], f["capture_id"][i] = c.run_id, c.capture_id
            if i % 250 == 0:
                print(f"  {i} / {len(caps)}", flush=True)
    if src is not None:
        src.close()
        os.replace(target, path)  # the old file is replaced only once the new one is complete
    print("Done.")


if __name__ == "__main__":
    if len(sys.argv) not in (5, 6) or (len(sys.argv) == 6 and sys.argv[5] != "--update"):
        sys.exit(__doc__)
    main(*sys.argv[1:5], update=len(sys.argv) == 6)
