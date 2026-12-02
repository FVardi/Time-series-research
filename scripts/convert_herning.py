"""Convert one Herning source file to the canonical format.

Usage:
    uv run python scripts/convert_herning.py <source.h5> <output root> <dataset> <status>
    e.g. uv run python scripts/convert_herning.py "<Data>/AU Herning test rig/20261109_114623/scope_20261109_114623.h5" data/canonical herning_lubricant provisional

dataset: herning (the September validation run) or herning_lubricant (the November campaign, D311);
status: validation, provisional or final (D7). Reads the source file only; writes <output root>/<dataset>/<run_id>/.
"""

import sys

import h5py

from harness.data import canonical, herning


def signals(path, tables):
    """Yield (capture_id, channel, codes, scale, offset, units) for every sweep and channel."""
    channels = tables["channels"].set_index("channel")
    with h5py.File(path, "r") as f:
        for n, row in enumerate(tables["captures"].itertuples()):
            sweep = f["sweeps"][row.source_name]
            for ch in herning.CHANNELS:
                c = channels.loc[ch]
                # The channels table holds one scale/offset/rate per channel, taken from the
                # first sweep. Stop if any sweep differs, instead of storing a wrong value.
                a = sweep[ch].attrs
                if (a["y_increment"], a["y_origin"], a["sample_rate"], a["x_origin"]) != (
                        c.scale, c.offset, c.sample_rate_hz, c.x_origin_s):
                    raise ValueError(f"{row.source_name}/{ch}: scope settings differ from the first sweep")
                codes = herning.read_codes(f, row.source_name, ch, c.scale, c.offset)
                yield row.capture_id, ch, codes, c.scale, c.offset, c.units
            if n % 250 == 0:
                print(f"  {n} / {len(tables['captures'])} sweeps", flush=True)


def convert(path, root, dataset, status, max_captures=None):
    tables = herning.read_tables(path, dataset, status, max_captures)
    run_id = tables["runs"].run_id[0]
    print(f"Converting {path} -> {canonical.run_dir(root, dataset, run_id)}")
    canonical.write_run(root, dataset, run_id, tables, signals(path, tables))
    print("Done.")


if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
