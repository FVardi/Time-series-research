"""Checks of the UCR/UEA .ts conversion (D275) on small synthetic files in the archive layout: values arrive
unchanged through HDF5 for univariate, multivariate and unequal-length data, labels and official splits are on
the captures table, and windows.cut with rate 'as_recorded' does not resample (D275)."""

import numpy as np
import pytest

from harness import windows
from harness.data import canonical, ucr_uea
from harness.labels import LABELS
from scripts.convert_ucr_uea import convert


def _ts(path, cases, header="@problemName X\n@univariate true\n"):
    with open(path, "w") as f:
        f.write("# a description line\n" + header + "@data\n")
        for chans, label in cases:
            f.write(":".join(",".join(repr(float(v)) for v in c) for c in chans) + f":{label}\n")


def _archive(root):
    rng = np.random.default_rng(0)
    data = {}
    for archive, name, n_ch, lengths in (("ucr_archive/Univariate_ts", "Uni", 1, [20, 20, 20]),
                                         ("uea_archive/Multivariate_ts", "Multi", 3, [15, 15, 15]),
                                         ("ucr_archive/Univariate_ts", "Varying", 1, [12, 30, 21])):
        (root / archive / name).mkdir(parents=True)
        for part in ("TRAIN", "TEST"):
            cases = [([rng.standard_normal(L) for _ in range(n_ch)], f"c{i % 2}") for i, L in enumerate(lengths)]
            _ts(root / archive / name / f"{name}_{part}.ts", cases)
            data[(name, part)] = cases
    return data


def test_conversion_is_exact(tmp_path):
    data = _archive(tmp_path / "raw")
    convert(str(tmp_path / "raw"), str(tmp_path / "canonical"), ["Uni", "Multi", "Varying"])
    for archive, name, names in (("UCR", "Uni", ["x"]), ("UEA", "Multi", ["dim0", "dim1", "dim2"]), ("UCR", "Varying", ["x"])):
        ds = ucr_uea.dataset_id(archive, name)
        meta = canonical.load_metadata(str(tmp_path / "canonical"), ds)
        caps = meta["captures"].set_index("capture_id")
        assert list(meta["channels"].channel) == names
        for part in ("TRAIN", "TEST"):
            for i, (chans, label) in enumerate(data[(name, part)]):
                cid = f"{part.lower()}_{i:05d}"
                assert (caps.loc[cid].label, caps.loc[cid].official_split, caps.loc[cid].n_samples) == (label, part.lower(), len(chans[0]))
                for c, x in zip(names, chans):
                    assert np.array_equal(canonical.load_signal(str(tmp_path / "canonical"), ds, ds, cid, c), x)


def test_as_recorded_and_labels(tmp_path):
    data = _archive(tmp_path / "raw")
    convert(str(tmp_path / "raw"), str(tmp_path / "canonical"), ["Multi"])
    meta = canonical.load_metadata(str(tmp_path / "canonical"), "uea_multi")
    caps = windows.select(meta, {"official_split": "train"})
    X, table = windows.cut(str(tmp_path / "canonical"), "uea_multi", caps, ["dim0", "dim1", "dim2"], 15, "as_recorded")
    assert X.shape == (3, 15, 3) and np.array_equal(X[1, :, 2], data[("Multi", "TRAIN")][1][0][2])
    labels, groups = LABELS["official_label"](caps)
    assert labels == ["c0", "c1", "c0"] and groups == [None] * 3


def test_missing_values_stop(tmp_path):
    (tmp_path / "ucr_archive/Univariate_ts/M").mkdir(parents=True)
    for part in ("TRAIN", "TEST"):
        (tmp_path / f"ucr_archive/Univariate_ts/M/M_{part}.ts").write_text("@problemName M\n@data\n1.0,?,3.0:a\n")
    with pytest.raises(ValueError, match="missing values"):
        convert(str(tmp_path), str(tmp_path / "canonical"), ["M"])
