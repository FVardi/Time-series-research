"""Checks of the Speech Commands v0.02 conversion (D274) on synthetic clips in the distributed layout:
WAV -> int16 codes -> HDF5 -> load_signal is exact (sample / 32768) at the file's own length, the official
split comes from the two lists, and the windowing pads a short clip with zeros only when asked (D274)."""

import wave

import numpy as np
import pandas as pd
import pytest

from harness import windows
from harness.data import canonical, speech_commands_v2 as sc
from harness.labels import LABELS
from scripts.convert_speech_commands_v2 import convert


def _wav(path, x):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes(x.astype("<i2").tobytes())


def _dataset(folder):
    rng = np.random.default_rng(0)
    clips = {"yes/aaaa1111_nohash_0.wav": 16000, "yes/bbbb2222_nohash_1.wav": 9000,
             "no/aaaa1111_nohash_0.wav": 16000, "no/cccc3333_nohash_0.wav": 16000,
             "_background_noise_/white_noise.wav": 40000}
    values = {}
    for rel, n in clips.items():
        (folder / rel).parent.mkdir(parents=True, exist_ok=True)
        values[rel] = rng.integers(-32768, 32767, n)
        _wav(folder / rel, values[rel])
    (folder / "validation_list.txt").write_text("yes/bbbb2222_nohash_1.wav\n")
    (folder / "testing_list.txt").write_text("no/cccc3333_nohash_0.wav\n")
    return values


def test_conversion_is_exact(tmp_path):
    values = _dataset(tmp_path / "sc")
    convert(str(tmp_path / "sc"), str(tmp_path / "canonical"))
    meta = canonical.load_metadata(str(tmp_path / "canonical"), sc.DATASET)
    caps = meta["captures"].set_index(["run_id", "capture_id"])
    assert caps.loc[("yes", "bbbb2222_nohash_1")][["official_split", "speaker", "utterance", "n_samples"]].tolist() == ["val", "bbbb2222", 1, 9000]
    assert caps.loc[("no", "cccc3333_nohash_0")].official_split == "test" and caps.loc[("no", "aaaa1111_nohash_0")].official_split == "train"
    assert pd.isna(caps.loc[("_background_noise_", "white_noise")].official_split)
    for rel, x in values.items():
        word, f = rel.split("/")
        y = canonical.load_signal(str(tmp_path / "canonical"), sc.DATASET, word, f[:-4], sc.CHANNEL)
        assert np.array_equal(y, x / 32768.0)
    labels, groups = LABELS["speech_commands_v2"](meta["captures"])
    assert sorted(set(l for l in labels if l)) == ["no", "yes"] and None in groups


def test_short_clip_padded_only_when_asked(tmp_path):
    values = _dataset(tmp_path / "sc")
    convert(str(tmp_path / "sc"), str(tmp_path / "canonical"))
    caps = windows.select(canonical.load_metadata(str(tmp_path / "canonical"), sc.DATASET), {"run_id": "yes"})
    X, table = windows.cut(str(tmp_path / "canonical"), sc.DATASET, caps, [sc.CHANNEL], 16000, 16000, pad_short=True)
    short = table.index[table.capture_id == "bbbb2222_nohash_1"][0]
    assert X.shape == (2, 16000, 1)
    assert np.array_equal(X[short, :9000, 0], values["yes/bbbb2222_nohash_1.wav"] / 32768.0) and not X[short, 9000:].any()
    X, table = windows.cut(str(tmp_path / "canonical"), sc.DATASET, caps, [sc.CHANNEL], 16000, 16000)
    assert X.shape == (1, 16000, 1) and "bbbb2222_nohash_1" not in set(table.capture_id)


def test_unfinished_run_stops(tmp_path):
    _dataset(tmp_path / "sc")
    (tmp_path / "canonical" / sc.DATASET / "no").mkdir(parents=True)  # a folder without tables
    with pytest.raises(FileExistsError, match="unfinished"):
        convert(str(tmp_path / "sc"), str(tmp_path / "canonical"))
