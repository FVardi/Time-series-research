"""Reader for Google Speech Commands v0.02 (Warden, 2018, arXiv 1804.03209; CC BY 4.0), as distributed (D274).

105,829 clips of one spoken word, one folder per word (35 words), plus '_background_noise_' (six long
noise recordings). Files are 16-bit PCM, mono, 16 kHz, at most one second; some are shorter. File name
<speaker>_nohash_<n>.wav: the speaker's random ID and the utterance number (README).

Official split (README "Partitioning"): the clips listed in validation_list.txt and testing_list.txt are
the validation and test sets, every other word clip is training; the lists assign whole speakers.

One run per folder, one capture per WAV file, one channel. Stored as the int16 sample values exactly as in
the file, scale 1/32768, offset 0 (D6, D20; as DCASE, D251), at the file's length (no padding at ingestion;
P2). Columns: word, speaker, utterance, official_split ('train', 'val', 'test'; none for the noise files).
"""

import json
import os
import wave
from datetime import datetime, timezone

import numpy as np
import pandas as pd

DATASET = "speech_commands_v2"
STREAM = "audio"
CHANNEL = "microphone"
SAMPLE_RATE_HZ = 16000
SCALE = 1.0 / 32768  # 16-bit PCM to full scale [-1, 1)
UNITS = "full scale (uncalibrated)"
NOISE = "_background_noise_"
SOURCE = "Speech Commands v0.02, download.tensorflow.org/data/speech_commands_v0.02.tar.gz"


def wav_header(path):
    """Number of frames of a mono 16-bit 16 kHz WAV file; stops on any other format."""
    with wave.open(path, "rb") as w:
        if (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getcomptype()) != (1, 2, SAMPLE_RATE_HZ, "NONE"):
            raise ValueError(f"{path}: not 16-bit mono PCM at {SAMPLE_RATE_HZ} Hz")
        return w.getnframes()


def read_wav(path):
    with wave.open(path, "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.int16)


def official_split(folder):
    """{'word/file.wav': 'val' or 'test'} from the two lists; every other word clip is 'train'."""
    out = {}
    for name, part in (("validation_list.txt", "val"), ("testing_list.txt", "test")):
        with open(os.path.join(folder, name)) as f:
            for line in f.read().split():
                if line in out:
                    raise ValueError(f"{line} is in both lists")
                out[line] = part
    return out


def folders(folder):
    """The run folders: the 35 words and the noise folder."""
    return sorted(d for d in os.listdir(folder) if os.path.isdir(os.path.join(folder, d)) and not d.startswith("."))


def read(folder, word, split_of=None):
    """Return (tables, signals) of one folder (a word or the noise folder); signals is a generator."""
    split_of = official_split(folder) if split_of is None else split_of
    files = sorted(f for f in os.listdir(os.path.join(folder, word)) if f.endswith(".wav"))
    captures, paths = [], []
    for f in files:
        path = os.path.join(folder, word, f)
        paths.append(path)
        n = wav_header(path)
        row = {"run_id": word, "capture_id": f[:-4], "stream": STREAM, "source_name": f"{word}/{f}",
               "start_s": np.nan, "n_samples": n, "timing_accuracy": "not applicable", "word": word}
        if word == NOISE:  # long noise recordings, not word clips: no speaker, not in the split (README)
            row.update(speaker=None, utterance=None, official_split=None)
        else:
            speaker, _, number = f[:-4].partition("_nohash_")
            row.update(speaker=speaker, utterance=int(number), official_split=split_of.get(f"{word}/{f}", "train"))
        captures.append(row)
    lengths = pd.Series([c["n_samples"] for c in captures])
    notes = {"clips": len(files), "shorter_than_1_s": int((lengths < SAMPLE_RATE_HZ).sum()),
             "longer_than_1_s": int((lengths > SAMPLE_RATE_HZ).sum()), "min_samples": int(lengths.min())}

    def signals():
        for c, path in zip(captures, paths):
            x = read_wav(path)
            if len(x) != c["n_samples"]:
                raise ValueError(f"{path}: {len(x)} samples, header says {c['n_samples']}")
            yield c["capture_id"], CHANNEL, x, SCALE, 0.0, UNITS

    runs = pd.DataFrame([{
        "dataset": DATASET, "run_id": word,
        "status": "final",  # public benchmark (D7)
        "bearing": None, "lubricant": None,
        # D24 for a run made of many files: name pattern, total size, latest modification time
        "source_name": f"{word}/*.wav",
        "source_size_bytes": sum(os.path.getsize(p) for p in paths),
        "source_mtime_utc": datetime.fromtimestamp(max(os.path.getmtime(p) for p in paths), timezone.utc).isoformat(),
        "extras": json.dumps({"source": SOURCE, "conversion_notes": notes}),
    }])
    channels = pd.DataFrame([{
        "run_id": word, "stream": STREAM, "channel": CHANNEL, "sensor_type": "microphone (crowdsourced devices)",
        "sample_rate_hz": float(SAMPLE_RATE_HZ), "units": UNITS, "scale": SCALE, "offset": 0.0,
        "x_origin_s": np.nan, "dtype": "int16",
    }])
    telemetry = pd.DataFrame(columns=["run_id", "capture_id"])  # no telemetry
    tables = {"runs": runs, "captures": pd.DataFrame(captures), "channels": channels, "telemetry": telemetry}
    return tables, signals()
