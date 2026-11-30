# Speech Commands v0.02

**Source:** Warden (2018), arXiv 1804.03209, CC BY 4.0; download.tensorflow.org/data/speech_commands_v0.02.tar.gz,
raw files in `C:/Users/au808956/Documents/Data/raw/speech_commands_v2/` (downloaded 2026-11-18). 105,829 one-word clips, 35 words, crowdsourced
speakers, 16-bit PCM mono at 16 kHz, at most 1 s; six background-noise recordings. Converted as distributed:
dataset `speech_commands_v2`, one run per folder (35 words and `_background_noise_`), one capture per WAV file at
its own length, int16 codes with scale 1/32768 (as DCASE, D251); word, speaker, utterance and official split as
columns. Status `final`. Reader `harness/data/speech_commands_v2.py`, script `scripts/convert_speech_commands_v2.py`
(D274). **Config part:** `configs/datasets/speech_commands_v2.yaml`.
**Role:** dropped from the benchmark (user, D308): too costly for the slower methods; earlier role: benchmark dataset outside condition monitoring at a high sampling rate; plain classification (D274). Existing runs kept.

## Current split and task (official split, D274)
- 35 classes (the words). Official split from the README: `validation_list.txt` (9,981 clips) and
  `testing_list.txt` (11,005), every other word clip training (84,843); the lists assign whole speakers
  (README: everything after `_nohash_` is ignored when assigning a set). The validation clips are not used:
  the probes choose their settings by cross-validation in the training data (P19). Background noise not used.
- Inputs: one window of 1 s per clip, 16,000 samples; clips shorter than 1 s are padded with zeros at the end
  (`windows.pad_short_captures`, D274), as the dataset's TensorFlow input pipeline does
  (`tf.audio.decode_wav` with `desired_samples`). Standardised per channel with the training windows'
  statistics (P7); the padding zeros count in those statistics. Pretraining = training windows (P6).
- Probes `logreg` and `floor`, label budgets 1 / 10 / 100 % (P15, P18); `logreg` folds grouped by speaker (P17,
  as UCI HAR, D273).

## Standard choices
- TS-TCC `features_len` 2,002 and SimMTM `CNNoutput_channel` 669 for 16,000 samples (encoder formulas, checked
  by the adapters); TS-JEPA 213 epochs (D256 rule: 2,652 batches per epoch); PatchTST 1,333 patches of 12, the
  first 4 samples unused (D158). FreRA not set up: its official model already did not fit on the GPU at 5,120
  samples (as Paderborn, XJTU-SY); TF-JEPA not run: the official one-token model would have 8.2 B trained
  parameters at 16,000 samples (D276). TS-TCC does not fit on the GPU either (its attention over 2,002 steps, D282).

## Notes
- Some clips are shorter than 1 s (7 of 23 in a check of one folder on 2026-11-19, the shortest 8,192 samples);
  the conversion counts them per folder in the run's `extras`.
- Memory: the training windows take about 11 GB as 64-bit floats when loaded.
- SimMTM's decoder maps 669 × 128 values to 16,000 (about 1.4 billion weights); it may not fit (recorded as a
  failure if so, P14).
- Published SSL numbers (BYOL-A and others) use log-mel spectrograms and fine-tuned or linear heads on their own
  encoders; not comparable with this probe.

History: D274, D276, D282.
