# SleepGPT

**Source:** "SleepGPT: a unified time-frequency foundation model for sleep decoding", Nature Communications 17:1198
(2026); official code github.com/LordXX505/SleepGPT (PyTorch Lightning + Sacred; the adapter reads the config without
Sacred), submodule `external/sleepgpt` at
fcbb2c7. Open weights exist (Figshare 10.6084/m9.figshare.30626870) but are not used: the model is pretrained per
dataset like every other method (P6; user, D294). Wrapped (D10 mode A): adapter `harness/methods/sleepgpt.py` uses
the official configuration defaults, `Model_Pre` (model, `training_step`, objectives), `get_optm.set_schedule`
(optimiser and schedule), the dataset's mask draw and the augmentations; it writes out the collate step and the loop
Lightning runs. `tests/test_sleepgpt.py` checks a stage against Lightning's own `Trainer` on the official model, the
batch against the official `collate`, and the spectrogram against the official `get_fft`.
**Reported as:** SleepGPT.
**Settings:** `configs/methods/sleepgpt.yaml`.

## Method (code `main/modules/backbone_pretrain.py`, `multiway_transformer.py`, `objectives.py`)
- Input: one 30-s PSG epoch (100 Hz, 3,000 samples) per channel slot, cut into 15 patches of 200 samples; per channel a
  spectrogram (STFT, Hann window of one patch, hop half a patch, n_fft 256, first 100 bins, dB, standardised per
  frame) cut into 15 patches of 2 frames × 100 bins. Time and frequency tokens, one [CLS] each, channel, position and
  type embeddings; multiway Transformer with time, frequency and (last layers) time-frequency feed-forward experts.
- Pretraining (paper): stage 1 = masked reconstruction of 75 % of the time and frequency patches (L1) + time-frequency
  contrast + matching with hard negatives; stage 2 = masked reconstruction only.

## Current rules
- Per-dataset pretraining from scratch on the training windows (P6), not the released weights (user, D294).
- Paper recipe (user, D294): large model (width 768, 12 layers, ~151 M parameters with the heads as built here),
  stage 1 20 epochs, stage 2 100 epochs on the same weights with a new optimiser. Optimiser values per stage are the
  code's: stage 1 = config `pretrain_shhs_stage1` (batch 48, lr from its base rate on one GPU, 5.625e-6), stage 2 =
  `Pt_unify.sh` (batch 160, lr 2.5e-4, warm-up a tenth); AdamW, wd 0.05, cosine per step, accumulation 2, 16-bit mixed
  precision. Not yet checked against the paper's Supplementary Tables 17-18.
- Length (user, D294): every window is one "30-s epoch" of 15 patches: patch = 2 × (L // 30) samples (even, so the
  half-patch hop gives exactly 30 spectrogram frames), the window cut to 15 patches (up to 16 % of the samples on the
  178-sample TF-C sets). n_fft = max(256, patch) (Paderborn 340, Speech Commands 1,066). The spectrogram's reflect
  padding is applied to the samples the window weights only, so short windows run; values equal the official ones.
- Channels: one slot per channel of the data, all present.
- Augmentations as the code (stage 1: amplitude scale, DC shift, noise, band-stop; stage 2: band-stop, patch
  permutation; the time shift and inversion do nothing without labels in the code). Band-stop notch 0.3-35 at a
  sampling rate of 100, i.e. in units of the data's sampling rate. Patch permutation over this run's patches.
- Mask draw: stage 1 random patches; stage 2 per sample random patches / whole channels / last patches (code). The
  batch building runs on its own random stream, as the code's DataLoader workers, because the code's channel-mask draw
  reseeds torch with 1.
- A final stage-1 batch of one series is dropped (hard negatives need two).
- Representation: time [CLS] and frequency [CLS] after the final norm, concatenated (1,536 values) (user, D294), from
  the official `infer` without masking, 32-bit. Saves the Transformer and the type embeddings.
- Standardisation by the harness (P7), not the code's fixed PSG normalisation.

## Check against the paper
Not decided yet (D279): the paper reports fine-tuned sleep staging (k-fold) and no frozen-encoder result.

## Where it runs
Every benchmark dataset (`configs/sleepgpt_<dataset>.yaml`). On the multichannel ones (BasicMotions, UWave, UEA
Epilepsy, UCI-HAR) with activation checkpointing per Transformer block: without it stage 1 needs about 20 GB of
activations at 6 channels and more at 9; with it the results are the same (tested) and the run about a third slower
(D295).

History: D277, D294, D295.
