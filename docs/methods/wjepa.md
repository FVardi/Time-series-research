# W-JEPA

**Source:** "W-JEPA: Wavelet Joint-Embedding Predictive Architecture for Wearable Activity Recognition", arXiv
2610.19411 (NeurIPS 2026 workshop "Foundation Models for the Brain and Body"); official code github.com/Yogesh914/wjepa,
submodule `external/wjepa` at 67576c9. Wrapped (D10 mode A): adapter `harness/methods/wjepa.py` uses the official
`SensorJEPA`, `RandomTubeMasking1D`, loss, EMA update and learning-rate schedule, and writes out the loop of
`engine_pretrain.train_one_epoch` without its logging; `tests/test_wjepa.py` checks that one epoch gives the official
loop's weights.
**Reported as:** W-JEPA.
**Settings:** `configs/methods/wjepa.yaml`.

## Method (paper, code `models_jepa.py`)
- Tokenizer (fixed, no learning in the transform): per channel a db4 wavelet decomposition with 4 levels (reflect
  boundary) → 5 bands (D1–D4, A4), each pooled into 2 time bins; each bin's (mean, RMS) → 2-layer MLP → 384 values,
  plus learned band, channel and bin embeddings and sinusoidal positions. 10 tokens per channel at any series length.
- Context encoder: Transformer, 8 blocks, width 384, 6 heads; predictor 4 blocks, width 192; EMA target encoder.
- Masking: 65 % of the (band, channel) pairs are targets (both time bins together), per series.
- Loss: L1 between predictions and the layer-normalised targets + 0.0625 × variance hinge on the predictions.

## Current rules
- Settings of paper and code: 50 epochs, batch 256 (at most the number of training series, D277), AdamW weight decay
  0.05, 8 warm-up epochs from 1e-6, cosine to 1e-6; EMA 0.998 → 1. From the code (paper silent): peak lr 2e-4, the EMA
  ramp over 1.25 × the steps (last step ≈ 0.9996), 34,000 windows per epoch (all windows where there are fewer).
- Pretraining on each benchmark dataset's training windows (P6, P23); the paper pretrains on five other wearable
  datasets (D291).
- All channels of a dataset (the code takes any channel count: one channel embedding per channel).
- Standardisation by the harness (P7); the paper uses the raw signals.
- Representation: the context encoder's output for all tokens, flattened (10 × channels × 384 values), the input of the
  official classification head (LayerNorm, dropout, linear). Saves the context encoder.
- Every benchmark length works (shortest: BasicMotions, 100 samples); a 5,120-sample window still gives 10 tokens per
  channel, i.e. 2 time bins per band.

## Check against the paper
UCI-HAR with the paper's protocol (D291): pretraining with the adapter on PAMAP2, DSADS, MHealth, RealWorld and USC-HAD
(the paper's leave-one-target-out sources, budget split evenly), then the official fine-tuning on UCI-HAR, random-window
split. Published macro-F1 / accuracy: 92.59 / 92.91 (participant split: 83.97 / 84.70). Script: to be written once the
data are downloaded (`studies/transfer_check/`).

## Where it runs
Every benchmark dataset (`configs/wjepa_<dataset>.yaml`).

History: D277, D291.
