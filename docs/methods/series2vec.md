# Series2Vec

**Source:** Foumani, Tan, Webb, Rezatofighi, Salehi, "Series2Vec: Similarity-based Self-supervised Representation
Learning for Time Series Classification", Data Mining and Knowledge Discovery 38 (2024), arXiv 2312.03998; official code
github.com/Navidfoumani/Series2Vec, submodule `external/series2vec` at 3d4869e (the 2025 update the README calls
consistent with the paper). Wrapped (D10 mode A): adapter `harness/methods/series2vec.py` uses the official model,
SoftDTW, frequency filter, distance normaliser, pair list and RAdam, and writes out `S2V_SS_Trainer.train_epoch` /
`SS_train_runner` without logging and without its probe on the test set every 5 epochs (P19).
**Reported as:** Series2Vec.
**Settings:** `configs/methods/series2vec.yaml`.

## Method (code `models/Series2Vec/`)
- Two encoders (temporal conv kernel 8 → spatial conv over all channels → conv to 320, each with batch norm and GELU):
  one on the series, one on the real part of its FFT; the time branch adds an attention block (over a sequence of one
  token in the code, so it acts as a projection) in pretraining.
- Loss per batch: smooth L1 between the min-max-normalised pairwise distances of the representations and of the inputs:
  time branch against "soft-DTW" (γ 0.1), frequency branch against the Euclidean distance of FFTs after a Butterworth
  low-pass (40) or high-pass (0.5) filter at a fixed 128 Hz, applied along the FFT bins (one of the two per batch).
- RAdam lr 1e-3, 100 epochs, batch 64, gradient norm clipped at 4; the model kept is the epoch with the lowest training
  loss (code).

## Current rules
- Code as is (user, D293), including its soft-DTW call: the code passes (batch, channels, time) where SoftDTW expects
  (batch, time, features), so the alignment runs over the channels; for one channel it is the squared Euclidean
  distance of the two series (tested). The paper describes soft-DTW over time, Adam and other encoder sizes.
- Representation: `linear_prob` = [time encoder; frequency encoder] pooled (640 values), the input of the official
  linear probe. Saves both encoders.
- No effect on values: pair distances on the run's device (the code hard-codes 'cuda'); SoftDTW's CPU kernel (the same
  recursion; matrices are only channels × channels); a last training batch of one series is dropped (no pair: the
  official loss fails); a batch of one is encoded twice side by side (linear_prob squeezes the batch axis away).
- All channels (native). Standardisation by the harness (P7).

## Check against the paper
UCI-HAR with the paper's linear probe (D293): benchmark windows (official split, 7,352 / 2,947), pretraining with the
adapter, the code's probe (StandardScaler + one-vs-rest logistic regression): `studies/transfer_check/series2vec_uci_har.py`.
Published (Table 1, 5 runs): 94.77 ± 0.13 %. The paper used TS-TCC's HAR files (training part 5,881 of the 7,352;
the same test windows).

## Where it runs
Every benchmark dataset (`configs/series2vec_<dataset>.yaml`).

History: D277, D293.
