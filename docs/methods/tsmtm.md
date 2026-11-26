# TS-MTM

**Source:** Zhang, Ouyang, Li, Yang, Huang, Ren, Peng, Zhai, Fu, "TS-MTM: Temporal-Spectral Masked Time-Series Modeling
for Forecasting", KDD 2026 (pp. 6500–6511); official code github.com/zpc2002zpc/TS-MTM, submodule `external/tsmtm` at
264d9f2. Wrapped (D10 mode A): adapter `harness/methods/tsmtm.py` uses the official `models/TSMTM.py:Model` (period
detection, masks, encoder, decoder, losses) and writes out the pretraining loop of `Exp_TSMTM.pretrain`.
**Reported as:** TS-MTM.
**Settings:** `configs/methods/tsmtm.yaml`.

## Method (code `models/TSMTM.py`)
- Each series normalised by its own mean and SD; channels independent. Embedding: conv (kernel 3) + sinusoidal
  positions → d_model values per time step.
- Periods: the top-k lags (32 … length/2) of the batch-average autocorrelation of the embedding. Per period the
  sequence is folded into a (length/period, period) grid and passed through an Inception encoder (2D convolutions,
  kernels 1–9); outputs are combined with softmax(autocorrelation) weights.
- Pretraining: a time view (cross-shaped masks on half of the 4 × 4 windows of the grid) and a frequency view (bands of
  rows of the grid's 2D spectrum removed, half of it); loss = MSE reconstruction by a flatten decoder
  (time × d_model → time) + two contrastive losses (time, frequency) between the combined output and the per-period
  masked inputs, weighted by learned sigmoids.
- The masks are fixed in the code; run.py's kernel_size, seg_len and p_tmask only name the run.

## Current rules
- The code tunes its settings per forecasting dataset; the ETTh1 script's values are used on every dataset (D292):
  d_model 16, 3 blocks, top-3 periods, τ 0.2, Adam lr 1e-3 with cosine annealing over 50 epochs, batch 16 (at most the
  number of training series, D277; drop_last as the code). Values the script does not set: run.py's defaults.
- seq_len = the dataset's window length (P12). The official positional embedding stops at 5,000 samples; for longer
  windows (Paderborn 5,120) the same sinusoids are continued (D292).
- The last epoch is kept; the code keeps the epoch with the lowest validation loss (no validation split in the
  benchmark; as FEI, D288) (D292).
- Representation (D292; the paper defines none for classification): the encoder output of the official forecast()
  path on the clean series, averaged over time — d_model (16) values per channel, channels side by side. The periods
  are taken per series, as the official test (batches of one series) does.
- Standardisation by the harness (P7) before the model's own per-series normalisation.
- Model size grows with the square of the window length (decoder time × d_model → time; projectors time → 2 × time):
  84 M parameters at 2,048 samples (HUST), 525 M at 5,120 (Paderborn), 5.1 B at 16,000 (Speech Commands: not run, D292).

## Check against the paper
ETTh1 forecasting (D292): harness pretraining on the official ETTh1 training windows, then the official fine-tuning
and test with the ETTh1 script's values: `studies/transfer_check/tsmtm_etth1.py`. Published MSE / MAE (input 336,
the code repository's results table): 96: 0.369 / 0.396, 192: 0.405 / 0.418, 336: 0.424 / 0.430, 720: 0.422 / 0.451.

## Where it runs
Every benchmark dataset except Speech Commands (`configs/tsmtm_<dataset>.yaml`).

History: D277, D291, D292.
