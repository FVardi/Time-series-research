# CRT

**Source:** Zhang, Yang, Geng, Hong, "Self-Supervised Time Series Representation Learning via Cross Reconstruction
Transformer", IEEE TNNLS 2023 (arXiv 2205.09928); official code github.com/BobZwr/Cross-Reconstruction-Transformer,
submodule `external/crt` at 9656810. Wrapped (D10 mode A): adapter `harness/methods/crt.py` uses the official
`CRT.py:Model` (encoder TFR, CRT module and loss) and writes out `main.py:self_supervised_learning` without its pickle
save; `tests/test_crt.py` checks that a run gives the official loop's weights.
**Reported as:** CRT.
**Settings:** `configs/methods/crt.yaml`.

## Method (code `CRT.py`, `data_processing.py`)
- Input per channel: [time (L) | |FFT| of bins 0 … L/2−1 | their phase], length 2L, cut into patches of 8 samples (no
  patch mixes the three). A ResNet-18 per type (time, magnitude, phase) embeds each patch (128 values); one CLS token
  and a type embedding per type, learned positions.
- Pretraining: a share r of the time patches and r of the frequency patches (magnitude and phase together) are dropped;
  a 6-layer Transformer encodes the rest, a 2-layer decoder with mask tokens reconstructs all patches (MSE) +
  1e-4 × instance-discrimination term. r = max(0.3, min(0.8, epoch / epochs)).

## Current rules
- Code settings (user, D293): 100 epochs, width 128, batch 128 (at most n, D277), Adam lr 1e-3 with
  ReduceLROnPlateau (factor 0.9, patience 20) stepped with the epoch number as the code does; the paper's HAR row (300
  epochs, width 256) is not used.
- Patch length 8; windows cut to a multiple of 16 samples (the code's assert), at most 15 samples dropped (D293).
- encode(): the official encoder adds the type embeddings along the batch axis (bug); encode() adds them per token, as
  the pretraining does (D293). Tested: identical to the official forward when the type embeddings are zero.
- Representation: the mean of the three CLS tokens (128 values), the official classifier's input. Saves the encoder.
- All channels (native). Standardisation by the harness (P7).
- Not run on Paderborn (1,283 tokens) and Speech Commands (4,003 tokens): the attention at batch 128 needs far more
  than 24 GB (D293). HUST (515 tokens) is the largest that runs.

## Check against the paper
UCI-HAR with the paper's protocol (D293): all 10,299 windows split 80 / 10 / 10 at random, pretraining with the
adapter on the 80 %, the official two-stage fine-tuning on a random 20 % of it (best validation AUC kept), official
test: `studies/transfer_check/crt_uci_har.py`. Published (Table IV, 25 runs): AUC 98.94 ± 0.22, F1 90.51 ± 0.77,
accuracy 90.09 ± 0.75. The fine-tuning uses the official encoder forward, as published.

## Where it runs
Every benchmark dataset except Paderborn and Speech Commands (`configs/crt_<dataset>.yaml`).

History: D277, D293.
