# FEI

**Source:** Fu & Hu, "Frequency-Masked Embedding Inference: A Non-Contrastive Approach for Time Series Representation
Learning", AAAI 2025 (arXiv 2412.20790v2; Appendix.pdf in the code repository); official code
github.com/USTBInnovationPark/Frequency-masked-Embedding-Inference, submodule `external/fei` at 0b6d369. Wrapped (D10
mode A): adapter `harness/methods/fei.py` uses the official `FEIModel` (forward pass, loss, EMA update) and writes out
the pretraining loop of `TrainableModule.train_model` / `util/trainer.py:pre_train`.
**Reported as:** FEI.
**Settings:** `configs/methods/fei.yaml`.

## Method (paper Section 3, code `FEIModel`)
- Encoder: input embedding (conv 1 → 16, batch norm, GELU, average pooling by 2) and a 1D ResNet "big" (four stages
  of two residual blocks, 128 / 256 / 512 / 1,024 channels, stride 2); output averaged over time → e (1,024).
  15.3 M parameters. Projector ("subspace mapper"): one linear layer → u (512).
- Target series: a share U(0, 0.7) of the rFFT bins set to 0 at random, back by inverse FFT. Its embedding u′ comes from
  EMA copies of input embedding, encoder and projector.
- Mask encoder m = M W / √k (W learned, N(0, 1) start). Predictors (Linear 512 → 256, GELU, Linear 256 → 512):
  û′ = P1(u + sg(m)), m̂ = P2(u′ − sg(u)). Loss MSE(u′, û′) + MSE(m, m̂) (`nn.MSELoss`, mean over elements; the paper
  writes squared norms, a constant factor).

## Current rules
- Settings of paper and code (they agree): AdamW lr 2e-4, ExponentialLR 0.9 per epoch, batch 512 (at most the number
  of training series, D277), masks U(0, 0.7) discrete. Not set by either, written out: AdamW weight decay 0.01 and
  ε 1e-8 (PyTorch defaults), drop_last false (code's DataLoader default).
- 100 epochs, fixed (D288; the code stops early on SleepEEG's validation loss, patience 5, at most 100).
- EMA momentum rises linearly from 0.995 to 1 over all training steps, as the code (the paper gives 0.995) (D288).
- Masks drawn fresh for every batch with the official distribution; the code samples from a pool of 512,000 masks
  drawn before training (5 GB on Paderborn, 16 GB on Speech Commands) (D288).
- Several channels: the first convolution takes all C channels, one mask for every channel (the official mask function
  already applies one mask to every channel; the official loader keeps channel 0) (D288).
- Pretraining on each benchmark dataset's training windows (P6, P23); the paper pretrains once on SleepEEG and
  transfers (D289).
- Representation: the online encoder's output averaged over time (1,024), the official classifier's input. Saves the
  input embedding and encoder, as the official `model_ck.pt`.
- Standardisation by the harness (P7: one mean and SD per channel); the code standardises per time step with the
  training set's statistics.
- Even series lengths only (the official inverse FFT drops a sample at odd lengths); every benchmark dataset is even.

## Check against the paper
SleepEEG → Epilepsy (D279): harness pretraining, then the official linear evaluation (frozen encoder, 300 epochs,
lr 1e-4) and fine-tuning (100 epochs, lr 1e-5, batch-norm scale/shift frozen), batch 32, AdamW with cosine schedule,
early stopping 15 on the Epilepsy validation loss: `studies/transfer_check/fei_transfer.py`. Published accuracy / F1:
linear 96.84 / 95.02, fine-tuning 97.24 / 95.72 (Tables 2, 3, 12, 14). The official code passes (prediction, label) to
scikit-learn, so its precision and recall are swapped; accuracy and F1 are not affected.

## Where it runs (D276)
Every benchmark dataset (`configs/fei_<dataset>.yaml`).

History: D276, D277, D279, D288, D289.
