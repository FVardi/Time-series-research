# FA-NT-Xent

**Source:** "Frequency-Aware Contrastive Loss for Self-Supervised EEG Seizure Detection", IJCNN 2025 (Rome), Tecnalia
(paper not read: not accessible); official code github.com/kristinaste/FA-NT-Xent, submodule `external/fantxent` at
779822c (code in `src/`). Wrapped (D10 mode A): adapter `harness/methods/fantxent.py` uses the official encoder
(`EnhancedAttentionLSTM`), loss (`FrequencyAwareNTXentLoss`) and view generator (`CHBMITContrastiveDataset_v2`) and
writes out `train_ssl` without its file save; `tests/test_fantxent.py` checks that a run gives the official loop's weights.
**Reported as:** FA-NT-Xent.
**Settings:** `configs/methods/fantxent.yaml`.

## Method (code `src/`)
- Views: per series two augmentations, each one spatial (drop channels p 0.1, or swap neighbours p 0.1) and one
  temporal (roll ≤ 15 %, Gaussian noise SD 0.01–0.05, or zero 10–20 % of the samples).
- Encoder: conv over channels and time (32 → 64 → 128 filters, two max-pools), 2-layer BiLSTM (64 per direction),
  4-head attention, mean over time (128); projection head (2 layers, 128) for the loss.
- Loss: NT-Xent (τ 0.7, as TS-TCC/TF-C) in which, per anchor, the 20 series with band-power distances between the 25th
  and 75th percentile (Welch, δ 0.5–4, θ 4–8, α 8–13, β 13–30, γ 30–45 Hz at fs 128, channels averaged) are hard
  negatives: their similarities are multiplied by 1 + α (α 3, fixed in the code).

## Current rules
- Code settings (user, D293): fs 128 on every dataset (on non-EEG data the bands are fixed fractions of the spectrum,
  not EEG rhythms), 2 epochs (main.py), batch 64 with drop_last (at most n, D277), Adam lr 1e-3.
- NumPy 2 removed np.trapz (used by the loss); it is set to np.trapezoid, the same function.
- Representation: `get_embedding` (128 values), the input of the official classifier. Saves everything but the
  projection head.
- All channels (native). Standardisation by the harness (P7; the code standardises per channel too).
- Not run on Speech Commands: 4-head attention over 4,000 steps at batch 64 needs about 16 GB per score tensor (D293).

## Check against the paper
CHB-MIT seizure detection, leave-one-patient-out, the code's protocol (D293): script follows once the data are
downloaded (`studies/transfer_check/`). The code's annotation table ("CHB-MIT DB timestamp.csv") is not in the
repository; it is to be derived from PhysioNet's per-patient summary files.

## Where it runs
Every benchmark dataset except Speech Commands (`configs/fantxent_<dataset>.yaml`).

On Windows with CUDA the process used to crash at exit (0xC0000409) after every file was written: PyTorch frees the cuDNN state of the LSTM's dropout after CUDA is unloaded. `scripts/pretrain.py` therefore ends FA-NT-Xent runs with `TerminateProcess` (exit code 0; `os._exit(0)` elsewhere) once `main()` has succeeded (2026-12-02); results are unaffected.

History: D277, D293.
