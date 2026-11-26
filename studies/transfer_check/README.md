# studies/transfer_check — do TF-C, TF-JEPA, FEI, W-JEPA, TS-MTM, CRT, Series2Vec and FA-NT-Xent reproduce their papers? (D279, D291–D293)

Status: active. TF-C: not pursued further (user, 2026-11-24; D287): neither the official code nor ours recreates
the published SleepEEG → Epilepsy result, and others report the same. TF-JEPA: 0.914 / F1 0.842 (seed 0, standardised per
dataset) against 0.953 / 0.922. FEI: script ready (`fei_transfer.py`), not run yet.

The benchmark probes frozen encoders (P15), but these three papers report transfer: pretraining on one dataset and
fine-tuning (FEI also linear evaluation) on another. So each is checked here on SleepEEG → Epilepsy, the scenario all
three report: pretraining with the harness adapter, then the downstream step of the method's own paper. TS2Vec and
TS-TCC are verified on FordA instead (their cards). Transfer stays parked for the benchmark itself.

Data: TF-C's files (dataset `tfc_sets`, D272): SleepEEG `train` (371,055 windows of 178 samples) for pretraining;
Epilepsy `train` (60), `val` (20), `test` (11,420), the January 2023 re-split. As distributed the two are on different
scales (SleepEEG SD 18.9; Epilepsy min-max scaled to [0, 1], SD 0.08), so each is standardised with its own training
statistics (`standardise: per_dataset`, D282); the official codes use the files as distributed. TF-C's paper predates the
re-split, so its number may not be exactly comparable; TF-JEPA (2026) and FEI (2024) postdate it.

| method | what runs | published (SleepEEG → Epilepsy) |
|---|---|---|
| TF-C | our implementation with the paper's loss (`studies/tfc_reproduction/tfc_ours.py`): pretraining, fine-tuning with the epoch of best validation F1, test once | accuracy 0.9495 ± 0.0249, F1 0.9149 ± 0.0534 (paper, Table 2, 5 runs) |
| TF-JEPA | harness adapter with the benchmark settings, then the official `finetune_tf_jepa` (50 epochs) and `test_tf_jepa` as main.py runs them (`tfjepa_transfer.py`) | accuracy 95.31, F1 92.24 (Table 1) |
| FEI | harness adapter with the benchmark settings (100 epochs, D288), then the official linear evaluation and fine-tuning (`util/trainer.py:fine_tune_cls`, early stopping on the Epilepsy validation loss) from the same encoder (`fei_transfer.py`) | accuracy / F1: linear 96.84 / 95.02, fine-tuning 97.24 / 95.72 (Tables 2, 3, 12, 14) |
| W-JEPA | harness adapter (benchmark settings) pretrained on PAMAP2, DSADS, MHealth, RealWorld, USC-HAD (budget split evenly), then the official fine-tuning on UCI-HAR, random-window split (D291); script follows once the data are downloaded | UCI-HAR macro-F1 / accuracy 92.59 / 92.91 (participant split 83.97 / 84.70) |
| TS-MTM | harness adapter (benchmark settings = ETTh1 script) pretrained on the ETTh1 training windows, then the official fine-tuning and test per prediction length (`tsmtm_etth1.py`; forecasting, its only published task, D292) | ETTh1 MSE / MAE, input 336: 96: 0.369 / 0.396, 192: 0.405 / 0.418, 336: 0.424 / 0.430, 720: 0.422 / 0.451 |
| CRT | harness adapter (benchmark settings) on 80 % of UCI-HAR (random 80/10/10 of all 10,299 windows), official two-stage fine-tuning on a random 20 % of it, official test (`crt_uci_har.py`, D293) | UCI-HAR AUC 98.94 ± 0.22, F1 90.51 ± 0.77, accuracy 90.09 ± 0.75 (Table IV, 25 runs) |
| Series2Vec | harness adapter (benchmark settings) on the UCI-HAR training windows, the code's linear probe (`series2vec_uci_har.py`, D293) | UCI-HAR 94.77 ± 0.13 % (Table 1, 5 runs; their training part 5,881 of our 7,352) |
| FA-NT-Xent | CHB-MIT leave-one-patient-out with the code's protocol (D293); script follows once the data are downloaded | CHB-MIT (per-patient results) |

    uv run python studies/tfc_reproduction/tfc_ours.py studies/transfer_check/configs/tfc_sleepeeg_epilepsy.yaml
    uv run python studies/transfer_check/tfjepa_transfer.py studies/transfer_check/configs/tfjepa_sleepeeg_epilepsy.yaml
    uv run python studies/transfer_check/fei_transfer.py studies/transfer_check/configs/fei_sleepeeg_epilepsy.yaml
    uv run python studies/transfer_check/tsmtm_etth1.py studies/transfer_check/configs/tsmtm_etth1.yaml
    uv run python studies/transfer_check/crt_uci_har.py studies/transfer_check/configs/crt_uci_har.yaml
    uv run python studies/transfer_check/series2vec_uci_har.py studies/transfer_check/configs/series2vec_uci_har.yaml

Seed 0 only (user, D280; the TF-C paper reports 5 runs). Each script prints whether the accuracy is within
max(2 SD, 0.01) of the published one (as the FD-A → FD-B check, D38); with one seed that is a margin of 0.01, so a
result outside it is read against the published spread (TF-C: SD 0.0249).

## Results (seed 0)
| run | standardise | accuracy | F1 | note |
|---|---|---|---|---|
| `runs/20261123_083828_tfc_sleepeeg_epilepsy` | none | 0.802 | 0.445 | one class throughout: validation accuracy 0.5 in all 40 epochs |
| `runs/20261123_080645_tfjepa_sleepeeg_epilepsy` | none | 0.816 | 0.513 | barely above the larger class (0.802) |
| `runs/20261123_135043_tfjepa_sleepeeg_epilepsy` | per_dataset | 0.914 | 0.842 | published 0.953 / 0.922 |
| `runs/20261123_142446_tfc_sleepeeg_epilepsy` | per_dataset | 0.802 | 0.445 | still one class: classifier outputs stay 0.49–0.51 (40 steps of one batch; loss dominated by the TF-C terms); epoch 1 kept because validation F1 ties |

| `runs/20261124_094421_tfc_official_sleepeeg_epilepsy` | none (official) | 0.198 | 0.165 | official TF-C code, full data: pretraining loss did not fall (8.99 → 9.10), fine-tuning F1 0.333 every epoch; predicts the smaller class throughout (same epoch under both protocols) |

| `runs/20261124_114557_tfc_official_sleepeeg_epilepsy_subset` | none (official) | 0.802 | 0.445 | official code as shipped (debugging subset, 1,280 pretraining windows): pretraining loss falls (8.98 → 5.14), but fine-tuning predicts the larger class in every epoch (fine-tuning F1 0.333 throughout, AUROC 0.74); its KNN on the embeddings reaches 0.81–0.83 |

So the official code does not recreate the published 0.9495 on these files, with or without its subset. In both runs the
official fine-tuning loop cannot move: it keeps the model with the best fine-tuning F1 so far and loads it back every
epoch, and a strictly better F1 than the first epoch's 0.333 never comes, so every epoch restarts from epoch 1's weights.

### Tuning our TF-C (D286), fine-tuning only, from the encoder of `runs/20261123_142446_tfc_sleepeeg_epilepsy`
Run on CPU in Claude's workspace with the real Epilepsy files (2026-11-24), not in `runs/`; `tfc_ours.py` with the config
`configs/tfc_sleepeeg_epilepsy_ft_official.yaml` and its fine-tuning loss set as below.

| fine-tuning loss | epoch kept | accuracy | F1 | AUROC | note |
|---|---|---|---|---|---|
| paper (control) | 38 | 0.815 | 0.519 | 0.935 | validation F1 0.333 (one class) until about epoch 38 |
| official (S_TF + 0.1 (L_T + L_F)) | 39 | 0.803 | 0.456 | 0.768 | the same pattern; no better |

The classifier only starts to separate the classes in the last epochs: 40 epochs of one batch are 40 optimiser steps.
