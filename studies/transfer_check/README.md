# studies/transfer_check — do TF-C, TF-JEPA and FEI reproduce their papers? (D279)

Status: active. SleepEEG → Epilepsy, TF-C and TF-JEPA; first runs on the data as distributed predicted (nearly) one class
(2026-11-23); rerun with each dataset standardised (D282). FEI follows once its adapter exists.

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
| FEI | to add: official linear evaluation and fine-tuning | linear 96.84, fine-tuning 97.24 (paper) |

    uv run python studies/tfc_reproduction/tfc_ours.py studies/transfer_check/configs/tfc_sleepeeg_epilepsy.yaml
    uv run python studies/transfer_check/tfjepa_transfer.py studies/transfer_check/configs/tfjepa_sleepeeg_epilepsy.yaml

Seed 0 only (user, D280; the TF-C paper reports 5 runs). Each script prints whether the accuracy is within
max(2 SD, 0.01) of the published one (as the FD-A → FD-B check, D38); with one seed that is a margin of 0.01, so a
result outside it is read against the published spread (TF-C: SD 0.0249).

## Results (seed 0)
| run | standardise | accuracy | F1 | note |
|---|---|---|---|---|
| `runs/20261123_083828_tfc_sleepeeg_epilepsy` | none | 0.802 | 0.445 | one class throughout: validation accuracy 0.5 in all 40 epochs |
| `runs/20261123_080645_tfjepa_sleepeeg_epilepsy` | none | 0.816 | 0.513 | barely above the larger class (0.802) |
