"""TF-JEPA on a transfer setting such as SleepEEG -> Epilepsy, to compare with the paper (D279).

Usage:
    uv run python studies/transfer_check/tfjepa_transfer.py studies/transfer_check/configs/tfjepa_sleepeeg_epilepsy.yaml

Per seed: pretrain on the source training set with the harness adapter (harness/methods/tfjepa.py, the benchmark
settings), then the official downstream step as main.py runs it: target_classifier, finetune_tf_jepa on the target
training set, test_tf_jepa on the target test set (no epoch selection; main.py tests after the last epoch).
The official loaders are rebuilt here as src/data.py's data_generator builds them ('pre_train' mode, so the
fine-tuning batches carry augmented views). Writes into runs/<date_time>_<name>/:
    windows.csv                   which windows were used (D33)
    seed_<k>/pretrain_loss.csv    pretraining loss per epoch
    results.csv                   test scores per seed (official test_tf_jepa)
    summary.csv                   mean and standard deviation over seeds
and prints the check against the published accuracy (criterion as studies/tfc_reproduction/tfc_ours.py).
"""

import importlib.util
import os
import sys

import numpy as np
import pandas as pd
import torch

from harness import runs, transfer
from harness.methods import tfjepa
from harness.methods.external import EXTERNAL, import_official

NAMES = ("src",)
official_model = import_official("tfjepa", "src.model", local_names=NAMES)
official_data = import_official("tfjepa", "src.data", local_names=NAMES)
official_train = import_official("tfjepa", "src.train", local_names=NAMES)
official_configs = import_official("tfjepa", "src.configs", local_names=NAMES)  # to_dict, TGT_INFO


def official_config(d):
    """The dict main.py builds: the dataset config flattened by to_dict, then the target's TGT_INFO entry."""
    path = os.path.join(EXTERNAL, "tfjepa", "src", "config_files", d["config_file"])
    spec = importlib.util.spec_from_file_location("tfjepa_dataset_config", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cfg = official_configs.to_dict(module.Config())
    n_classes, batch_size, loss_weights = official_configs.TGT_INFO[d["target_key"]]
    cfg.update(num_classes_target=n_classes, target_batch_size=batch_size, loss_weights=loss_weights)
    return cfg


def official_loader(X, y, cfg, batch_size, drop_last):
    """As data_generator: Load_Dataset in 'pre_train' mode, shuffled."""
    data = {"samples": torch.from_numpy(np.transpose(X, (0, 2, 1)).astype(np.float32)),  # (n, 1, time), 32-bit (D23)
            "labels": torch.from_numpy(np.asarray(y, dtype=np.int64))}
    dataset = official_data.Load_Dataset(data, cfg, "pre_train")
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=drop_last, num_workers=0)


def main(config_path):
    cfg = runs.load_config(config_path)
    tfjepa.check_settings(cfg["tfjepa"])  # stop before any work if a placeholder is still open
    d = cfg["downstream"]
    folder = runs.new_run_dir(config_path, cfg)

    sets = transfer.load_sets(cfg)
    windows = transfer.window_table(cfg, sets)
    runs.check_no_overlap(windows)  # D33
    windows.to_csv(os.path.join(folder, "windows.csv"), index=False)
    sets = transfer.standardise(sets, cfg["standardise"])  # D282
    X_src = sets["source_train"][0]
    (X_ft, y_ft, _), (X_te, y_te, _) = sets["target_train"], sets["target_test"]
    official = official_config(d)
    if official["TSlength_aligned"] != X_src.shape[1] or official["input_channels"] != X_src.shape[2]:
        raise ValueError("the official dataset config does not match the windows' length or channels")

    results = []
    for seed in cfg["seeds"]:
        out = os.path.join(folder, f"seed_{seed}")
        os.makedirs(out)
        runs.set_seed(seed)
        print(f"seed {seed}: pretraining on {len(X_src)} windows", flush=True)
        model, losses = tfjepa.pretrain(X_src, cfg["tfjepa"], cfg["device"])
        pd.DataFrame({"epoch": range(1, len(losses) + 1), "loss": losses}).to_csv(os.path.join(out, "pretrain_loss.csv"), index=False)

        print(f"seed {seed}: official fine-tuning on {len(X_ft)} windows, {d['epochs']} epochs", flush=True)
        ft = official_loader(X_ft, y_ft, official, official["target_batch_size"], official["drop_last"])
        te = official_loader(X_te, y_te, official, official["target_batch_size"], False)
        classifier = official_model.target_classifier(official).to(cfg["device"])
        model, classifier = official_train.finetune_tf_jepa(
            model=model, classifier=classifier, train_loader=ft, config=official, device=cfg["device"],
            num_epochs=d["epochs"], alpha=d["alpha"], beta=d["beta"], lam=d["lam"],
            freeze_backbone_epochs=d["freeze_backbone_epochs"], head_only=False)
        loss, acc, auroc, auprc, f1, precision, recall, _ = official_train.test_tf_jepa(model, classifier, te, official, cfg["device"])
        results.append({"seed": seed, "accuracy": acc, "precision": precision, "recall": recall, "f1": f1,
                        "auroc": auroc, "auprc": auprc, "test_loss": loss})

    results = pd.DataFrame(results)
    results.to_csv(os.path.join(folder, "results.csv"), index=False)
    summary = results[["accuracy", "precision", "recall", "f1", "auroc", "auprc"]].agg(["mean", "std"])
    summary.to_csv(os.path.join(folder, "summary.csv"))
    print(summary)

    acc = results.accuracy
    mean, pub = acc.mean(), cfg["evaluation"]["published_accuracy"]
    sd = acc.std() if len(acc) > 1 else 0.0  # one seed: no spread, only the 0.01 margin (D280)
    ok = abs(pub - mean) <= max(2 * sd, 0.01)
    print(f"Published TF-JEPA: ours {mean:.4f} ± {sd:.4f} (n={len(acc)}), published {pub}: {'WITHIN' if ok else 'OUTSIDE'}"
          f"; F1 ours {results.f1.mean():.4f}, published {cfg['evaluation']['published_f1']}")


if __name__ == "__main__":
    main(sys.argv[1])
