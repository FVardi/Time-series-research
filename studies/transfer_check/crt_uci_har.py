"""CRT on UCI-HAR with the paper's protocol, to compare with the published result (D279, D293).

Usage:
    uv run python studies/transfer_check/crt_uci_har.py studies/transfer_check/configs/crt_uci_har.yaml

Paper (Section IV): all 10,299 HAR windows split at random 80 / 10 / 10 (train / validation / test); pretraining on the
training part; fine-tuning of the whole model with a two-layer classifier on a random 20 % of the training part, the
model with the best validation result is tested. Here: the harness's UCI-HAR windows (9 channels, 128 samples),
standardised per channel with the training part's statistics (P7), pretraining with the harness adapter
(harness/methods/crt.py, the benchmark settings), then the official main.py:finetuning (two stages: classifier, then
everything; validation AUC every 10 steps keeps the best model) and main.py:test (macro AUC), plus accuracy and macro F1
of the same model. The official fine-tuning uses the official encoder forward, as published (its type embeddings
along the batch axis, see harness/methods/crt.py; the fix is only in the benchmark's encode()).
Writes into runs/<date_time>_<name>/: windows.csv, seed_<k>/pretrain_loss.csv, results.csv; prints the check against the
published accuracy (within max(2 SD, 0.01), D280).
"""

import copy
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn import metrics

from harness import runs, windows
from harness.data import canonical
from harness.methods import crt
from harness.methods.external import import_official

official_main = import_official("crt", "main", local_names=("CRT", "base_models", "main"))
official_base = import_official("crt", "base_models", local_names=("CRT", "base_models"))


def random_split(n, fractions, rng):
    """Indices of a random split of n windows into parts of the given fractions (the last part takes the rest)."""
    order = rng.permutation(n)
    cuts = np.cumsum([int(f * n) for f in fractions[:-1]])
    return np.split(order, cuts)


def finetune_and_test(model, data, y, parts, f, device, folder):
    """Official finetuning() and test(); returns test AUC, accuracy, macro F1 of the model it keeps."""
    train, val, test = (official_base.FTDataSet(data[p], y[p], multi_label=False) for p in parts)
    official_main.device = device  # main.py's test() reads the module-level 'device' its __main__ block sets
    kept = {}
    real_save = official_main.torch.save
    # finetuning() pickles the whole model at each new best ('Finetuned_Model.pkl'); the classes imported here cannot be
    # pickled by name, so the best weights are kept in memory instead (the same model, as the file would hold).
    official_main.torch.save = lambda obj, path: kept.__setitem__(path, copy.deepcopy(obj.state_dict()))
    try:
        official_main.finetuning(model, train, val, f["epochs"], f["lr"], f["batch_size"], device, multi_label=False)
    finally:
        official_main.torch.save = real_save
    model.load_state_dict(kept["Finetuned_Model.pkl"])  # main.py: test the saved (best validation) model
    auc = official_main.test(model, test, f["test_batch_size"], multi_label=False)
    model.eval()
    with torch.no_grad():
        pred = torch.cat([model(x.to(device)).argmax(1).cpu() for x, _ in
                          torch.utils.data.DataLoader(test, batch_size=f["test_batch_size"])]).numpy()
    y_test = y[parts[2]]
    return auc, metrics.accuracy_score(y_test, pred), metrics.f1_score(y_test, pred, average="macro")


def main(config_path):
    cfg = runs.load_config(config_path)
    crt.check_settings(cfg["crt"])
    folder = os.path.abspath(runs.new_run_dir(config_path, cfg))
    meta = canonical.load_metadata(cfg["data_root"], cfg["dataset"])
    X, table = windows.prepare(cfg, meta)["train"]  # every window (the config's 'train' part holds both official parts)
    table.to_csv(os.path.join(folder, "windows.csv"), index=False)
    classes = np.unique(table.label)
    y = np.searchsorted(classes, table.label.to_numpy())

    results = []
    for seed in cfg["seeds"]:
        out = os.path.join(folder, f"seed_{seed}")
        os.makedirs(out)
        runs.set_seed(seed)
        rng = np.random.default_rng(seed)
        train, val, test = random_split(len(X), [0.8, 0.1, 0.1], rng)  # paper: 80 / 10 / 10 at random
        finetune = rng.choice(train, int(cfg["finetune_fraction"] * len(train)), replace=False)  # paper: random 20 %
        stats = windows.standardisation(X[train])  # P7: per channel, training part
        Xs = windows.standardise(X, stats)
        print(f"seed {seed}: pretraining on {len(train)} windows", flush=True)
        model, losses = crt.pretrain(Xs[train], cfg["crt"], cfg["device"])
        pd.DataFrame({"epoch": range(1, len(losses) + 1), "loss": losses}).to_csv(os.path.join(out, "pretrain_loss.csv"), index=False)
        data = crt.time_freq(Xs, model.length)
        os.chdir(out)  # anything the official code writes stays in the run folder
        print(f"seed {seed}: official fine-tuning on {len(finetune)} windows", flush=True)
        auc, acc, f1 = finetune_and_test(model, data, y, (finetune, val, test), cfg["finetune"], cfg["device"], out)
        results.append({"seed": seed, "auc": auc, "accuracy": acc, "f1": f1, "n_finetune": len(finetune), "n_test": len(test)})
        print(f"  AUC {auc:.4f}, accuracy {acc:.4f}, F1 {f1:.4f}", flush=True)

    results = pd.DataFrame(results)
    results.to_csv(os.path.join(folder, "results.csv"), index=False)
    p = cfg["evaluation"]
    acc = results.accuracy
    sd = acc.std() if len(acc) > 1 else 0.0  # one seed: the 0.01 margin, read against the published SD (D280)
    ok = abs(p["accuracy"] - acc.mean()) <= max(2 * sd, 0.01)
    print(f"Published CRT (UCI-HAR): accuracy ours {acc.mean():.4f}, published {p['accuracy']} ± {p['accuracy_sd']}: "
          f"{'WITHIN' if ok else 'OUTSIDE'}; AUC ours {results.auc.mean():.4f} (published {p['auc']}), "
          f"F1 ours {results.f1.mean():.4f} (published {p['f1']})")
    print(f"Done: {folder}")


if __name__ == "__main__":
    main(sys.argv[1])
