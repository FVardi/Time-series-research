"""FEI on a transfer setting such as SleepEEG -> Epilepsy, to compare with the paper (D279, D288).

Usage:
    uv run python studies/transfer_check/fei_transfer.py studies/transfer_check/configs/fei_sleepeeg_epilepsy.yaml

Per seed: pretrain on the source training set with the harness adapter (harness/methods/fei.py, the benchmark
settings), then the official downstream step twice from the same pretrained encoder, as util/trainer.py:fine_tune_cls
runs it: linear evaluation (experiment.py --task_type=l: frozen encoder) and fine-tuning (--task_type=f). The official
ClassifierModel is used (linear layer on the time-averaged encoder output; frozen parts and batch-norm settings set by
its constructor); the loop of TrainableModule.train_model is written out, because the official one writes its logs
into the submodule. Official loop: per epoch train, then the validation loss; early stopping with patience 15 on
the validation loss, which loads the best epoch back when it stops; without a stop the last epoch is kept; then
the test set once. Writes into runs/<date_time>_<name>/:
    windows.csv                   which windows were used (D33)
    seed_<k>/pretrain_loss.csv    pretraining loss per epoch
    seed_<k>/model.pt             the pretrained input embedding and encoder (fei.save)
    seed_<k>/<protocol>_log.csv   training and validation loss per downstream epoch
    results.csv                   test scores per seed and protocol
and prints the check against the published accuracy (criterion as the TF-JEPA check: within 0.01 with one seed).
"""

import copy
import os
import sys
import types

import numpy as np
import pandas as pd
import torch
from sklearn import metrics

from harness import runs, transfer
from harness.methods import fei


def loader(X, y, batch_size, shuffle):
    """Inputs (n, time, channels) and class indices as official DataLoaders give them (32-bit inputs, D23)."""
    data = torch.utils.data.TensorDataset(torch.from_numpy(X.astype(np.float32)), torch.from_numpy(y.astype(np.int64)))
    return torch.utils.data.DataLoader(data, batch_size=batch_size, shuffle=shuffle, num_workers=0)


def downstream(pretrained, p, n_classes, sets, device):
    """One official downstream run (fine_tune_cls) on a copy of the pretrained encoder.

    p: the protocol's settings (config 'downstream.<protocol>'); sets: (X, y) for train, val, test.
    Returns the test scores and the loss per epoch.
    """
    c = fei.official.DownstreamConfig_cls()
    c.finetune_encoder, c.affine_bn = p["finetune_encoder"], p["affine_bn"]
    c.cls_num, c.device = n_classes, device
    # The four parts DownStreamModel takes from a pretrained model; copied, so both protocols start from the same weights.
    parts = types.SimpleNamespace(input_embedding=copy.deepcopy(pretrained.input_embedding),
                                  encoder=copy.deepcopy(pretrained.encoder),
                                  feature_fusion=pretrained.feature_fusion, hidden_dim=pretrained.hidden_dim)
    model = fei.official.ClassifierModel(c, parts)
    model.criterion = torch.nn.CrossEntropyLoss()  # official fine_tune_cls
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = sets
    train = loader(X_tr, y_tr, p["batch_size"], shuffle=True)
    val = loader(X_va, y_va, p["batch_size"], shuffle=True)  # official prepare_data: eval_shuffle=True
    test = loader(X_te, y_te, p["batch_size"], shuffle=False)

    # Official: AdamW (PyTorch defaults besides lr) on the parameters that train; cosine schedule over all epochs.
    opt = torch.optim.AdamW(filter(lambda q: q.requires_grad, model.parameters()), lr=p["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=p["epochs"])
    log, best_state, best_loss, waited = [], None, None, 0
    for epoch in range(p["epochs"]):
        model.epoch_start(epoch)  # official: encoder in evaluation mode if frozen, training mode if fine-tuned
        train_losses = []
        for x, y in train:
            loss = model.compute_loss(x.to(device), y.to(device), None)
            opt.zero_grad()
            loss.backward()
            opt.step()
            train_losses.append(loss.item())
        sched.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(np.mean([model.compute_loss(x.to(device), y.to(device), None).item() for x, y in val]))
        log.append({"epoch": epoch + 1, "train_loss": float(np.mean(train_losses)), "val_loss": val_loss})
        # Official early stopping: the first epoch is the first best; a later epoch must be strictly lower.
        if best_loss is None or val_loss < best_loss:
            best_loss, best_state, waited = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            waited += 1
            if waited >= p["early_stop"]:
                model.load_state_dict(best_state)  # official: the best epoch back, then stop
                break

    model.eval()
    with torch.no_grad():
        pred = np.concatenate([model(x.to(device)).argmax(dim=1).cpu().numpy() for x, _ in test])
    # sklearn's order (true, predicted); the official code passes them the other way round, which swaps
    # precision and recall (accuracy and F1 are the same either way).
    scores = {"accuracy": metrics.accuracy_score(y_te, pred),
              "precision": metrics.precision_score(y_te, pred, average="macro"),
              "recall": metrics.recall_score(y_te, pred, average="macro"),
              "f1": metrics.f1_score(y_te, pred, average="macro"),
              "epochs_run": len(log), "best_val_loss": best_loss}
    return scores, pd.DataFrame(log)


def main(config_path):
    cfg = runs.load_config(config_path)
    fei.check_settings(cfg["fei"])  # stop before any work if a placeholder is still open
    folder = runs.new_run_dir(config_path, cfg)

    sets = transfer.load_sets(cfg)
    windows = transfer.window_table(cfg, sets)
    runs.check_no_overlap(windows)  # D33
    windows.to_csv(os.path.join(folder, "windows.csv"), index=False)
    sets = transfer.standardise(sets, cfg["standardise"])  # D282
    X_src = sets["source_train"][0]
    classes = np.unique(sets["target_train"][1])  # class labels -> 0..K-1, ordered as in the training set
    if len(classes) != cfg["n_classes"]:
        raise ValueError(f"{len(classes)} classes in the target training set, the config says {cfg['n_classes']}")
    target = [(sets[name][0], np.searchsorted(classes, sets[name][1])) for name in ("target_train", "target_val", "target_test")]

    results = []
    for seed in cfg["seeds"]:
        out = os.path.join(folder, f"seed_{seed}")
        os.makedirs(out)
        runs.set_seed(seed)
        print(f"seed {seed}: pretraining on {len(X_src)} windows", flush=True)
        model, losses = fei.pretrain(X_src, cfg["fei"], cfg["device"])
        pd.DataFrame({"epoch": range(1, len(losses) + 1), "loss": losses}).to_csv(os.path.join(out, "pretrain_loss.csv"), index=False)
        fei.save(model, os.path.join(out, "model"))
        for protocol, p in cfg["downstream"].items():
            print(f"seed {seed}: official {protocol} on {len(target[0][0])} windows, up to {p['epochs']} epochs", flush=True)
            scores, log = downstream(model, p, cfg["n_classes"], target, cfg["device"])
            log.to_csv(os.path.join(out, f"{protocol}_log.csv"), index=False)
            results.append({"seed": seed, "protocol": protocol, **scores})
            print(f"  {protocol}: accuracy {scores['accuracy']:.4f}, F1 {scores['f1']:.4f} ({scores['epochs_run']} epochs)", flush=True)

    results = pd.DataFrame(results)
    results.to_csv(os.path.join(folder, "results.csv"), index=False)
    for protocol, published in cfg["evaluation"].items():
        acc = results[results.protocol == protocol].accuracy
        sd = acc.std() if len(acc) > 1 else 0.0  # one seed: no spread, only the 0.01 margin (D280)
        ok = abs(published["accuracy"] - acc.mean()) <= max(2 * sd, 0.01)
        print(f"Published FEI {protocol}: ours {acc.mean():.4f} ± {sd:.4f} (n={len(acc)}), published {published['accuracy']}: "
              f"{'WITHIN' if ok else 'OUTSIDE'}; F1 ours {results[results.protocol == protocol].f1.mean():.4f}, "
              f"published {published['f1']}")
    print(f"Done: {folder}")


if __name__ == "__main__":
    main(sys.argv[1])
