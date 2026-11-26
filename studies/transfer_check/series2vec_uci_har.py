"""Series2Vec on UCI-HAR with the paper's linear probe, to compare with the published result (D279, D293).

Usage:
    uv run python studies/transfer_check/series2vec_uci_har.py studies/transfer_check/configs/series2vec_uci_har.yaml

Paper (Table 1): linear probing on frozen representations, UCI-HAR 94.77 ± 0.13 % (5 runs). The code's probe
(models/Series2Vec/S2V_training.py:fit_lr): StandardScaler + LogisticRegression(random_state 3407, max_iter 1e6,
multi_class 'ovr'), fitted on the representations of all training windows, accuracy on the test windows.
Here: the benchmark's UCI-HAR (official split by subject, 7,352 / 2,947 windows, 9 channels, standardised per channel,
P7), pretraining with the harness adapter (harness/methods/series2vec.py, the benchmark settings), then that probe.
Differences to the paper's data: it used TS-TCC's HAR files, whose training part is 5,881 of the 7,352 training windows
(the rest is its validation part); the test windows are the same. scikit-learn 1.8 removed multi_class='ovr'; its
documented replacement, OneVsRestClassifier(LogisticRegression(...)), fits the same one-vs-rest models.
Writes into runs/<date_time>_<name>/: windows.csv, seed_<k>/pretrain_loss.csv, results.csv; prints the check
(within max(2 SD, 0.01) of the published accuracy, D280).
"""

import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from harness import runs, windows
from harness.data import canonical
from harness.methods import series2vec


def official_probe(Z_train, y_train):
    """fit_lr of the official code (StandardScaler, one-vs-rest logistic regression, its seed and iteration limit)."""
    lr = LogisticRegression(random_state=3407, max_iter=1000000)
    return make_pipeline(StandardScaler(), OneVsRestClassifier(lr)).fit(Z_train, y_train)


def main(config_path):
    cfg = runs.load_config(config_path)
    series2vec.check_settings(cfg["series2vec"])
    folder = runs.new_run_dir(config_path, cfg)
    meta = canonical.load_metadata(cfg["data_root"], cfg["dataset"])
    parts = windows.prepare(cfg, meta)
    (X_train, t_train), (X_test, t_test) = parts["train"], parts["test"]
    windows.check_separate(pd.concat([t_train, t_test], ignore_index=True))
    pd.concat([t_train, t_test], ignore_index=True).to_csv(os.path.join(folder, "windows.csv"), index=False)
    stats = windows.standardisation(X_train)  # P7
    X_train, X_test = windows.standardise(X_train, stats), windows.standardise(X_test, stats)
    classes = np.unique(t_train.label)
    y_train, y_test = np.searchsorted(classes, t_train.label.to_numpy()), np.searchsorted(classes, t_test.label.to_numpy())

    results = []
    for seed in cfg["seeds"]:
        out = os.path.join(folder, f"seed_{seed}")
        os.makedirs(out)
        runs.set_seed(seed)
        print(f"seed {seed}: pretraining on {len(X_train)} windows", flush=True)
        model, losses = series2vec.pretrain(X_train, cfg["series2vec"], cfg["device"])
        pd.DataFrame({"epoch": range(1, len(losses) + 1), "loss": losses}).to_csv(os.path.join(out, "pretrain_loss.csv"), index=False)
        Z_train, Z_test = series2vec.encode(model, X_train), series2vec.encode(model, X_test)
        pred = official_probe(Z_train, y_train).predict(Z_test)
        results.append({"seed": seed, "accuracy": accuracy_score(y_test, pred), "f1": f1_score(y_test, pred, average="macro")})
        print(f"  accuracy {results[-1]['accuracy']:.4f}, F1 {results[-1]['f1']:.4f}", flush=True)

    results = pd.DataFrame(results)
    results.to_csv(os.path.join(folder, "results.csv"), index=False)
    p = cfg["evaluation"]
    acc = results.accuracy
    sd = acc.std() if len(acc) > 1 else 0.0
    ok = abs(p["accuracy"] - acc.mean()) <= max(2 * sd, 0.01)
    print(f"Published Series2Vec (UCI-HAR, linear probe): ours {acc.mean():.4f}, published {p['accuracy']} ± "
          f"{p['accuracy_sd']}: {'WITHIN' if ok else 'OUTSIDE'}")
    print(f"Done: {folder}")


if __name__ == "__main__":
    main(sys.argv[1])
