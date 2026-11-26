"""TS-MTM on ETTh1 forecasting, to compare with the published results (D279, D292).

Usage:
    uv run python studies/transfer_check/tsmtm_etth1.py studies/transfer_check/configs/tsmtm_etth1.yaml

TS-MTM is a forecasting method; its only published results are forecasting errors, so it is checked on ETTh1 as its
scripts run it (scripts/pretrain/ETTh1.sh, scripts/finetune/ETTh1.sh): pretraining with the harness adapter
(harness/methods/tsmtm.py, the benchmark settings) on the official ETTh1 training windows, then the official
fine-tuning (Exp_TSMTM.train: forecasting head, early stopping on the validation loss) for each prediction length,
then the official test loop (batches of one window, as exp_tsmtm.py:test, written out to return the numbers).
Data: the official Dataset_ETT_hour (12/4/4 months, standardised with the training months' statistics).
Writes into runs/<date_time>_<name>/:
    seed_<k>/pretrain_loss.csv   pretraining loss per epoch
    seed_<k>/pretrained.pt       embedding and encoder in the official checkpoint format (loaded by the fine-tuning)
    seed_<k>/finetune/...        the official fine-tuning checkpoints
    results.csv                  test MSE and MAE per seed and prediction length, with the published ones
"""

import argparse
import os
import sys
import types

import numpy as np
import pandas as pd
import torch

from harness import runs
from harness.methods import tsmtm
from harness.methods.external import EXTERNAL, import_official

# exp_tsmtm.py logs with tensorboardX and utils/tools.py imports matplotlib; neither is used here. The official
# EarlyStopping uses np.Inf, which NumPy 2 removed (same value as np.inf).
for name, attributes in [("tensorboardX", {"SummaryWriter": lambda *a, **k: types.SimpleNamespace(add_scalars=lambda *a, **k: None)}),
                         ("matplotlib", {}), ("matplotlib.pyplot", {"switch_backend": lambda *a: None})]:
    try:
        __import__(name)
    except ImportError:
        sys.modules[name] = types.SimpleNamespace(**attributes)
if not hasattr(np, "Inf"):
    np.Inf = np.inf

NAMES = ("models", "layers", "utils", "exp", "data_provider")
official_exp = import_official("tsmtm", "exp.exp_tsmtm", local_names=NAMES)
official_data = import_official("tsmtm", "data_provider.data_loader", local_names=NAMES)
official_metrics = import_official("tsmtm", "utils.metrics", local_names=NAMES)


def official_args(overrides):
    """run.py's arguments with their defaults (its own parser, read from the file), then the script's values."""
    with open(os.path.join(EXTERNAL, "tsmtm", "run.py"), encoding="utf-8") as f:
        source = f.read()
    parser_code = source[source.index("parser = argparse.ArgumentParser"):source.index("args = parser.parse_args()")]
    scope = {"argparse": argparse}
    exec(parser_code, scope)  # only the add_argument lines of run.py
    args = scope["parser"].parse_args(["--task_name", "finetune", "--model_id", "TSMTM", "--model", "TSMTM",
                                       "--data", "ETTh1"])
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def pretraining_windows(cfg):
    """The official ETTh1 training windows (Dataset_ETT_hour, flag 'train'), inputs only: (windows, 336, 7)."""
    d = cfg["data"]
    data = official_data.Dataset_ETT_hour(root_path=d["root_path"], data_path=d["data_path"], flag="train",
                                          size=[d["seq_len"], 0, d["pretrain_pred_len"]], features="M", target="OT",
                                          timeenc=1, freq="h")  # embed timeF (run.py default) -> timeenc 1
    return np.stack([data[i][0] for i in range(len(data))]).astype(np.float32)


@torch.no_grad()
def test(exp):
    """exp_tsmtm.py:test without its file output: the test windows one at a time, MSE and MAE over all."""
    _, loader = exp._get_data(flag="test")
    exp.model.eval()
    preds, trues = [], []
    for batch_x, batch_y, batch_x_mark, _ in loader:
        out = exp.model(batch_x.float().to(exp.device), batch_x_mark.float().to(exp.device))
        preds.append(out[:, -exp.args.pred_len:, :].cpu().numpy())
        trues.append(batch_y[:, -exp.args.pred_len:, :].numpy())
    mae, mse, _, _, _ = official_metrics.metric(np.concatenate(preds), np.concatenate(trues))
    return float(mse), float(mae)


def main(config_path):
    cfg = runs.load_config(config_path)
    tsmtm.check_settings(cfg["tsmtm"])
    folder = os.path.abspath(runs.new_run_dir(config_path, cfg))
    X = pretraining_windows(cfg)
    os.chdir(folder)  # the official Exp writes ./outputs/... relative to the working folder; keep it in the run folder

    results = []
    for seed in cfg["seeds"]:
        out = os.path.join(folder, f"seed_{seed}")
        os.makedirs(out)
        runs.set_seed(seed)
        print(f"seed {seed}: pretraining on {len(X)} ETTh1 windows", flush=True)
        model, losses = tsmtm.pretrain(X, cfg["tsmtm"], cfg["device"])
        pd.DataFrame({"epoch": range(1, len(losses) + 1), "loss": losses}).to_csv(os.path.join(out, "pretrain_loss.csv"), index=False)
        tsmtm.save(model, os.path.join(out, "pretrained"))

        for pred_len, published in cfg["evaluation"].items():
            f = cfg["finetune"]
            args = official_args({**f["args"], "pred_len": pred_len, "use_gpu": cfg["device"] == "cuda",
                                  "root_path": cfg["data"]["root_path"], "data_path": cfg["data"]["data_path"],
                                  "seq_len": cfg["data"]["seq_len"],
                                  "checkpoints": os.path.join(out, "finetune"),
                                  "load_checkpoints": os.path.join(out, "pretrained.pt")})
            print(f"seed {seed}: official fine-tuning, prediction length {pred_len}", flush=True)
            exp = official_exp.Exp_TSMTM(args)  # builds the forecasting model and loads the pretrained weights
            exp.train(f"pl{pred_len}")  # official: early stopping on the validation loss, best epoch loaded back
            mse, mae = test(exp)
            results.append({"seed": seed, "pred_len": pred_len, "mse": mse, "mae": mae,
                            "published_mse": published["mse"], "published_mae": published["mae"]})
            print(f"  {pred_len}: MSE {mse:.3f} (published {published['mse']}), MAE {mae:.3f} (published {published['mae']})", flush=True)

    results = pd.DataFrame(results)
    results.to_csv(os.path.join(folder, "results.csv"), index=False)
    means = results.groupby("pred_len")[["mse", "mae", "published_mse", "published_mae"]].mean()
    means.loc["avg"] = means.mean()
    within = ((means.mse - means.published_mse).abs() <= 0.01) & ((means.mae - means.published_mae).abs() <= 0.01)
    print(means.assign(within_0_01=within).round(3))
    print(f"Done: {folder}")


if __name__ == "__main__":
    main(sys.argv[1])
