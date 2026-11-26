"""Series2Vec (Foumani, Tan, Webb, Rezatofighi, Salehi, Data Mining and Knowledge Discovery 2024), official code,
wrapped (D10 mode A, D19).

The official code lives unmodified in external/series2vec (git submodule, commit 3d4869e). Its main.py reads its own
dataset folders and writes logs, so it is not run. Used as they are: models/Series2Vec/Series2Vec.py:Seires2Vec (two
disjoint conv encoders, attention block), its SoftDTW, filter_frequencies, Distance_normalizer, generate_list and the
RAdam optimiser (models/optimizers.py). The loop of S2V_training.py:S2V_SS_Trainer.train_epoch / SS_train_runner is
written out below, without its logging (tensorboard) and without its probe on the test set every 5 epochs (P19).

What one training step does (official train_epoch), for a batch of B series (batch, channels, time):
    rep, rep_f  = time encoder (+ attention block) and frequency encoder (on the real part of the FFT), pooled
    d_rep       = pairwise distances of rep (lower triangle), min-max normalised; d_rep_f likewise
    d_time      = "soft-DTW" (gamma 0.1) between all pairs, normalised. The code passes (batch, channels, time) where
                  SoftDTW expects (batch, time, features): the alignment runs over the channels, so for one channel
                  it is the squared Euclidean distance of the two series (kept as the code, user, D293)
    d_freq      = Euclidean distance between the FFTs after a low- or high-pass Butterworth filter (one of the two at
                  random per batch, applied along the FFT bins, rate fixed at 128 Hz), normalised
    loss        = smooth L1(d_rep, d_time) + smooth L1(d_rep_f, d_freq); gradient norm clipped at 4; RAdam
The kept model is the epoch with the lowest training loss (SaveBestModel on the training loss, as the code).

Implementation notes (no effect on the values):
  - the pairwise distances are moved to `device` instead of the hard-coded 'cuda' (official cuda_soft_DTW,
    Euclidean_Dis written out); SoftDTW uses its CPU kernel, the same recursion as the CUDA one (no numba-CUDA
    toolkit needed; the matrices are only channels x channels)
  - a last training batch of one series is dropped: it has no pair, so the official loss is undefined (it fails)
  - encode(): the official linear_prob squeezes the batch axis away for a batch of one; such a batch is encoded
    twice side by side and the first row kept (evaluation mode: batch norm uses stored statistics)
Representation: linear_prob = [time encoder; frequency encoder], pooled (2 x rep_size = 640 values), the input of
the official linear probe. Several channels: native (the spatial convolution spans all channels).

    pretrain(X, settings, device) -> (model, loss per epoch)
    encode(model, X)              -> one vector per series
    save(model, path)
"""

import copy
import importlib
import importlib.machinery
import sys
import types

import numpy as np
import torch
import torch.nn.functional as F

from harness.methods.external import import_official


def stub_if_missing(name, **attributes):
    """Put an empty module in sys.modules if `name` cannot be imported. S2V_training.py imports tensorboard, and its
    utils import ipdb, tabulate and matplotlib; none of them is used by the parts called here."""
    try:
        importlib.import_module(name)
    except ImportError:
        sys.modules[name] = types.ModuleType(name)
        sys.modules[name].__spec__ = importlib.machinery.ModuleSpec(name, None)  # torch._dynamo looks up specs
        for key, value in attributes.items():
            setattr(sys.modules[name], key, value)


stub_if_missing("torch.utils.tensorboard", SummaryWriter=None)
stub_if_missing("ipdb")
stub_if_missing("tabulate", tabulate=lambda *args, **kwargs: "")  # torch._dynamo also calls it when Python exits
stub_if_missing("matplotlib")
stub_if_missing("matplotlib.pyplot")
# utils/analysis.py evaluates plt.cm.get_cmap('Blues') when imported (a default argument of a plotting function not
# used here). matplotlib 3.9 removed cm.get_cmap; it is given back as the same lookup (or a stand-in without matplotlib).
_plt = sys.modules["matplotlib.pyplot"] if "matplotlib.pyplot" in sys.modules else importlib.import_module("matplotlib.pyplot")
if not hasattr(_plt, "cm"):
    _plt.cm = types.SimpleNamespace()
if not hasattr(_plt.cm, "get_cmap"):
    _plt.cm.get_cmap = (lambda name: sys.modules["matplotlib"].colormaps[name]) if hasattr(sys.modules["matplotlib"], "colormaps") \
        else (lambda name: None)

NAMES = ("models", "utils", "Dataset")  # the official files import each other by these top-level names
official_model = import_official("series2vec", "models.Series2Vec.Series2Vec", local_names=NAMES)
official_train = import_official("series2vec", "models.Series2Vec.S2V_training", local_names=NAMES)
official_sdtw = import_official("series2vec", "models.Series2Vec.soft_dtw_cuda", local_names=NAMES)
official_optim = import_official("series2vec", "models.optimizers", local_names=NAMES)


def check_settings(s):
    """Stop if any setting is still an open placeholder (null in the YAML)."""
    def walk(d, path):
        for k, v in d.items():
            if isinstance(v, dict):
                walk(v, f"{path}{k}.")
            elif v is None:
                raise ValueError(f"series2vec.{path}{k} is not set (placeholder); see docs/methods/series2vec.md")
    walk(s, "")


def as_input(X):
    """(series, time, channels) -> (series, channels, time), 32-bit (D23): the official layout."""
    return torch.from_numpy(np.ascontiguousarray(np.transpose(X, (0, 2, 1))).astype(np.float32))


def pair_distances(sdtw, X, device):
    """Official cuda_soft_DTW and Euclidean_Dis on `device`: all pairs (i, j), j < i, in generate_list's order."""
    index = official_train.generate_list(len(X) - 1)
    first, second = [i[0] for i in index], [i[1] for i in index]
    return X[first].to(device), X[second].to(device)


def pretrain(X, s, device, train=True):
    """Pretrain Series2Vec on unlabelled training series X (series, time, channels).

    s: the 'series2vec' section of the config; every setting is given explicitly.
    train: False returns the model as built, untrained (random-init baseline, D134).
    Returns the model (the epoch with the lowest training loss) and the mean training loss per epoch.
    """
    check_settings(s)
    n, length, channels = X.shape
    m = s["model"]
    config = {"Data_shape": (n, channels, length), "emb_size": m["emb_size"], "num_heads": m["num_heads"],
              "dim_ff": m["dim_ff"], "rep_size": m["rep_size"], "dropout": m["dropout"]}
    model = official_model.Seires2Vec(config, num_classes=m["num_class"]).to(device)  # num_class: unused output layer
    model.n_channels, model.encode_batch_size = channels, s["encode_batch_size"]  # kept for encode()
    if not train:
        return model, []

    batch_size = min(s["batch_size"], n)  # D277: at most one batch of all series
    loader = torch.utils.data.DataLoader(as_input(X), batch_size=batch_size, shuffle=True,
                                         drop_last=n % batch_size == 1)  # official: drop_last False; see notes
    o = s["optimizer"]
    opt = official_optim.RAdam(model.parameters(), lr=o["lr"], betas=tuple(o["betas"]), eps=o["eps"],
                               weight_decay=o["weight_decay"])
    sdtw = official_sdtw.SoftDTW(use_cuda=False, gamma=s["sdtw_gamma"])  # CPU kernel; see notes
    normalise = official_train.Distance_normalizer

    log, best_loss, best_state = [], float("inf"), None
    for epoch in range(1, s["epochs"] + 1):
        model.train()
        losses = []
        for x in loader:
            d_rep, d_rep_f, _, _ = model.Pretrain_forward(x.to(device))
            mask = torch.tril(torch.ones_like(d_rep), diagonal=-1).bool()  # lower triangle (official)
            d_rep = normalise(torch.masked_select(d_rep, mask))
            d_rep_f = normalise(torch.masked_select(d_rep_f, mask))
            d_time = normalise(sdtw(*pair_distances(sdtw, x, device)))
            x_f = official_train.filter_frequencies(x)  # on the CPU (scipy), as the code
            a, b = pair_distances(sdtw, x_f, device)
            d_freq = normalise(torch.norm(a.view(len(a), -1) - b.view(len(b), -1), dim=1))
            loss = F.smooth_l1_loss(d_rep, d_time) + F.smooth_l1_loss(d_rep_f, d_freq)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=s["clip_norm"])
            opt.step()
            losses.append(loss.item())
        log.append(float(np.mean(losses)))
        if log[-1] < best_loss:  # official SaveBestModel: the lowest training loss so far
            best_loss, best_state = log[-1], copy.deepcopy(model.state_dict())
        print(f"  epoch {epoch}: loss {log[-1]:.4f}", flush=True)
    model.load_state_dict(best_state)
    return model, log


@torch.no_grad()
def encode(model, X):
    """One vector per series: the official linear_prob (640 values), evaluation mode."""
    model.eval()
    if X.shape[2] != model.n_channels:
        raise ValueError(f"the model was trained on {model.n_channels} channel(s), the data have {X.shape[2]}")
    device = next(model.parameters()).device
    out = []
    for batch in torch.split(as_input(X), model.encode_batch_size):
        if len(batch) == 1:  # linear_prob squeezes a batch of one away; encode it twice, keep one (see notes)
            out.append(model.linear_prob(batch.repeat(2, 1, 1).to(device))[:1].cpu())
        else:
            out.append(model.linear_prob(batch.to(device)).cpu())
    return torch.cat(out).numpy()


def save(model, path):
    """Save the weights encode() uses: the time and frequency encoders (embed_layer, embed_layer_f)."""
    torch.save({k: v for k, v in model.state_dict().items() if k.startswith(("embed_layer.", "embed_layer_f."))},
               path + ".pt")
