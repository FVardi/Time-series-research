"""W-JEPA, Wavelet Joint-Embedding Predictive Architecture for wearable activity recognition (arXiv 2610.19411,
NeurIPS 2026 workshop "Foundation Models for the Brain and Body"), official code, wrapped (D10 mode A, D19).

The official code lives unmodified in external/wjepa (git submodule, commit 67576c9). Its main_pretrain.py reads
the six wearable datasets of the paper, so it is not run. Used as they are: SensorJEPA (wavelet tokenizer, context
encoder, predictor; models_jepa.py), RandomTubeMasking1D (util/masking.py), and from engine_pretrain.py the loss
(prediction_losses), the EMA update (update_target_encoder) and the learning-rate schedule (cosine_scheduler).
The loop of engine_pretrain.train_one_epoch is written out below without its logging (tqdm, wandb).

What one training step does (official):
    tokens  = per channel a db4 wavelet decomposition, 4 levels -> 5 bands x 2 time bins, each (mean, RMS) -> MLP
              -> 384 values, plus learned band, channel and bin embeddings: 10 tokens per channel
    masks   = 65 % of the (band, channel) pairs are targets (both time bins together), the rest is context
    pred    = predictor(context encoder(visible tokens)) at the target positions
    target  = layer norm of the EMA target encoder's output at the target positions (no gradient)
    loss    = mean |pred - target| + 0.0625 * mean relu(1 - std of pred over tokens)
    then: optimiser step; EMA update of the encoder with a momentum rising linearly from 0.998 towards 1
          over 1.25 x the training steps (code: ema_scale_factor), i.e. ending near 0.9996

Windows per epoch (official WHARCombinedPretrain_JEPA, budget 34,000): all training windows, shuffled, if there
are at most 34,000; otherwise 34,000 drawn at random. With several sources (the paper's pretraining on five
datasets, used by the transfer check) the budget is split evenly between them, drawn with replacement from a
source that has fewer windows.

Several channels: the official model takes any channel count (one channel embedding per channel, 10 tokens per
channel); every channel of a dataset is used. A series' representation is the context encoder's output for all
tokens, flattened (10 x channels x 384 values): the input of the official classification head.

    pretrain(X, settings, device, sources=None) -> (model, loss per epoch)
    encode(model, X)                           -> one vector per series
    save(model, path)
"""

import copy
import importlib
import importlib.machinery
import sys
import types

import numpy as np
import torch

from harness.methods.external import import_official


def stub_if_missing(name, **attributes):
    """Put an empty module in sys.modules if `name` cannot be imported. engine_pretrain.py imports tqdm and
    wandb for its progress bar and logging, which are not used here; an installed module is used as is."""
    try:
        importlib.import_module(name)
    except ImportError:
        sys.modules[name] = types.ModuleType(name)
        sys.modules[name].__spec__ = importlib.machinery.ModuleSpec(name, None)  # torch._dynamo looks up specs
        for key, value in attributes.items():
            setattr(sys.modules[name], key, value)


stub_if_missing("tqdm", tqdm=None)
stub_if_missing("wandb", log=None)

# The official files import each other as 'models_jepa', 'util.*', 'engine_pretrain', 'config'.
NAMES = ("models_jepa", "util", "engine_pretrain", "config")
official_model = import_official("wjepa", "models_jepa", local_names=NAMES)
official_masking = import_official("wjepa", "util.masking", local_names=NAMES)
official_engine = import_official("wjepa", "engine_pretrain", local_names=NAMES)


def check_settings(s):
    """Stop if any setting is still an open placeholder (null in the YAML)."""
    def walk(d, path):
        for k, v in d.items():
            if isinstance(v, dict):
                walk(v, f"{path}{k}.")
            elif v is None:
                raise ValueError(f"wjepa.{path}{k} is not set (placeholder); see docs/methods/wjepa.md")
    walk(s, "")


def model_config(s, channels):
    """The dict SensorJEPA reads (official keys of config.py: BASE_MODEL_CONFIG, WAVELET_CONFIG)."""
    return {"num_channels": channels, **s["encoder"], **s["predictor"], **s["wavelet"]}


def epoch_indices(sources, budget, rng):
    """Windows of one epoch, as the official WHARCombinedPretrain_JEPA._make_epoch_indices draws them."""
    total = len(sources)
    if budget >= total:  # all windows, shuffled
        return rng.permutation(total)
    groups = [np.flatnonzero(sources == g) for g in np.unique(sources)]
    per_source, remainder = divmod(budget, len(groups))
    parts = []
    for i, group in enumerate(groups):
        n = per_source + int(i < remainder)
        parts.append(rng.choice(group, size=n, replace=n > len(group)))  # with replacement only if too few
    return rng.permutation(np.concatenate(parts))


def as_input(X):
    """(series, time, channels) -> (series, channels, time), 32-bit (D23): the official [C, T] window layout."""
    return torch.from_numpy(np.ascontiguousarray(np.transpose(X, (0, 2, 1))).astype(np.float32))


def pretrain(X, s, device, sources=None, train=True):
    """Pretrain W-JEPA on unlabelled training series X (series, time, channels).

    s: the 'wjepa' section of the config; every setting is given explicitly.
    sources: optional source dataset per series (the transfer check); None = one source.
    train: False returns the model as built, untrained (random-init baseline, D134).
    Returns the model (context encoder, predictor, EMA target encoder) and the mean training loss per epoch.
    """
    check_settings(s)
    n, length, channels = X.shape
    model = official_model.SensorJEPA(model_config(s, channels)).to(device)
    model.target_encoder = copy.deepcopy(model.context_encoder).requires_grad_(False)  # official: EMA copy
    model.encode_batch_size, model.n_channels = s["encode_batch_size"], channels  # kept for encode()
    if not train:
        return model, []

    sources = np.zeros(n, dtype=int) if sources is None else np.asarray(sources)
    batch_size = min(s["batch_size"], n)  # D277: at most one batch of all series
    masking = official_masking.RandomTubeMasking1D(num_patches=model.context_encoder.num_patches,
                                                   mask_ratio=s["mask_ratio"])
    o = s["optimizer"]  # official main_pretrain: AdamW over the context encoder and predictor
    opt = torch.optim.AdamW([p for name, p in model.named_parameters() if not name.startswith("target_encoder.")],
                            lr=o["lr"], betas=tuple(o["betas"]), eps=o["eps"], weight_decay=o["weight_decay"])
    lr_schedule = official_engine.cosine_scheduler(o["lr"], o["min_lr"], s["epochs"], o["warmup_epochs"])
    steps_per_epoch = -(-min(s["budget"], n) // batch_size)  # DataLoader with drop_last False
    total_steps = int(steps_per_epoch * s["epochs"] * s["ema"]["scale_factor"])  # official train_one_epoch
    rng = np.random.default_rng(int(np.random.randint(2**31)))  # follows the run's seed (runs.set_seed)
    data = as_input(X)

    log, step = [], 0
    for epoch in range(s["epochs"]):
        for group in opt.param_groups:
            group["lr"] = lr_schedule[epoch]  # official: one learning rate per epoch
        model.train()
        model.target_encoder.eval()
        losses = []
        order = epoch_indices(sources, s["budget"], rng)
        for start in range(0, len(order), batch_size):
            x = data[order[start:start + batch_size]].to(device)
            context_mask, target_mask = masking.sample_indices(len(x), device=device)
            features = model.context_encoder.patch_embed.extract_features(x)  # shared by both encoders (official)
            context = model.context_encoder(x, context_mask, wavelet_features=features)
            with torch.no_grad():
                targets = model.target_encoder(x, wavelet_features=features)
                targets = official_masking.gather_tokens(targets, target_mask)
                targets = torch.nn.functional.layer_norm(targets, (targets.shape[-1],))
            predictions = model.predictor(context, context_mask, target_mask)
            feature_loss, reg_loss = official_engine.prediction_losses(predictions, targets, s["reg_coeff"])
            loss = feature_loss + s["reg_coeff"] * reg_loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            momentum = s["ema"]["start"] + (s["ema"]["end"] - s["ema"]["start"]) * step / total_steps
            official_engine.update_target_encoder(model.context_encoder, model.target_encoder, momentum)
            step += 1
            losses.append(loss.item())
        log.append(float(np.mean(losses)))
        print(f"  epoch {epoch + 1}: loss {log[-1]:.4f}", flush=True)
    return model, log


@torch.no_grad()
def encode(model, X):
    """One vector per series: the context encoder's output for all tokens, flattened (the official classification
    head's input; 10 x channels x 384 values), in evaluation mode."""
    model.eval()
    if X.shape[2] != model.n_channels:
        raise ValueError(f"the model was trained on {model.n_channels} channel(s), the data have {X.shape[2]}")
    device = next(model.parameters()).device
    out = [model.context_encoder(batch.to(device)).flatten(1).cpu()
           for batch in torch.split(as_input(X), model.encode_batch_size)]
    return torch.cat(out).numpy()


def save(model, path):
    """Save the weights encode() uses: the context encoder (the official fine-tuning loads it, not the target)."""
    torch.save(model.context_encoder.state_dict(), path + ".pt")
