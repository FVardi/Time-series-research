"""CRT, Cross Reconstruction Transformer (Zhang, Yang, Geng, Hong, IEEE TNNLS 2023), official code, wrapped (D10 mode A, D19).

The official code lives unmodified in external/crt (git submodule, commit 9656810). Its main.py reads the shipped HAR
files and saves the model as a pickle, so it is not run. Used as they are: CRT.py:Model (encoder TFR, cross-
reconstruction module CRT with its loss); the input layout of data_processing.py is written out in time_freq() (that
file is a script that loads a fixed path when imported); the loop of main.py:self_supervised_learning is written out
below without its pickle save.

Input (official data_processing.py): per channel [time (L) | |FFT| bins 0 .. L/2-1 | phase of those bins], length 2L.
What one training step does (official CRT.forward):
    patches  = the input cut into patches of patch_len samples (none mixes time, magnitude and phase)
    drop     = a share r of the time patches and r of the frequency patches (magnitude and phase together) removed;
               r = max(0.3, min(0.8, epoch / epochs)) (curriculum, main.py)
    tokens   = one ResNet-18 per type (time, magnitude, phase) per patch, averaged -> 128 values; CLS token per type
    encoder  = 6-layer Transformer on the kept tokens; decoder = 2-layer Transformer with mask tokens at the dropped ones
    loss     = MSE of the reconstruction of all patches + 1e-4 * instance-discrimination term (IDC)
Optimiser (main.py): Adam lr 1e-3, ReduceLROnPlateau(min, factor 0.9, patience 20) stepped with the epoch number as
the monitored value (so the rate is cut by 0.9 every 21 epochs after the first 20); kept as the code does it.

Departures (D293):
  length:    windows are cut to a multiple of 2 x patch_len (the code's assert); at patch_len 8 at most 15 samples go.
  encode():  the official TFR.forward adds the type embeddings (time / magnitude / phase) along the batch axis instead
             of the token axis (x[:m] += ... on a (batch, tokens, dim) tensor), so a series' vector would depend on its
             place in the batch. encode() adds them per token, as the pretraining (CRT.forward) does.
Representation: the mean of the three CLS tokens after the encoder (128 values), the official classifier's input.
Several channels: native (the CNNs take all channels of a patch).

    pretrain(X, settings, device) -> (model, loss per epoch)
    encode(model, X)              -> one vector per series
    save(model, path)
"""

import numpy as np
import torch
from einops import repeat
from einops.layers.torch import Rearrange

from harness.methods.external import import_official

NAMES = ("CRT", "base_models")  # the official files import each other by these names
official = import_official("crt", "CRT", local_names=NAMES)


def check_settings(s):
    """Stop if any setting is still an open placeholder (null in the YAML)."""
    def walk(d, path):
        for k, v in d.items():
            if isinstance(v, dict):
                walk(v, f"{path}{k}.")
            elif v is None:
                raise ValueError(f"crt.{path}{k} is not set (placeholder); see docs/methods/crt.md")
    walk(s, "")


def usable_length(length, patch_len):
    """The longest length the code accepts: a multiple of 2 x patch_len (its assert: 4 x patch_len divides 2L) (D293)."""
    usable = length - length % (2 * patch_len)
    if usable == 0:
        raise ValueError(f"windows of {length} samples are shorter than 2 x patch_len = {2 * patch_len}")
    return usable


def time_freq(X, length):
    """Official data_processing.py: (series, time, channels) -> (series, channels, 2 * length) =
    [time | |FFT| of the first length/2 bins | their phase], 32-bit (D23). The window is cut to `length` first (D293)."""
    time = np.transpose(X[:, :length, :], (0, 2, 1)).astype(np.float64)
    freq = np.fft.fft(time)[:, :, :length // 2]
    a, b = freq.real, freq.imag
    magnitude = np.abs(freq)
    with np.errstate(divide="ignore", invalid="ignore"):  # the code divides by a == 0 and then discards those values
        ratio = np.arctan(b / a)
    phase = np.zeros_like(a)
    phase[a > 0] = ratio[a > 0]
    phase[a < 0] = (ratio + np.sign(b) * np.pi)[a < 0]
    phase[a == 0] = (np.sign(b) * np.pi / 2)[a == 0]
    return np.concatenate([time, magnitude, phase], -1).astype(np.float32)


def pretrain(X, s, device, train=True):
    """Pretrain CRT on unlabelled training series X (series, time, channels).

    s: the 'crt' section of the config; every setting is given explicitly.
    train: False returns the model as built, untrained (random-init baseline, D134).
    Returns the official Model (encoder, CRT module, unused classifier) and the mean training loss per epoch.
    """
    check_settings(s)
    n, length, channels = X.shape
    length = usable_length(length, s["patch_len"])
    model = official.Model(seq_len=2 * length, patch_len=s["patch_len"], dim=s["dim"], num_class=s["num_class"],
                           in_dim=channels).to(device)
    model.length, model.n_channels, model.encode_batch_size = length, channels, s["encode_batch_size"]  # for encode()
    if not train:
        return model, []

    data = torch.from_numpy(time_freq(X, length))
    batch_size = min(s["batch_size"], n)  # D277: at most one batch of all series
    loader = torch.utils.data.DataLoader(data, batch_size=batch_size, shuffle=True)  # main.py: shuffled, drop_last False
    o = s["optimizer"]
    opt = torch.optim.Adam(model.parameters(), lr=o["lr"], betas=tuple(o["betas"]), eps=o["eps"],
                           weight_decay=o["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=o["plateau_factor"],
                                                       patience=o["plateau_patience"])
    model.train()  # main.py: once, before the loop
    log = []
    for epoch in range(s["epochs"]):
        ratio = max(s["min_ratio"], min(s["max_ratio"], epoch / s["epochs"]))  # official curriculum
        losses = []
        for x in loader:
            loss = model(x.to(device), ssl=True, ratio=ratio)  # official CRT.forward (beta 1e-4 is its default)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        sched.step(epoch)  # official: the epoch number is the monitored value
        log.append(float(np.mean(losses)))
        print(f"  epoch {epoch + 1}: loss {log[-1]:.4f} (drop ratio {ratio:.2f})", flush=True)
    return model, log


@torch.no_grad()
def encode_batch(encoder, x):
    """Official TFR.forward with the type embeddings added per token (D293). x: (batch, channels, 2L)."""
    batch, _, steps = x.shape
    t, m, p = x[:, :, :steps // 2], x[:, :, steps // 2: steps * 3 // 4], x[:, :, -steps // 4:]
    t, m, p = encoder.to_patch(t), encoder.to_patch(m), encoder.to_patch(p)
    patch2seq = torch.nn.Sequential(torch.nn.AdaptiveAvgPool1d(1), Rearrange("(b n) c 1 -> b n c", b=batch))
    cls = repeat(encoder.cls_token, "() n d -> b n d", b=batch)
    x = torch.cat((cls[:, 0:1], patch2seq(encoder.cnn1(t)), cls[:, 1:2], patch2seq(encoder.cnn2(m)),
                   cls[:, 2:3], patch2seq(encoder.cnn3(p))), dim=1)
    tokens = x.shape[1]
    n = tokens - 3
    m_idx, p_idx = n // 2 + 1, n * 3 // 4 + 2  # positions of the magnitude and phase CLS tokens (official)
    x[:, :m_idx] += encoder.modal_embedding[0]  # official: x[:m_idx] (batch axis); here per token
    x[:, m_idx:p_idx] += encoder.modal_embedding[1]
    x[:, p_idx:] += encoder.modal_embedding[2]
    x += encoder.pos_embedding[:, :tokens]
    x = encoder.transformer(encoder.dropout(x))
    return (x[:, 0] + x[:, m_idx] + x[:, p_idx]) / 3  # official: mean of the three CLS tokens


@torch.no_grad()
def encode(model, X):
    """One vector per series (128 values), evaluation mode, windows cut as in pretraining."""
    model.eval()
    if X.shape[2] != model.n_channels:
        raise ValueError(f"the model was trained on {model.n_channels} channel(s), the data have {X.shape[2]}")
    device = next(model.parameters()).device
    data = torch.from_numpy(time_freq(X, model.length))
    return torch.cat([encode_batch(model.encoder, b.to(device)).cpu()
                      for b in torch.split(data, model.encode_batch_size)]).numpy()


def save(model, path):
    """Save the weights encode() uses: the encoder (TFR)."""
    torch.save(model.encoder.state_dict(), path + ".pt")
