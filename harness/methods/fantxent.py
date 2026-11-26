"""FA-NT-Xent, Frequency-Aware Contrastive Loss for Self-Supervised EEG Seizure Detection (IJCNN 2025, Tecnalia),
official code, wrapped (D10 mode A, D19).

The official code lives unmodified in external/fantxent (git submodule, commit 779822c; the code is in src/). Its
ssl_chb_mit_full_exp.py runs CHB-MIT leave-one-patient-out, so it is not run. Used as they are: models/models.py:
EnhancedAttentionLSTM (encoder + projection), loss.py:FrequencyAwareNTXentLoss, data_loaders.py:
CHBMITContrastiveDataset_v2 (the two augmented views). The loop of train_ssl is written out below without its file save.

What one training step does (official), for a batch of B series (channels, time):
    views    = two augmentations per series: one spatial (drop channels with p 0.1, or swap neighbours with p 0.1) and
               one temporal (roll by up to 15 %, Gaussian noise SD 0.01-0.05, or zero 10-20 % of the samples)
    z1, z2   = projection(encoder(view)): conv over channels and time -> 2-layer BiLSTM -> 4-head attention -> mean
    hard     = per anchor, the 20 series whose band-power profile (Welch, delta theta alpha beta gamma = 0.5-45 Hz at
               fs 128, channels averaged) lies between the 25th and 75th percentile of distances
    loss     = NT-Xent (tau 0.7) with those negatives' similarities multiplied by 1 + alpha (alpha 3)
Settings (ssl_chb_mit_full_exp.py main): Adam lr 1e-3, batch 64 with drop_last, 2 epochs, k_hard 20, fs 128.

User choices (D293): fs = 128 on every dataset (the code's value; on non-EEG data the five bands are fixed fractions of
the spectrum, not EEG rhythms); 2 epochs as the code.
Implementation note: the official loss calls np.trapz, which NumPy 2 removed; np.trapz is set to np.trapezoid (the
same function, renamed) if it is missing.
Representation: get_embedding (attention output averaged over time, 128 values), the official classifier's input.
Several channels: native (the first convolution spans all channels).

    pretrain(X, settings, device) -> (model, loss per epoch)
    encode(model, X)              -> one vector per series
    save(model, path)
"""

import numpy as np
import torch

from harness.methods.external import import_official

if not hasattr(np, "trapz"):  # NumPy 2: renamed to trapezoid (same function); the official loss calls np.trapz
    np.trapz = np.trapezoid

NAMES = ("models", "loss", "data_loaders", "utils")  # src/ files import each other by these top-level names
official_model = import_official("fantxent/src", "models.models", local_names=NAMES)
official_loss = import_official("fantxent/src", "loss", local_names=NAMES)
official_data = import_official("fantxent/src", "data_loaders", local_names=NAMES)


def check_settings(s):
    """Stop if any setting is still an open placeholder (null in the YAML)."""
    def walk(d, path):
        for k, v in d.items():
            if isinstance(v, dict):
                walk(v, f"{path}{k}.")
            elif v is None:
                raise ValueError(f"fantxent.{path}{k} is not set (placeholder); see docs/methods/fantxent.md")
    walk(s, "")


def as_input(X):
    """(series, time, channels) -> (series, channels, time), 32-bit (D23): the official layout."""
    return np.ascontiguousarray(np.transpose(X, (0, 2, 1))).astype(np.float32)


def pretrain(X, s, device, train=True):
    """Pretrain FA-NT-Xent on unlabelled training series X (series, time, channels).

    s: the 'fantxent' section of the config; every setting is given explicitly.
    train: False returns the model as built, untrained (random-init baseline, D134).
    Returns the model and the mean training loss per epoch.
    """
    check_settings(s)
    n, length, channels = X.shape
    m = s["model"]
    model = official_model.EnhancedAttentionLSTM(input_size=length, hidden_size=m["hidden_size"], n_channels=channels,
                                                 sfreq=s["fs"], lstm_hidden_size=m["lstm_hidden_size"],
                                                 lstm_layers=m["lstm_layers"], n_attention_heads=m["attention_heads"],
                                                 dropout=m["dropout"]).to(device)
    model.n_channels, model.encode_batch_size = channels, s["encode_batch_size"]  # kept for encode()
    if not train:
        return model, []

    batch_size = min(s["batch_size"], n)  # D277: at most one batch of all series
    if batch_size < s["k_hard"]:
        raise ValueError(f"batch {batch_size} is smaller than k_hard {s['k_hard']}: no {s['k_hard']} negatives per anchor")
    data = official_data.CHBMITContrastiveDataset_v2(as_input(X), np.zeros(n))  # labels unused
    loader = torch.utils.data.DataLoader(data, batch_size=batch_size, shuffle=True, drop_last=True)  # official
    criterion = official_loss.FrequencyAwareNTXentLoss(device, batch_size=batch_size, temperature=s["temperature"],
                                                       alpha=s["alpha"], k_hard=s["k_hard"], fs=s["fs"])
    o = s["optimizer"]
    opt = torch.optim.Adam(model.parameters(), lr=o["lr"], betas=tuple(o["betas"]), eps=o["eps"],
                           weight_decay=o["weight_decay"])

    log = []
    for epoch in range(1, s["epochs"] + 1):
        model.train()
        losses = []
        for anchor, aug1, aug2, _ in loader:  # official train_ssl
            anchor, aug1, aug2 = anchor.to(device), aug1.to(device), aug2.to(device)
            opt.zero_grad()
            loss = criterion(model(aug1), model(aug2), anchor)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        log.append(float(np.mean(losses)))
        print(f"  epoch {epoch}: loss {log[-1]:.4f}", flush=True)
    return model, log


@torch.no_grad()
def encode(model, X):
    """One vector per series: the official get_embedding (128 values), evaluation mode."""
    model.eval()
    if X.shape[2] != model.n_channels:
        raise ValueError(f"the model was trained on {model.n_channels} channel(s), the data have {X.shape[2]}")
    device = next(model.parameters()).device
    data = torch.from_numpy(as_input(X))
    return torch.cat([model.get_embedding(b.to(device)).cpu() for b in torch.split(data, model.encode_batch_size)]).numpy()


def save(model, path):
    """Save the weights encode() uses: everything but the projection head."""
    torch.save({k: v for k, v in model.state_dict().items() if not k.startswith("projection.")}, path + ".pt")
