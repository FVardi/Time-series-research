"""TS-MTM, Temporal-Spectral Masked Time-Series Modeling (Zhang et al., KDD 2026), official code, wrapped (D10 mode A, D19).

The official code lives unmodified in external/tsmtm (git submodule, commit 264d9f2). Its run.py reads forecasting
CSV files, so it is not run. The model class models/TSMTM.py:Model is used as it is (embedding, period detection,
masks, Inception encoder, reconstruction decoder, contrastive projectors, loss); the loop of
exp/exp_tsmtm.py:Exp_TSMTM.pretrain is written out below, without its validation pass and checkpoint choice (D292).

What one training step does (official Model.pretrain):
    x     = each series normalised by its own mean and SD, every channel separately (channel-independent)
    e     = embedding (conv + sinusoidal positions) -> (time, d_model) per channel
    k     = the topk lags (32 .. length/2) of the batch-average autocorrelation of e: periods p_1 .. p_k
    per period: e folded into a (length/p, p) grid; a cross-shaped mask on 4 x 4 windows (half of them) in time, and
            removing bands of rows of the 2D spectrum (half of it) in frequency; both through the Inception encoder
    out   = the encoder outputs combined over the periods with softmax(autocorrelation) weights
    loss  = MSE(decoder(out_time + sigmoid(a) out_freq), x) + sigmoid(a1) contrastive(time) + sigmoid(a2) contrastive(freq)
The masks are fixed in the code (4 x 4 windows, ratio 0.5; 2D frequency bands, ratio 0.5); run.py's kernel_size,
seg_len and p_tmask only name the run.

Representation (D292; the paper defines none for classification): the encoder path of the official forecast()
without its forecasting head, on the clean series, averaged over time: d_model values per channel, channels side by
side. forecast() takes the periods from the batch it gets; the official test uses batches of one series, so here each
series' periods come from that series alone (series with the same periods are encoded together, which gives the same
values).

    pretrain(X, settings, device) -> (model, loss per epoch)
    encode(model, X)              -> one vector per series
    save(model, path)
"""

import importlib
import sys
import types

import numpy as np
import torch
import torch.nn.functional as F

from harness.methods.external import import_official

# The official files import each other as 'models.*', 'layers.*', 'utils.*'.
NAMES = ("models", "layers", "utils")
official_model = import_official("tsmtm", "models.TSMTM", local_names=NAMES)
official_embed = import_official("tsmtm", "layers.Embed", local_names=NAMES)


def check_settings(s):
    """Stop if any setting is still an open placeholder (null in the YAML)."""
    def walk(d, path):
        for k, v in d.items():
            if isinstance(v, dict):
                walk(v, f"{path}{k}.")
            elif v is None:
                raise ValueError(f"tsmtm.{path}{k} is not set (placeholder); see docs/methods/tsmtm.md")
    walk(s, "")


def model_args(s, length, batch_size):
    """The argument object Model reads (run.py's names), every value set from the settings."""
    m = s["model"]
    return types.SimpleNamespace(
        task_name="pretrain", seq_len=length, label_len=0, pred_len=length,  # pred_len: unused in pretraining
        output_attention=False, mask_rate=m["mask_rate"], topk=m["topk"], d_model=m["d_model"],
        e_layers=m["e_layers"], num_kernels=m["num_kernels"], dropout=m["dropout"], head_dropout=m["head_dropout"],
        embed=m["embed"], freq=m["freq"], tau=m["tau"],
        batch_size=batch_size)  # the contrastive loss reshapes by this, so every batch must have this size


def build(s, length, batch_size, device):
    """The official Model; positions beyond the official 5,000 (PositionalEmbedding max_len) are added for longer
    series (Paderborn 5,120, Speech Commands 16,000): the same sinusoids, continued (D292)."""
    model = official_model.Model(model_args(s, length, batch_size))
    if length > 5000:
        model.enc_embedding.position_embedding = official_embed.PositionalEmbedding(s["model"]["d_model"], max_len=length)
    return model.float().to(device)


def pretrain(X, s, device, train=True):
    """Pretrain TS-MTM on unlabelled training series X (series, time, channels).

    s: the 'tsmtm' section of the config; every setting is given explicitly.
    train: False returns the model as built, untrained (random-init baseline, D134).
    Returns the model and the mean training loss per epoch.
    """
    check_settings(s)
    n, length, channels = X.shape
    batch_size = min(s["batch_size"], n)  # D277: at most one batch of all series
    model = build(s, length, batch_size, device)
    model.encode_batch_size, model.n_channels = s["encode_batch_size"], channels  # kept for encode()
    if not train:
        return model, []

    data = torch.utils.data.TensorDataset(torch.from_numpy(X.astype(np.float32)))  # (n, time, channels), 32-bit (D23)
    loader = torch.utils.data.DataLoader(data, batch_size=batch_size, shuffle=True, num_workers=0,
                                         drop_last=True)  # official data_provider: shuffled, drop_last True
    # Optimiser and schedule as Exp_TSMTM.pretrain: Adam over all parameters, cosine over the epochs (stepped per epoch).
    o = s["optimizer"]
    opt = torch.optim.Adam(model.parameters(), lr=o["lr"], betas=tuple(o["betas"]), eps=o["eps"],
                           weight_decay=o["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=s["epochs"])

    log = []
    for epoch in range(1, s["epochs"] + 1):
        model.train()
        losses = []
        for (x,) in loader:
            opt.zero_grad()
            loss = model(x.to(device), None)[0]  # official pretrain(): (loss, mse, contrastive time, contrastive freq)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        sched.step()
        log.append(float(np.mean(losses)))
        print(f"  epoch {epoch}: loss {log[-1]:.4f}", flush=True)
    return model, log


def periods_per_series(model, e, channels):
    """Each series' topk periods as the official autocorrelation_based_periods gives them for a batch of that one
    series (its channels' rows). e: embedded rows (series * channels, time, d_model). Returns (series, topk) lags."""
    length = e.shape[1]
    xs_fft = torch.fft.rfft(e.permute(0, 2, 1), dim=-1)
    corr = torch.fft.irfft(xs_fft * torch.conj(xs_fft), n=length, dim=-1).mean(dim=1)  # (rows, length)
    corr[:, :32] = float("-inf")  # official: trivial lags masked
    if length // 2 < length - 1:
        corr[:, length // 2 + 1:] = -1e5  # official: lags beyond half the length
    corr = corr.reshape(-1, channels, length).mean(dim=1)  # official corr_global over the series' rows
    return torch.topk(corr, model.k, dim=-1).indices


@torch.no_grad()
def encode_group(model, e, periods):
    """The encoder part of the official forecast() for rows that share their periods: fold, encode, combine with
    softmax(autocorrelation) weights. Returns (rows, d_model, time)."""
    B, T, D = e.shape
    xs_fft = torch.fft.rfft(e.permute(0, 2, 1), dim=-1)
    corr = torch.fft.irfft(xs_fft * torch.conj(xs_fft), n=T, dim=-1).mean(dim=1)
    weights = F.softmax(corr[:, periods], dim=1)  # official period_weight: (rows, k)
    outs = []
    for period in periods:
        length = -(-T // period) * period  # padded to whole periods (official)
        out = torch.cat([e, e.new_zeros(B, length - T, D)], dim=1)
        out = out.reshape(B, length // period, period, D).permute(0, 3, 1, 2)
        out = model.encoder(out).reshape(B, D, length)[:, :, :T]  # rearrange 'b d n p -> b d (n p)', cut
        outs.append(out)
    return torch.sum(torch.stack(outs, dim=-1) * weights[:, None, None, :], dim=-1)


@torch.no_grad()
def encode(model, X):
    """One vector per series: the encoder output of the official forecast() path, averaged over time (D292);
    d_model values per channel, channels side by side. Evaluation mode (no dropout)."""
    model.eval()
    n, length, channels = X.shape
    if channels != model.n_channels:
        raise ValueError(f"the model was trained on {model.n_channels} channel(s), the data have {channels}")
    device = next(model.parameters()).device
    Z = np.zeros((n, channels * model.configs.d_model), dtype=np.float32)
    for start in range(0, n, model.encode_batch_size):
        x = torch.from_numpy(X[start:start + model.encode_batch_size].astype(np.float32)).to(device)
        b = len(x)
        # official forecast(): per-series normalisation, channels as separate rows, embedding
        x = x - x.mean(1, keepdim=True)
        x = x / torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5)
        e = model.enc_embedding(x.permute(0, 2, 1).reshape(-1, length, 1))  # (b * channels, time, d_model)
        periods = periods_per_series(model, e, channels).cpu().numpy()
        for p in np.unique(periods, axis=0):  # series with the same periods together
            idx = np.flatnonzero((periods == p).all(axis=1))
            rows = (idx[:, None] * channels + np.arange(channels)).ravel()
            out = encode_group(model, e[rows], [int(v) for v in p]).mean(dim=-1)  # (rows, d_model): mean over time
            Z[start + idx] = out.reshape(len(idx), -1).cpu().numpy()
    return Z


def save(model, path):
    """Save the weights encode() uses: embedding and encoder, as the official checkpoints (keys with 'encoder' or
    'embedding'), so the official fine-tuning can load them with transfer_weights."""
    torch.save({"model_state_dict": {k: v for k, v in model.state_dict().items() if "encoder" in k or "embedding" in k}},
               path + ".pt")
