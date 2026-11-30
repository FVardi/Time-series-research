"""Example to copy for a new idea: a small convolutional autoencoder (own toy model, not from a paper)."""

import numpy as np
import torch
from torch import nn


def as_input(X):
    """(series, time, channels) -> (series, channels, time), float32."""
    return torch.from_numpy(np.ascontiguousarray(X.transpose(0, 2, 1)).astype(np.float32))


class Autoencoder(nn.Module):
    def __init__(self, channels, hidden, kernel):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv1d(channels, hidden, kernel, padding="same"), nn.ReLU(),
                                     nn.Conv1d(hidden, hidden, kernel, padding="same"), nn.ReLU(),
                                     nn.AvgPool1d(4))  # a bottleneck in time
        self.decoder = nn.Sequential(nn.Upsample(scale_factor=4),
                                     nn.Conv1d(hidden, channels, kernel, padding="same"))

    def forward(self, x):
        return self.decoder(self.encoder(x))


def pretrain(X, s, device):
    """X: unlabelled series (series, time, channels); s: the 'example' section. Returns (model, loss per epoch)."""
    model = Autoencoder(X.shape[2], s["hidden"], s["kernel"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=s["lr"])
    x, log = as_input(X), []
    for epoch in range(1, s["epochs"] + 1):
        losses = []
        for batch in torch.randperm(len(x)).split(s["batch_size"]):
            target = x[batch].to(device)
            out = model(target)
            loss = nn.functional.mse_loss(out, target[..., :out.shape[-1]])  # pooling drops up to 3 last samples
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        log.append(float(np.mean(losses)))
        print(f"  epoch {epoch}: loss {log[-1]:.4f}", flush=True)
    return model, log


@torch.no_grad()
def encode(model, X):
    """One vector per series: mean and maximum over time of the encoder's output (2 x hidden values)."""
    model.eval()
    device = next(model.parameters()).device
    out = []
    for batch in as_input(X).split(256):  # the batch size does not change the values
        z = model.encoder(batch.to(device))
        out.append(torch.cat([z.mean(dim=2), z.amax(dim=2)], dim=1).cpu())
    return torch.cat(out).numpy()
