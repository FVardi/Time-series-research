"""M11 (a): TS2Vec plus time-frequency consistency at the top level only.

TS2Vec (official encoder, crops and hierarchical loss) is unchanged; one term is added:

    crop i  --TS2Vec encoder--> max-pool over time --projector--> z_T,i
    |FFT(crop i)| --TF-C frequency branch and its projector-----> z_F,i        i = 1, 2 (TS2Vec's two crops)

    loss = lambda * L_TS2Vec + (1 - lambda) * C
    C    = mean of NT-Xent over (z_T,1 z_F,1), (z_T,1 z_F,2), (z_T,2 z_F,1), (z_T,2 z_F,2)

C is TF-C's "positives" term (D122), with TS2Vec's second crop in the place of TF-C's augmented view. L_TS2Vec
stands where TF-C has L_T + L_F: there is no frequency-only loss.
Representation: TS2Vec's alone (max-pooled, 320 values), so it differs from TS2Vec only by the training.
"""

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from harness.methods import ts2vec
from harness.methods.external import import_official
from harness.methods.tfc import Branch, nt_xent

official = import_official("ts2vec", "ts2vec", local_names=("ts2vec", "models", "utils"))

encode = ts2vec.encode  # max-pooling over the whole series with the averaged encoder, as TS2Vec


class Consistency(nn.Module):
    """The added part: time projector, frequency branch and the term C."""

    def __init__(self, length, channels, repr_dims, s):
        super().__init__()
        self.length, self.tau = length, s["temperature"]
        hidden, out = s["freq_encoder"]["projector"]
        self.time_projector = nn.Sequential(nn.Linear(repr_dims, hidden), nn.BatchNorm1d(hidden), nn.ReLU(),
                                            nn.Linear(hidden, out))  # as the projector in TF-C's Branch
        self.freq = Branch(length, channels, s["freq_encoder"])

    def spectrum(self, crop):
        """|FFT| of a crop (batch, time, channels), zero-padded to the window length: the branch needs a fixed size."""
        return torch.fft.fft(crop.transpose(1, 2), n=self.length, dim=-1).abs()

    def forward(self, crops, outs):
        z_t = [self.time_projector(out.amax(dim=1)) for out in outs]
        z_f = [self.freq(self.spectrum(crop))[1] for crop in crops]
        return sum(nt_xent(a, b, self.tau) for a in z_t for b in z_f) / 4


def pretrain(X, s, device):
    """The official TS2Vec loop (as harness/methods/ts2vec_split.py); returns the model and the loss per iteration."""
    # the official fit() would split longer series and handle missing values; checked instead of copied
    assert X.shape[1] <= s["max_train_length"] and not np.isnan(X).any()
    model = official.TS2Vec(input_dims=X.shape[2], output_dims=s["repr_dims"], hidden_dims=s["hidden_dims"],
                            depth=s["depth"], device=device, lr=s["lr"], batch_size=s["batch_size"],
                            max_train_length=s["max_train_length"], temporal_unit=s["temporal_unit"])
    with torch.random.fork_rng(devices=[]):  # building the added part must not change TS2Vec's shuffling
        extra = Consistency(X.shape[1], X.shape[2], s["repr_dims"], s).to(device)
    optimizer = torch.optim.AdamW([*model._net.parameters(), *extra.parameters()], lr=s["lr"])
    data = TensorDataset(torch.from_numpy(X).to(torch.float))
    loader = DataLoader(data, batch_size=min(s["batch_size"], len(data)), shuffle=True, drop_last=True)

    lam, log = s["lambda"], []  # log: total loss, L_TS2Vec and C per iteration
    while len(log) < s["n_iters"]:
        for (x,) in loader:
            if len(log) >= s["n_iters"]:
                break
            x = x.to(device)

            # official: two overlapping random crops (ts2vec.py, fit)
            ts_l = x.size(1)
            crop_l = np.random.randint(low=2 ** (s["temporal_unit"] + 1), high=ts_l + 1)
            left = np.random.randint(ts_l - crop_l + 1)
            right = left + crop_l
            eleft = np.random.randint(left + 1)
            eright = np.random.randint(low=right, high=ts_l + 1)
            offset = np.random.randint(low=-eleft, high=ts_l - eright + 1, size=x.size(0))
            crop1 = official.take_per_row(x, offset + eleft, right - eleft)
            crop2 = official.take_per_row(x, offset + left, eright - left)
            out1, out2 = model._net(crop1), model._net(crop2)
            loss_ts2vec = official.hierarchical_contrastive_loss(out1[:, -crop_l:], out2[:, :crop_l],
                                                                 temporal_unit=s["temporal_unit"])

            # added: consistency between each whole crop and the spectra (lambda = 1: skipped, plain TS2Vec)
            loss_c = extra([crop1, crop2], [out1, out2]) if lam < 1 else torch.zeros((), device=device)
            loss = lam * loss_ts2vec + (1 - lam) * loss_c

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            model.net.update_parameters(model._net)  # official: the averaged encoder used for encoding
            log.append([loss.item(), loss_ts2vec.item(), loss_c.item()])
            if len(log) % 100 == 0:
                total, l_ts, l_c = np.mean(log[-100:], axis=0)
                print(f"  iterations {len(log) - 99}-{len(log)}: loss {total:.3f}, TS2Vec {l_ts:.3f}, "
                      f"consistency {l_c:.3f}", flush=True)
    return model, [row[0] for row in log]
