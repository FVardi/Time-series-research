"""FEI, Frequency-masked Embedding Inference (Fu & Hu, AAAI 2025), official code, wrapped (D10 mode A, D19).

The official code lives unmodified in external/fei (git submodule, commit 0b6d369). Its experiment.py
reads fixed dataset folders and writes logs into the repository, so it is not run. The model class
FEIModel (models/pretrain_models.py) is used as it is: input embedding, 1D ResNet, projector
("subspace mapper"), mask encoder, the two predictors, the EMA copies, the forward pass, the loss
(compute_loss) and the EMA update (iter_end). Only the loop of TrainableModule.train_model is written
out below (pretraining part, without the validation pass and early stopping, D288).

What one training step does (official):
    masks = M: for each series, a share U(0, 0.7) of the rFFT bins set to 0 (discrete masks)
    x'    = irfft(rfft(x) * M): the target series, frequency bands removed
    u     = projector(mean over time of encoder(x)),  u' = EMA projector(EMA encoder(x'))
    m     = (1 - M) W / sqrt(k): the mask embedding (k = number of removed bins)
    loss  = MSE(u', P1(u + sg(m))) + MSE(m, P2(u' - sg(u)))   (nn.MSELoss, mean over elements)
    then: optimiser step; EMA update of input embedding, encoder and projector with a momentum
          that rises linearly from 0.995 to 1 over all training steps (code; the paper gives 0.995, D288)

Departures from the official code (D288):
  masks:    drawn fresh for every batch (draw_masks below), with the official distribution; the code
            draws a pool of batch size x 1,000 masks before training and samples from it.
  length:   a fixed number of epochs (100, the official maximum); the code stops early on SleepEEG's
            validation loss (patience 5).
  channels: the first convolution takes C channels instead of 1 (the official loader keeps channel 0);
            every channel gets the same mask, as the official apply_freq_reduce_mask does.

    pretrain(X, settings, device) -> (model, loss per epoch)
    encode(model, X)              -> one vector per series (1,024 values)
    save(model, path)
"""

import importlib
import importlib.machinery
import sys
import types

import numpy as np
import torch

from harness.methods.external import import_official


def stub_if_missing(name, **attributes):
    """Put an empty module in sys.modules if `name` cannot be imported.

    The official model file imports matplotlib (plots) and torch.utils.tensorboard (logging); neither is
    used by the parts called here, and neither is a harness dependency. An installed module is used as is.
    """
    try:
        importlib.import_module(name)
    except ImportError:
        sys.modules[name] = types.ModuleType(name)
        sys.modules[name].__spec__ = importlib.machinery.ModuleSpec(name, None)  # torch._dynamo looks up specs
        for key, value in attributes.items():
            setattr(sys.modules[name], key, value)


stub_if_missing("matplotlib", use=lambda *a, **k: None)
stub_if_missing("matplotlib.pyplot")
stub_if_missing("torch.utils.tensorboard", SummaryWriter=None)

# The official files import each other as 'models.*', 'train.*', 'util.*', 'config.*'.
NAMES = ("models", "train", "util", "config")
official = import_official("fei", "models.pretrain_models", local_names=NAMES)


def check_settings(s):
    """Stop if any setting is still an open placeholder (null in the YAML)."""
    def walk(d, path):
        for k, v in d.items():
            if isinstance(v, dict):
                walk(v, f"{path}{k}.")
            elif v is None:
                raise ValueError(f"fei.{path}{k} is not set (placeholder); see docs/methods/fei.md")
    walk(s, "")


def official_config(s, length, batch_size, device):
    """The official FEIConfig with every value FEIModel reads set from the settings (no official default left)."""
    c = official.FEIConfig()
    c.pretrain_sample_length = length  # sizes the mask: length // 2 + 1 rFFT bins
    c.pretrain_batch_size = batch_size
    c.pretrain_epoch = s["epochs"]  # also sets the length of the EMA ramp (iter_end)
    c.encoder_size = s["encoder_size"]
    c.stride = s["stride"]
    c.feature_fusion = s["feature_fusion"]
    c.exponential_moving_average_rate = s["ema_momentum"]
    c.reduce_mask_ratio = list(s["mask_ratio"])
    c.mask_type = "discrete"  # the only type draw_masks implements (paper: DFM, Table 17)
    c.target_num = 1  # one target series per input (code)
    c.device = device
    return c


def draw_masks(n, length, ratio, device):
    """Fresh frequency masks, shape (n, 1, length // 2 + 1); 1 = bin kept, 0 = bin removed (D288).

    Same distribution as the official get_batch_discrete_freq_mask: per series a number of removed bins
    k drawn uniformly from round(ratio[0] * F) ... round(ratio[1] * F) (F = number of bins), then k bins
    chosen at random. Here the k bins are those with the k lowest ranks in a random order.
    """
    f = length // 2 + 1
    k = torch.randint(round(ratio[0] * f), round(ratio[1] * f) + 1, (n, 1), device=device)
    rank = torch.rand(n, f, device=device).argsort(dim=1).argsort(dim=1)  # each bin's place in a random order
    return (rank >= k).float().unsqueeze(1)


def widen_input(model, channels):
    """Several channels (D288): the first convolution of the input embedding takes `channels` inputs.

    Its EMA copy is set to the same weights (θ'_0 = θ_0, as at construction). Unchanged for one channel.
    """
    if channels == 1:
        return
    for embedding in (model.input_embedding, model.mom_input_embedding):
        old = embedding.embedding[1]  # official: Transpose, Conv1d(1, 16, 3, padding 1, no bias), BN, GELU, AvgPool, Transpose
        embedding.embedding[1] = torch.nn.Conv1d(channels, old.out_channels, kernel_size=old.kernel_size,
                                                 stride=old.stride, padding=old.padding, bias=False)
    model.mom_input_embedding.load_state_dict(model.input_embedding.state_dict())
    model.mom_input_embedding.requires_grad_(False)
    model.to(model.config.device)


def pretrain(X, s, device, train=True):
    """Pretrain FEI on unlabelled training series X (series, time, channels).

    s: the 'fei' section of the config; every setting is given explicitly.
    train: False returns the model as built, untrained (random-init baseline, D134).
    Returns the model and the mean training loss per epoch.
    """
    check_settings(s)
    n, length, channels = X.shape
    if length % 2:  # the official irfft returns length - 1 samples for an odd length
        raise ValueError(f"FEI needs an even series length; got {length}")
    batch_size = min(s["batch_size"], n)  # D277: at most one batch of all series (TS2Vec's official rule)
    model = official.FEIModel(official_config(s, length, batch_size, device))
    widen_input(model, channels)
    model.encode_batch_size, model.n_channels = s["encode_batch_size"], channels  # kept for encode()
    if not train:
        return model, []

    data = torch.utils.data.TensorDataset(torch.from_numpy(X.astype(np.float32)))  # (n, time, channels), 32-bit (D23)
    loader = torch.utils.data.DataLoader(data, batch_size=batch_size, shuffle=True, drop_last=s["drop_last"],
                                         num_workers=0)  # official prepare_data: shuffled, drop_last False
    if len(loader) == 0:
        raise ValueError(f"no training batch: {n} series, batch size {batch_size}")
    # The official forward takes its masks from select_masks(size, pool); here they are drawn fresh (D288).
    ratio = s["mask_ratio"]
    model.select_masks = lambda size, pool: draw_masks(size, length, ratio, device)
    model.train_loader = loader  # iter_end reads the number of steps per epoch for the EMA ramp
    model.criterion = torch.nn.MSELoss()  # official pre_train: criterion=nn.MSELoss()

    # Optimiser and schedule as official pre_train (AdamW without weight_decay = PyTorch's 0.01; ExponentialLR).
    o = s["optimizer"]
    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=o["lr"],
                            betas=tuple(o["betas"]), eps=o["eps"], weight_decay=o["weight_decay"])
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, s["lr_gamma"])

    log = []
    for epoch in range(1, s["epochs"] + 1):
        model.train()  # official epoch_start (the EMA branch too, as the code does)
        losses = []
        for step, (x,) in enumerate(loader):
            x = x.to(device)
            loss = model.compute_loss(x, None, None)  # official forward and loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            model.iter_end(step)  # official EMA update
            losses.append(loss.item())
        model.emb_pred_loss.clear()  # per-step logs the official compute_loss keeps; not needed here
        model.mask_pred_loss.clear()
        log.append(float(np.mean(losses)))
        print(f"  epoch {epoch}: loss {log[-1]:.4f}", flush=True)
        sched.step()
    return model, log


@torch.no_grad()
def encode(model, X):
    """One vector per series: the online encoder's output averaged over time (the official classifier's
    input, feature_fusion 'mean'), in evaluation mode (batch norm with stored statistics)."""
    model.eval()
    if X.shape[2] != model.n_channels:
        raise ValueError(f"the model was trained on {model.n_channels} channel(s), the data have {X.shape[2]}")
    out = []
    for batch in torch.split(torch.from_numpy(X.astype(np.float32)), model.encode_batch_size):
        h = model.encoder(model.input_embedding(batch.to(model.config.device)))  # (batch, time, 1024)
        out.append(model.feature_fusion(h).cpu())
    return torch.cat(out).numpy()


def save(model, path):
    """Save the weights encode() uses: input embedding and encoder, as the official train_end does (model_ck.pt)."""
    torch.save({"input_embedding": model.input_embedding.state_dict(), "encoder": model.encoder.state_dict()},
               path + ".pt")
