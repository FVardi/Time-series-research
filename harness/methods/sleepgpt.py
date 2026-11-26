"""SleepGPT, unified time-frequency foundation model for sleep decoding (Nature Communications 17:1198, 2026),
official code, wrapped (D10 mode A, D19).

The official code lives unmodified in external/sleepgpt (git submodule, commit fcbb2c7). It is a PyTorch Lightning +
Sacred project that reads preprocessed PSG files, so main.py is not run. Used as they are: the configuration defaults
(main/config.py:config), the model Model_Pre (main/modules/backbone_pretrain.py) with its MultiWayTransformer, its
forward/training_step and the three objectives (main/modules/objectives.py), the optimiser and schedule
(main/modules/get_optm.py:set_schedule: AdamW, timm cosine with warm-up, stepped per optimiser step), the patch-mask
draw (main/datasets/new_base_dataset.py:Aug_BaseDataset.mask_strategy) and the augmentations (main/transforms).
Written out below: the batch building of the dataset's collate() and the loop Lightning runs (gradient accumulation,
16-bit mixed precision as precision '16-mixed', the scheduler stepped after each optimiser step).

What one training step does (official Model_Pre.forward):
    input    = one window = one "30-s epoch" (C channels x 15 patches); spectrogram per channel: STFT, Hann window of
               one patch, hop half a patch, n_fft 256, first 100 bins, 10*log10, standardised per frame
    tokens   = per channel 15 time patches (grouped Conv1d) and 15 spectrogram patches (2 frames x 100 bins, Conv2d),
               plus a time and a frequency [CLS]; channel, position and type embeddings; multiway Transformer
               (time / frequency / shared feed-forward experts, the last layers time-frequency)
    mtm      = 75 % of the time patches (drawn per sample by the dataset) and 75 % of the frequency patches replaced by
               a mask token; L1 reconstruction of the masked patches in both domains
    itc      = contrastive loss between the time-only and frequency-only [CLS] projections (and of the
               time-frequency experts), learnable temperature
    itm      = time/frequency matching with hard negatives drawn from the contrastive similarities
    loss     = sum of the active losses
Two stages (paper, Methods; D294): stage 1 = mtm + itc + itm, stage 2 = mtm only, continued on the same weights with a
new optimiser and the stage-2 settings (the official stage 2 is a new Model_Pre that loads all stage-1 weights).

Departures (D294):
  length:    each window is treated as one 30-s epoch: patch = 2 * (L // 30) samples (the official 15 patches, even so
             the half-patch hop gives exactly 30 frames), the window is cut to 15 patches; the spectrogram's n_fft is
             raised to the patch where the patch is longer than 256 (Paderborn, Speech Commands), as torch.stft needs;
             see spectrogram() for short windows (same values as the code).
  channels:  one channel slot per channel of the data (random_choose_channels = C; all slots present).
  batches:   a final stage-1 batch of one series is dropped (hard-negative sampling needs a second series).
  single GPU: the code gathers across GPUs (torch.distributed); here one process: the gathered lists are the local
             batch (the code's multi-GPU branch with world size 1). Stage-1 learning rate: see the config.
  P7:        the harness standardises each channel; the dataset's own fixed PSG normalisation is not used.
  memory:    activation checkpointing on the multichannel datasets (D295); same results, see checkpoint_blocks().
Representation: the time [CLS] and frequency [CLS] after the final norm, concatenated (2 x width) (D294), from the
official Model_Pre.infer without masking.

    pretrain(X, settings, device) -> (model, loss per epoch)
    encode(model, X)              -> one vector per series
    save(model, path)
"""

import ast
import contextlib
import importlib
import importlib.machinery
import inspect
import sys
import textwrap
import types
import warnings

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint

from harness.methods.external import import_official


def stub_if_missing(name, **attributes):
    """Put an empty module in sys.modules if `name` cannot be imported. The official files import h5py and pyarrow
    (PSG file reading), transformers (two schedules not used here) and pynvml (GPU memory printing); none is used by
    the parts called here and none is a harness dependency. An installed module is used as is."""
    try:
        importlib.import_module(name)
    except ImportError:
        sys.modules[name] = types.ModuleType(name)
        sys.modules[name].__spec__ = importlib.machinery.ModuleSpec(name, None)  # torch._dynamo looks up specs
        for key, value in attributes.items():
            setattr(sys.modules[name], key, value)


stub_if_missing("h5py")
stub_if_missing("pyarrow")
stub_if_missing("pynvml")
stub_if_missing("transformers", get_polynomial_decay_schedule_with_warmup=None, get_cosine_schedule_with_warmup=None)

# main/__init__.py and main/datasets/__init__.py import every dataset module, so both are skipped.
official = import_official("sleepgpt", "main.modules.backbone_pretrain", local_names=("main",), stub_packages=("main",))


class SacredExperiment:
    """Stand-in for sacred.Experiment while main/config.py is imported: its decorators return the plain functions.
    (sacred 0.8.7 does not import on Python 3.14: pkgutil.find_loader and pkg_resources are gone.)"""
    def __init__(self, *args, **kwargs):
        pass

    def config(self, f):
        return f

    named_config = config


def config_values(f):
    """What sacred's ConfigScope does with a config function: run its body and keep the local variables."""
    body = ast.parse(textwrap.dedent(inspect.getsource(f))).body[0].body
    values = {}
    exec(compile(ast.Module(body, []), inspect.getsourcefile(f), "exec"), f.__globals__, values)
    return values


saved_sacred = sys.modules.get("sacred")
sys.modules["sacred"] = types.ModuleType("sacred")
sys.modules["sacred"].Experiment = SacredExperiment
try:
    official_config = import_official("sleepgpt", "main.config", local_names=("main",), stub_packages=("main",))
finally:
    del sys.modules["sacred"]
    if saved_sacred is not None:
        sys.modules["sacred"] = saved_sacred
official_data = import_official("sleepgpt", "main.datasets.new_base_dataset", local_names=("main",),
                                stub_packages=("main", "main.datasets"))
T = types.SimpleNamespace(**official_data.keys_to_transforms.__globals__)  # main/transforms/__init__.py
official_objectives, official_optm = official.objectives, official.get_optm


class OneProcess:
    """torch.distributed as seen by one process with world size 1: all_gather leaves the gathered list as it is,
    which the code then drops ([local] + gathered[:0] + gathered[1:]), so only the local batch is used."""
    is_available = staticmethod(lambda: True)
    is_initialized = staticmethod(lambda: True)
    get_world_size = staticmethod(lambda: 1)
    get_rank = staticmethod(lambda: 0)
    all_gather = staticmethod(lambda out, tensor: None)


official_objectives.dist = OneProcess  # module-level references in the official files, replaced at run time
official_optm.dist = OneProcess


def check_settings(s):
    """Stop if any setting is still an open placeholder (null in the YAML)."""
    def walk(d, path):
        for k, v in d.items():
            if isinstance(v, dict):
                walk(v, f"{path}{k}.")
            elif v is None:
                raise ValueError(f"sleepgpt.{path}{k} is not set (placeholder); see docs/methods/sleepgpt.md")
    walk(s, "")


def patch_size(length):
    """Samples per patch: 15 patches per window as the official 30-s epoch of 200-sample patches, even (D294)."""
    patch = 2 * (length // 30)
    if patch == 0:
        raise ValueError(f"windows of {length} samples are shorter than 30 samples")
    return patch


def spectrogram(transformer, x, attn_mask, aug=False):
    """Official MultiWayTransformer.get_fft (Hann window of one patch, hop half a patch, n_fft 256, first 100 bins,
    10*log10, standardised per frame), computed so that it also runs where the official call cannot (D294):
      - n_fft = max(256, patch): torch.stft needs n_fft >= the window (Paderborn, Speech Commands);
      - the code's centred STFT reflect-pads n_fft/2 samples per side, which torch refuses when the window is not
        longer than that (BasicMotions, UCI-HAR). The Hann window covers only the middle `patch` samples of each
        n_fft frame, so only patch/2 padded samples per side are ever weighted: these are reflect-padded, the rest
        zero-padded, and the STFT is taken uncentred. The result is the official one wherever that runs (tested)."""
    patch, hop = transformer.patch_size, transformer.hop_length
    n_fft = max(256, patch)
    window = torch.hann_window(patch, device=x.device)
    res = []
    for c in transformer.choose_channels:
        xc = F.pad(x[:, c].unsqueeze(1), (patch // 2, patch // 2), mode="reflect").squeeze(1)
        xc = F.pad(xc, (n_fft // 2 - patch // 2, n_fft // 2 - patch // 2))
        spec = torch.stft(xc, n_fft, hop, patch, window, center=False, return_complex=False)
        magnitude = torch.sqrt(spec[..., 0] ** 2 + spec[..., 1] ** 2)[:, :100, 1:]
        log_magnitude = (10 * torch.log10(magnitude + 1e-8)).transpose(-2, -1)
        mean, std = log_magnitude.mean(dim=-1), log_magnitude.std(dim=-1).unsqueeze(-1)
        res.append(torch.where(std != 0, (log_magnitude - mean.unsqueeze(-1)) / std, 0))
    return torch.stack(res, dim=1), attn_mask.clone()


def model_config(s, channels, patch, stage):
    """The official default configuration (config.py:config) with the settings of this run; every setting that
    changes results is in the YAML (configs/methods/sleepgpt.yaml)."""
    cfg = config_values(official_config.config)  # the defaults of main/config.py:config
    st = s[stage]
    cfg.update(
        mode="pretrain", model_arch=s["model_arch"], patch_size=patch,
        epoch_duration=30, fs=patch // 2,  # 30 s x fs = 15 patches (PatchEmbed: num_patches = 30 * fs // patch)
        random_choose_channels=channels, actual_channels=None, time_only=False, fft_only=False,
        loss_names=official_config._loss_names({k: 1 for k in st["losses"]}),
        mask_ratio=[s["mask_ratio"]], drop_path_rate=s["drop_path_rate"], loss_function=s["loss_function"],
        load_path="", visual=False,
        batch_size=st["batch_size"], accum_iter=st["accum_iter"], lr=st["lr"], min_lr=st["min_lr"],
        warmup_lr=st["warmup_lr"], warmup_steps=st["warmup_steps"], weight_decay=st["weight_decay"],
        optim=s["optimizer"], lr_policy=s["lr_policy"], Lambda=1.0, lr_mult=1, dist_on_itp=True,
        get_param_method="no_layer_decay",
    )
    return cfg


def build(s, channels, length):
    """The official Model_Pre with all three pretraining heads (the stage-1 model)."""
    patch = patch_size(length)
    model = official.Model_Pre(model_config(s, channels, patch, "stage1"))
    model.transformer.official_get_fft = model.transformer.get_fft  # kept for the test against it
    model.transformer.get_fft = lambda x, attn_mask, aug=False: spectrogram(model.transformer, x, attn_mask, aug)
    model.first_log_gpu = True  # skip the official GPU-memory printing (needs pynvml)
    model.length, model.n_channels, model.encode_batch_size = 15 * patch, channels, s["encode_batch_size"]
    return model


def checkpoint_blocks(model):
    """Activation checkpointing (D295): each Transformer block's activations are recomputed in the backward pass
    instead of stored (torch.utils.checkpoint, random state restored for the recomputation, so dropout paths repeat).
    Same results, far less memory, about a third more compute. Not in the official code."""
    for block in model.transformer.blocks:
        forward = block.forward

        def checkpointed(*args, forward=forward, **kwargs):
            if not torch.is_grad_enabled():
                return forward(*args, **kwargs)
            return torch.utils.checkpoint.checkpoint(forward, *args, use_reentrant=False, **kwargs)
        block.forward = checkpointed


def augmentations(keys, patch):
    """Official keys_to_transforms(keys, ['full']), with Permutation over this run's patches (official: 200 samples,
    the patch length) (D294). Without labels the code's RandomTimeShift and RandomTimeInverted change nothing."""
    table = list(T._idx_to_transforms)  # official order: 0 amplitude scale, 1 time shift, 2 DC shift, 3 noise,
    table[6] = T.Permutation(patch_size=patch)  # 4 band-stop, 5 zero masking, 6 patch permutation, 7 time inversion
    return T.Multi_Transform([T.Compose([T.default()] + [table[k] for k in keys], mode="full")], show_param=False)


def mask_drawer(channels, ratio, strategies):
    """The dataset object whose official mask_strategy() draws the time-patch mask of one sample (1 = masked)."""
    ds = official_data.Aug_BaseDataset.__new__(official_data.Aug_BaseDataset)  # only the attributes the draw reads
    ds.choose_channels, ds.num_patches = np.arange(channels), 15
    ds.mask_ratio, ds.mask_strategies, ds.print_mask_len = ratio, strategies, False
    return ds


def make_batch(x, augment, drawer):
    """Official collate() for series with every channel present: per sample the mask draw, then the augmentations.
    x: (batch, channels, length) float tensor (standardised by the harness, P7)."""
    channels = x.shape[1]
    present = [np.arange(c * 15, (c + 1) * 15) for c in range(channels)]
    epochs, masks = [], []
    for sample in x:
        masks.append(drawer.mask_strategy(present, True))
        epochs.append(augment(sample.clone()))
    return {"epochs": [torch.stack(epochs).float()], "mask": [torch.ones(len(x), channels)],
            "random_mask": [torch.stack(masks)]}


@contextlib.contextmanager
def data_rng(state):
    """Run the batch building on its own torch random stream, as the code's DataLoader workers do: the official
    channel-mask draw calls torch.manual_seed(1), which must not reach the model's random draws. state: [tensor]."""
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(state[0])
        yield
        state[0] = torch.get_rng_state()


@contextlib.contextmanager
def cpu_device_index():
    """The official contrastive loss calls .to(device=x.get_device()), which is -1 (an error) for CPU tensors; on CPU
    the tensor's device is given instead. No effect on CUDA."""
    original = torch.Tensor.get_device
    torch.Tensor.get_device = lambda t: t.device if not t.is_cuda else original(t)
    try:
        yield
    finally:
        torch.Tensor.get_device = original


def run_stage(model, X, s, stage, device, data_state):
    """One pretraining stage: the loop Lightning runs for main.py (shuffled loader, drop_last False, gradient
    accumulation with the loss divided by accum_iter, '16-mixed' on CUDA, scheduler stepped per optimiser step)."""
    st = s[stage]
    cfg = model_config(s, model.n_channels, model.transformer.patch_size, stage)
    model.hparams.config.update(loss_names=cfg["loss_names"])  # Model_Pre._set_task reads the active losses here
    n = len(X)
    batch_size = min(st["batch_size"], n)  # D277
    batches_per_epoch = -(-n // batch_size)
    max_steps = batches_per_epoch * st["epochs"] // st["accum_iter"]  # get_optm.set_schedule
    fake = types.SimpleNamespace(hparams=types.SimpleNamespace(config=cfg), named_parameters=model.named_parameters,
                                 transformer=model.transformer, trainer=types.SimpleNamespace(max_steps=max_steps))
    (opt,), (sched,) = official_optm.set_schedule(fake)
    sched = sched["scheduler"]
    augment = augmentations(st["augmentations"], model.transformer.patch_size)
    # official mask_strategies: None = random patches only; 'all' = per sample one of random patches / whole
    # channels / the last patches, a third each. The YAML writes None as 'patches'.
    strategies = None if st["mask_strategies"] == "patches" else st["mask_strategies"]
    drawer = mask_drawer(model.n_channels, s["mask_ratio"], strategies)
    cuda = device.type == "cuda" if isinstance(device, torch.device) else str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=cuda and s["mixed_precision"])
    data = torch.from_numpy(np.ascontiguousarray(np.transpose(X, (0, 2, 1)))).float()
    model.train()
    step, log = 0, []
    for epoch in range(st["epochs"]):
        order = torch.randperm(n)  # shuffle=True
        losses = []
        for i in range(batches_per_epoch):
            idx = order[i * batch_size:(i + 1) * batch_size]
            if len(idx) < 2 and "itm" in st["losses"]:
                continue  # D294: hard negatives need a second series
            with data_rng(data_state):
                batch = make_batch(data[idx], augment, drawer)
            batch = {k: [t.to(device) for t in v] for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.float16, enabled=cuda and s["mixed_precision"]), \
                    (contextlib.nullcontext() if cuda else cpu_device_index()):
                loss = model.training_step(batch)  # official: forward + sum of the active losses
            scaler.scale(loss / st["accum_iter"]).backward()
            losses.append(loss.item())
            if (i + 1) % st["accum_iter"] == 0 or i == batches_per_epoch - 1:
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
                step += 1
                sched.step_update(step)  # Model_Pre.lr_scheduler_step: step_update(global_step)
        log.append(float(np.mean(losses)))
        print(f"  {stage} epoch {epoch + 1}: loss {log[-1]:.4f}", flush=True)
    return log


def pretrain(X, s, device, train=True):
    """Pretrain SleepGPT on unlabelled training series X (series, time, channels): stage 1, then stage 2.

    s: the 'sleepgpt' section of the config; every setting is given explicitly.
    train: False returns the model as built, untrained (random-init baseline, D134).
    Returns Model_Pre and the mean training loss per epoch (stage 1 then stage 2).
    """
    check_settings(s)
    n, length, channels = X.shape
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*self.log.*")  # Lightning: no Trainer attached
        model = build(s, channels, length).to(device)
        if not train:
            return model, []
        if s["activation_checkpointing"]:  # D295: memory only, same results
            checkpoint_blocks(model)
        X = X[:, :model.length, :]  # D294: cut to 15 patches
        # the batch building's own random stream, seeded from the run's (as DataLoader workers are)
        data_state = [torch.Generator().manual_seed(int(torch.randint(2 ** 62, ()))).get_state()]
        log = run_stage(model, X, s, "stage1", device, data_state)
        log += run_stage(model, X, s, "stage2", device, data_state)
    return model, log


@torch.no_grad()
def encode(model, X):
    """One vector per series: time [CLS] and frequency [CLS] after the final norm (2 x width), evaluation mode."""
    model.eval()
    if X.shape[2] != model.n_channels:
        raise ValueError(f"the model was trained on {model.n_channels} channel(s), the data have {X.shape[2]}")
    device = next(model.parameters()).device
    data = torch.from_numpy(np.ascontiguousarray(np.transpose(X[:, :model.length, :], (0, 2, 1)))).float()
    out = []
    for x in torch.split(data, model.encode_batch_size):
        x = x.to(device)
        ones = torch.ones(len(x), model.n_channels, device=device)
        fft, mask_fft = model.transformer.get_fft(x, ones)  # official forward(): spectrogram, then attention masks
        batch = {"epochs": (x, fft), "mask": model.get_attention_mask(ones, mask_fft)}
        r = model.infer(batch, time_mask=False)  # official: no masking
        out.append(torch.cat([r["time_feats"][:, 0], r["fft_feats"][:, 0]], dim=1).float().cpu())
    return torch.cat(out).numpy()


def save(model, path):
    """Save the weights encode() uses: the Transformer and the type embeddings."""
    torch.save({"transformer": model.transformer.state_dict(),
                "token_type_embeddings": model.token_type_embeddings.state_dict()}, path + ".pt")
