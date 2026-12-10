"""Shared-private JEPA on a Herning subset (D335; step 2, D355): does it separate AE and UL into a shared block and a
private block per sensor, and how well do probes on the blocks predict the relative film thickness?

Usage (from the repository root, after herning_features.py and stage2_features.py):
    uv run python studies/shared_private/jepa_herning.py            # W-MSE (D336: matched CCA in step 2, cheap)
    uv run python studies/shared_private/jepa_herning.py vicreg     # VICReg instead (collapsed on small blocks in step 2)

Input (D355): data/derived/herning_lubricant/stage2_input.npz (stage2_features.py): per sweep 200 windows of 0.5 ms
with the log power in each 1/3-octave band (AE 12, UL 15; stage 1's best input, D348/D350), standardised per band
with the training sweeps' mean and SD (harness standard, global per channel). Labels, conditions, split and Paper 1's
statistics from shared_private_subset.npz (herning_features.py), same sweeps in the same order. (Until 9 Dec the
input was one number per sensor, the broadband log energy, D337; results/jepa_herning_<variant>*.csv.)

Model (own choices, D335/D336; the design of the Project brief, step 3 and 4 together):
- one encoder per sensor, applied to every window on its own (no interaction between windows): MLP (bands -> 64 ->
  64 -> K_SHARED + K_PRIVATE, ReLU); its output per window is split into a shared block c and a private block p;
- a sweep's embedding is the mean over its windows (as the harness's TS-JEPA pooling, D66);
- cross-sensor prediction (shared blocks only): a linear map predicts UL's sweep-mean c from AE's, and the reverse;
- within-sensor masked prediction (private blocks only): each sweep's windows are split at random into a target set
  (MASK_RATIO = 0.7 of them, TS-JEPA's mask ratio) and a context set; the context set's mean p predicts the target
  set's mean p with the identity (D340: a learned map can start negative and drive the encoder to a stationary
  point); with W-MSE both means are whitened with one matrix, from the context and target means stacked (D355, own
  choice), so whitening does not change what is compared. The sweeps are stationary recordings (user, 3 Dec), so
  the window positions carry no order to predict; the masked windows share the sweep's state with the visible ones,
  their noise does not;
- separation: normalised HSIC between a sensor's c and p over the batch (D341; Gaussian kernels on batch-standardised
  blocks, median-heuristic bandwidth; as planted_bands.py), weight SEP; it penalises any dependence, not only linear;
- anti-collapse on each of the four blocks (c_AE, c_UL, p_AE, p_UL):
    wmse (default, D336): W-MSE batch whitening (Ermolov et al., ICML 2021) of every predicted and target block
                          before the MSE;
    vicreg: VICReg's variance and covariance terms (Bardes et al., ICLR 2022: 25 / 25 / 1), prediction losses x 25.
- AdamW, lr 1e-3, weight decay 0.01, batch 256 sweeps, 100 epochs, seed 0 (as steps 2; own choices).

Evaluation on the test sweeps:
- blocks: effective rank (RankMe) of each block; canonical correlations (fitted on training sweeps, measured on test
  sweeps) between c_AE and c_UL (should be high: shared), between p_AE and p_UL (should be low: private) and between
  each sensor's c and p (should be low: separated);
- probes: harness ridge (alpha by 5-fold CV, D58/D59) at label fractions 1, 10, 100 % (harness.evaluate.label_subset,
  D170) for the relative film thickness h_rel, its log (D350), speed, temperature and load, from the blocks (shared =
  c_AE and c_UL together; private AE; private UL; shared + private AE; shared + private UL; all) and from baselines:
  the per-sweep mean and SD over windows of the same standardised input (stage 1's bar for this input; AE, UL,
  both), Paper 1's 154 MSSP statistics of the same sweeps (AE, UL, both), and the untrained (randomly initialised)
  encoder's blocks;
- information split from the block probes at 100 % (h_rel and its log): shared R² = R²(shared); unique AE = R²(all)
  - R²(shared + private UL); unique UL = R²(all) - R²(shared + private AE).

Writes results/jepa_herning_third_<variant>.csv (probes), results/jepa_herning_third_<variant>_blocks.csv (block
diagnostics) and results/jepa_herning_third_<variant>_log.csv (loss terms and RankMe every 10 epochs).
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

SEED = 0
K_SHARED = 4  # own choice: Paper 1's CCA has 4 AE-UL pairs with test rho > 0.7 (cca_pairs.csv)
K_PRIVATE = 4  # own choice: the same size
HIDDEN = 64  # own choice
MASK_RATIO = 0.7  # TS-JEPA (configs/methods/tsjepa.yaml)
EPOCHS, BATCH, LR, WEIGHT_DECAY = 100, 256, 1e-3, 0.01  # as steps 2 (own choices; AdamW weight decay as TS-JEPA)
VIC_SIM, VIC_STD, VIC_COV, VIC_EPS = 25.0, 25.0, 1.0, 1e-4  # VICReg paper
SEP = 1.0  # weight of the separation term (own choice; D-JEPA uses 0.2 with its own loss scales)
LABEL_FRACTIONS = [0.01, 0.1, 1.0]  # dataset config (configs/datasets/herning_lubricant.yaml)
LOG_EVERY = 10
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = "data/derived/herning_lubricant/shared_private_subset.npz"  # labels, split, conditions, Paper 1 statistics
INPUT = "data/derived/herning_lubricant/stage2_input.npz"  # 1/3-octave log power per 0.5 ms window (D355)
RESULTS = os.path.join(HERE, "results")


class Encoder(torch.nn.Module):
    """Per-window MLP; output (sweeps, windows, K_SHARED + K_PRIVATE)."""

    def __init__(self, d):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(d, HIDDEN), torch.nn.ReLU(), torch.nn.Linear(HIDDEN, HIDDEN),
                                       torch.nn.ReLU(), torch.nn.Linear(HIDDEN, K_SHARED + K_PRIVATE))

    def forward(self, x):
        return self.net(x)


class SharedPrivate(torch.nn.Module):
    def __init__(self, d_ae, d_ul):
        super().__init__()
        self.enc = torch.nn.ModuleDict({"AE": Encoder(d_ae), "UL": Encoder(d_ul)})
        self.cross = torch.nn.ModuleDict({"AE": torch.nn.Linear(K_SHARED, K_SHARED),  # from AE's c to UL's c
                                          "UL": torch.nn.Linear(K_SHARED, K_SHARED)})  # from UL's c to AE's c
        # private predictor: the identity (D340), so no parameters

    def blocks(self, x, sensor):
        """Per-window shared and private blocks of one sensor: (sweeps, windows, K) each."""
        h = self.enc[sensor](x)
        return h[..., :K_SHARED], h[..., K_SHARED:]


def variance_term(z):
    return F.relu(1 - torch.sqrt(z.var(0) + VIC_EPS)).mean()


def covariance_term(z):
    z = z - z.mean(0)
    cov = z.T @ z / (len(z) - 1)
    return (cov.pow(2).sum() - cov.diagonal().pow(2).sum()) / z.shape[1]


def whiten(z):
    """W-MSE: batch whitening with the Cholesky factor of the batch covariance (+1e-6 on the diagonal)."""
    z = z - z.mean(0)
    L = torch.linalg.cholesky(z.T @ z / (len(z) - 1) + 1e-6 * torch.eye(z.shape[1], device=z.device))
    return torch.linalg.solve_triangular(L, z.T, upper=False).T


def whiten_pair(a, b):
    """W-MSE whitening of a and b with one matrix: mean and Cholesky factor from a and b stacked (D355)."""
    z = torch.cat([a, b])
    m = z.mean(0)
    zc = z - m
    L = torch.linalg.cholesky(zc.T @ zc / (len(z) - 1) + 1e-6 * torch.eye(z.shape[1], device=z.device))
    w = lambda y: torch.linalg.solve_triangular(L, (y - m).T, upper=False).T
    return w(a), w(b)


def nhsic(a, b):
    """Normalised HSIC between the rows of a and b (batch, d): Gaussian kernels with median-heuristic bandwidth (D341,
    as planted_bands.py)."""
    def centred_gram(z):
        z = (z - z.mean(0)) / (z.std(0) + 1e-6)  # standardise over the batch, as the blocks enter the other losses
        d2 = ((z[:, None, :] - z[None, :, :]) ** 2).sum(-1)  # squared pairwise distances
        sigma2 = d2.detach()[d2.detach() > 0].median()  # median heuristic
        K = torch.exp(-d2 / (2 * sigma2))
        return K - K.mean(0, keepdim=True) - K.mean(1, keepdim=True) + K.mean()  # H K H, H the centring matrix
    Kc, Lc = centred_gram(a), centred_gram(b)
    return (Kc * Lc).sum() / torch.sqrt((Kc * Kc).sum() * (Lc * Lc).sum())


def loss_terms(model, x, variant, gen):
    """Loss and its parts for a batch x = {"AE": (B, W, d_ae), "UL": (B, W, d_ul)}."""
    B, W = x["AE"].shape[:2]
    n_tgt = int(round(MASK_RATIO * W))
    perm = torch.argsort(torch.rand(B, W, generator=gen), dim=1).to(x["AE"].device)  # per sweep, both sensors alike
    tgt, ctx = perm[:, :n_tgt], perm[:, n_tgt:]
    pick = lambda z, idx: torch.gather(z, 1, idx[..., None].expand(-1, -1, z.shape[2])).mean(1)  # mean over windows
    C, P, Pc, Pt = {}, {}, {}, {}
    for s in ("AE", "UL"):
        c, p = model.blocks(x[s], s)
        C[s], P[s] = c.mean(1), p.mean(1)  # sweep embeddings
        Pc[s], Pt[s] = pick(p, ctx), pick(p, tgt)  # context and target means of the private block
    if variant == "wmse":  # W-MSE (default, D336)
        wC = {s: whiten(C[s]) for s in C}
        cross = F.mse_loss(model.cross["AE"](wC["AE"]), wC["UL"]) + F.mse_loss(model.cross["UL"](wC["UL"]), wC["AE"])
        priv = sum(F.mse_loss(*whiten_pair(Pc[s], Pt[s])) for s in ("AE", "UL"))  # identity predictor (D340)
        reg = torch.zeros((), device=cross.device)
        pred_weight = 1.0
    else:  # vicreg
        cross = F.mse_loss(model.cross["AE"](C["AE"]), C["UL"]) + F.mse_loss(model.cross["UL"](C["UL"]), C["AE"])
        priv = sum(F.mse_loss(Pc[s], Pt[s]) for s in ("AE", "UL"))  # identity predictor (D340)
        blocks = [C["AE"], C["UL"], P["AE"], P["UL"]]
        reg = sum(VIC_STD * variance_term(z) + VIC_COV * covariance_term(z) for z in blocks)
        pred_weight = VIC_SIM
    sep = sum(nhsic(C[s], P[s]) for s in ("AE", "UL"))  # D341
    loss = pred_weight * (cross + priv) + reg + SEP * sep
    return loss, {"cross": cross.item(), "priv": priv.item(), "reg": reg.item(), "sep": sep.item()}


@torch.no_grad()
def embed(model, x):
    """Sweep embeddings {"c_AE", "p_AE", "c_UL", "p_UL"} (numpy), means over all windows."""
    model.eval()
    out = {}
    for s in ("AE", "UL"):
        c, p = model.blocks(x[s], s)
        out[f"c_{s}"], out[f"p_{s}"] = c.mean(1).cpu().numpy(), p.mean(1).cpu().numpy()
    model.train()
    return out


def rankme(e):
    """Effective rank: exp of the entropy of the normalised singular values (Garrido et al., ICML 2023)."""
    s = np.linalg.svd(e - e.mean(0), compute_uv=False)
    p = s / s.sum() + 1e-7
    return float(np.exp(-(p * np.log(p)).sum()))


def cca_test(a_tr, b_tr, a_te, b_te):
    """Canonical correlations fitted on training rows, measured on test rows (largest first)."""
    def inv_sqrt(Cm):
        val, vec = np.linalg.eigh(Cm)
        keep = val > 1e-10 * val.max()
        return vec[:, keep] @ np.diag(val[keep] ** -0.5) @ vec[:, keep].T
    ma, mb = a_tr.mean(0), b_tr.mean(0)
    A, Bm = a_tr - ma, b_tr - mb
    n = len(A) - 1
    ia, ib = inv_sqrt(A.T @ A / n), inv_sqrt(Bm.T @ Bm / n)
    u, rho, vt = np.linalg.svd(ia @ (A.T @ Bm / n) @ ib, full_matrices=False)
    va, vb = (a_te - ma) @ ia @ u, (b_te - mb) @ ib @ vt.T
    return [float(np.corrcoef(va[:, k], vb[:, k])[0, 1]) for k in range(len(rho))]


def probe_rows(name, Z_tr, Z_te, targets_tr, targets_te):
    """Harness ridge probes for every target and label fraction."""
    from harness.evaluate import label_subset, regression_scores, ridge

    rows = []
    for target in targets_tr:
        for frac in LABEL_FRACTIONS:
            idx = label_subset(targets_tr[target], frac, SEED, stratify=False)
            reg = ridge(Z_tr[idx], targets_tr[target][idx], SEED)
            rows.append({"representation": name, "target": target, "label_fraction": frac,
                         **regression_scores(reg, Z_te, targets_te[target])})
    return rows


def main():
    variant = sys.argv[1] if len(sys.argv) > 1 else "wmse"
    assert variant in ("vicreg", "wmse"), f"unknown variant {variant}"
    os.chdir(Path(__file__).resolve().parents[2])  # harness imports from the repository root
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    d = np.load(DATA, allow_pickle=True)  # written by herning_features.py; files from before 4 Dec hold 'split' as an object array
    inp = np.load(INPUT)  # written by stage2_features.py
    assert (inp["run_id"] == d["run_id"]).all() and (inp["capture_id"] == d["capture_id"]).all()  # same sweeps, same order
    train, test = d["split"] == "train", d["split"] == "test"
    names = inp["names"]
    cols = {s: np.array([n.startswith(s + " ") for n in names]) for s in ("AE", "UL")}
    X = inp["X"].astype(np.float32)
    mean, sd = X[train].reshape(-1, X.shape[2]).mean(0), X[train].reshape(-1, X.shape[2]).std(0)
    X = (X - mean) / np.where(sd > 0, sd, 1.0)  # global per feature, training statistics
    x = {s: torch.tensor(X[:, :, cols[s]], device=device) for s in ("AE", "UL")}
    x_tr = {s: v[torch.tensor(train, device=device)] for s, v in x.items()}
    x_te = {s: v[torch.tensor(test, device=device)] for s, v in x.items()}
    targets = {t: d[t] for t in ("label", "speed", "temperature", "load")}
    targets["log_label"] = np.log(d["label"])  # ln h_rel (D320, D350)
    t_tr, t_te = {t: v[train] for t, v in targets.items()}, {t: v[test] for t, v in targets.items()}
    print(f"{train.sum()} training and {test.sum()} test sweeps, {X.shape[1]} windows, "
          f"AE {cols['AE'].sum()} / UL {cols['UL'].sum()} features; device {device}; variant {variant}", flush=True)

    model = SharedPrivate(int(cols["AE"].sum()), int(cols["UL"].sum())).to(device)
    untrained = embed(model, x_tr), embed(model, x_te)  # the randomly initialised encoder, for the baseline probe
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    gen = torch.Generator().manual_seed(SEED)
    n = int(train.sum())
    log = []
    for epoch in range(1, EPOCHS + 1):
        parts = []
        for idx in torch.randperm(n, generator=gen).split(BATCH):
            if len(idx) < 8:  # a tiny last batch gives no usable batch statistics
                continue
            idx = idx.to(device)
            loss, terms = loss_terms(model, {s: v[idx] for s, v in x_tr.items()}, variant, gen)
            opt.zero_grad()
            loss.backward()
            opt.step()
            parts.append({"loss": loss.item(), **terms})
        if epoch % LOG_EVERY == 0:
            e = embed(model, x_te)
            row = {"epoch": epoch, **pd.DataFrame(parts).mean().to_dict(), **{f"rankme_{k}": rankme(v) for k, v in e.items()}}
            log.append(row)
            print(f"  epoch {epoch}: loss {row['loss']:.3f} (cross {row['cross']:.3f}, priv {row['priv']:.3f}, "
                  f"sep {row['sep']:.3f}); RankMe " + " ".join(f"{k} {row['rankme_' + k]:.2f}" for k in e), flush=True)

    e_tr, e_te = embed(model, x_tr), embed(model, x_te)

    # block diagnostics
    block_rows = [{"quantity": f"RankMe {k}", "value": rankme(v)} for k, v in e_te.items()]
    for label, a, b in (("c_AE ~ c_UL (shared)", "c_AE", "c_UL"), ("p_AE ~ p_UL (private)", "p_AE", "p_UL"),
                        ("c_AE ~ p_AE (within AE)", "c_AE", "p_AE"), ("c_UL ~ p_UL (within UL)", "c_UL", "p_UL")):
        rho = cca_test(e_tr[a], e_tr[b], e_te[a], e_te[b])
        block_rows += [{"quantity": f"test canonical correlation {label}, pair {k + 1}", "value": r} for k, r in enumerate(rho)]

    # probes: blocks, then baselines
    combos = {"shared": ["c_AE", "c_UL"], "private AE": ["p_AE"], "private UL": ["p_UL"],
              "shared + private AE": ["c_AE", "c_UL", "p_AE"], "shared + private UL": ["c_AE", "c_UL", "p_UL"],
              "all blocks": ["c_AE", "c_UL", "p_AE", "p_UL"]}
    rows = []
    for name, keys in combos.items():
        rows += probe_rows(name, np.hstack([e_tr[k] for k in keys]), np.hstack([e_te[k] for k in keys]), t_tr, t_te)
    rows += probe_rows("untrained encoder, all blocks", np.hstack(list(untrained[0].values())),
                       np.hstack(list(untrained[1].values())), t_tr, t_te)
    summary = np.concatenate([X.mean(1), X.std(1, ddof=1)], axis=1)  # per sweep and band: mean and SD over windows
    keep2 = lambda keep: np.concatenate([keep, keep])  # the same bands in both halves
    mssp_sensor = np.array([n.split()[0] for n in d["mssp_names"]])
    for s, keep in (("AE", cols["AE"]), ("UL", cols["UL"]), ("both", cols["AE"] | cols["UL"])):
        rows += probe_rows(f"input mean + SD {s}", summary[train][:, keep2(keep)], summary[test][:, keep2(keep)],
                           t_tr, t_te)
        m = d["mssp"][:, mssp_sensor == s] if s != "both" else d["mssp"]
        rows += probe_rows(f"Paper 1 statistics {s}", m[train], m[test], t_tr, t_te)
    probes = pd.DataFrame(rows)

    # information split of the film thickness from the block probes (100 % labels)
    split_rows = []
    for target in ("label", "log_label"):
        r2 = probes[(probes.target == target) & (probes.label_fraction == 1.0)].set_index("representation").r2
        split_rows += [{"quantity": f"{target} R2 shared", "value": r2["shared"]},
                       {"quantity": f"{target} R2 unique AE (all - shared+private UL)", "value": r2["all blocks"] - r2["shared + private UL"]},
                       {"quantity": f"{target} R2 unique UL (all - shared+private AE)", "value": r2["all blocks"] - r2["shared + private AE"]}]
    blocks = pd.DataFrame(block_rows + split_rows)

    os.makedirs(RESULTS, exist_ok=True)
    stem = os.path.join(RESULTS, f"jepa_herning_third_{variant}")  # D355 input; earlier runs: jepa_herning_<variant>
    probes.to_csv(stem + ".csv", index=False)
    blocks.to_csv(stem + "_blocks.csv", index=False)
    pd.DataFrame(log).to_csv(stem + "_log.csv", index=False)
    with pd.option_context("display.width", 160, "display.max_rows", 200, "display.precision", 3):
        print("\nblocks (test sweeps):")
        print(blocks.to_string(index=False))
        print("\nprobe R2 on the test sweeps (rows: representation; columns: target, label fraction):")
        print(probes.pivot_table(index="representation", columns=["target", "label_fraction"], values="r2", sort=False).to_string())


if __name__ == "__main__":
    main()
