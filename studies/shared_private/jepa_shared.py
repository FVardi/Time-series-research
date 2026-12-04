"""Step 2 of the shared-private study (D332-D334): a two-sensor JEPA with the shared block only, on the synthetic data
of step 1, in four variants that differ only in how collapse is prevented.

Question: does a cross-sensor JEPA find the same shared subspace as the linear reference (cross-sensor CCA), and
does that depend on the anti-collapse mechanism?

Usage (from the repository root):
    uv run python studies/shared_private/jepa_shared.py              # all four variants
    uv run python studies/shared_private/jepa_shared.py ema wmse     # some of them: ema, vicreg, wmse, sigreg

Model, the same in both variants (own choices, D332; linear so it can be compared with the linear theory):
    c_x = Ex x_t,  c_z = Ez z_t                 linear encoders, one per sensor, K_SHARED dimensions (the shared block)
    the predictor Pxz predicts UL's embedding from AE's, and Pzx the reverse (both linear, K_SHARED -> K_SHARED)
    prediction loss = MSE(Pxz c_x, target_z) + MSE(Pzx c_z, target_x)
Each time step is one sample (the shared factors are instantaneous: no temporal context is needed for this block).

The four variants:
- ema: the targets come from EMA copies of the encoders, without gradient (stop-gradient), as I-JEPA and the
  harness's TS-JEPA. Collapse is avoided by the predictor + EMA asymmetry only (analysed for linear networks by
  Tian, Chen & Ganguli, ICML 2021). Loss: the prediction loss.
- vicreg: the targets are the other encoder's own outputs, with gradient, and VICReg's variance and covariance terms
  on both embeddings prevent collapse (Bardes, Ponce & LeCun, ICLR 2022: coefficients 25 / 25 / 1, variance target
  1, eps 1e-4). Loss: 25 * prediction loss + 25 * variance terms + 1 * covariance terms. With linear encoders this
  is the whitened case of the theory, whose solution is the CCA subspace.
- wmse (D333): hard whitening as in W-MSE (Ermolov, Siarohin, Sangineto & Sebe, ICML 2021): each embedding is
  whitened over the batch with the Cholesky factor of its batch covariance (C = L L^T, whitened = (c - mean) L^-T),
  so its covariance is exactly the identity and two dimensions cannot carry the same direction; the prediction loss
  is taken between the whitened embeddings, with gradient through the whitening. (Own choices) the whole batch is
  whitened at once (W-MSE splits it into sub-batches), no L2 normalisation after whitening (W-MSE has it; in 2
  dimensions it keeps only the angle), 1e-6 added to the covariance's diagonal for numerical safety. In the linear
  case the minimiser is exactly the CCA subspace.
- sigreg (D334): SIGReg as in LeJEPA (Balestriero & LeCun 2025, arXiv 2511.08544, Algorithm 1), the anti-collapse
  term D-JEPA uses: each embedding is projected on random unit directions (resampled every step), and the empirical
  characteristic function of each projection is compared with that of N(0, 1) (Epps-Pulley statistic: squared
  difference weighted by exp(-t^2/2), trapezoid rule on 17 points in [-5, 5], times the batch size), averaged over
  directions. Pushes each embedding towards an isotropic standard Gaussian (so towards identity covariance, softly).
  Targets are the other encoder's outputs with gradient, no teacher, as in LeJEPA. Loss: (1 - lambda) * prediction
  loss + lambda * mean of SIGReg over the two embeddings, lambda = 0.05 and 1024 directions (LeJEPA's recommended
  starting values; D-JEPA also uses 0.05).

Settings with their sources:
- EMA momentum 0.998, raised linearly per epoch towards 1 with ipe_scale 1.25: TS-JEPA (configs/methods/tsjepa.yaml).
- AdamW, weight decay 0.01: TS-JEPA (PyTorch default). Learning rate 1e-3: own choice (TS-JEPA's 6e-5 is for a
  transformer; a linear model at that rate barely moves in 100 epochs).
- MSE prediction loss in both variants: own choice. TS-JEPA uses L1 on layer-normalised targets; layer norm over a
  2-dimensional embedding keeps only the sign of the difference of its two entries, and MSE is VICReg's invariance
  loss and the loss of the linear theory, so both variants share it and only the anti-collapse mechanism differs.
- 100 epochs, batch 256, inputs standardised per channel with the training mean and SD (harness standard, D253):
  own choices for epochs and batch.

Evaluation on the test sequences (as step 1, plus the comparison with the reference), every 10 epochs and at the end:
- alignment: R^2 of a least-squares fit from the learned embedding of a sensor onto that sensor's CCA shared
  variates (1 = the same subspace);
- recovery: R^2 from each sensor's embedding onto the true factors s, a, b (s should be high, a and b near 0);
- label: R^2 of y from the embedding (one sensor, both sensors);
- energy per shared direction: the squared norm of the covariance between the embedding and CCA variate 1, and
  variate 2 (how much of the embedding lies along each; one near 0 = that direction is lost);
- collapse: RankMe (Garrido et al., ICML 2023), the effective rank of the embedding: exp of the entropy of its
  normalised singular values; K_SHARED = all dimensions used, 1 = all dimensions point the same way (dimensional
  collapse; an SD check misses it).

Writes results/jepa_shared.csv (final values) and results/jepa_shared_log.csv (every 10 epochs).
"""

import copy
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from synthetic import K_SHARED, SEED, cca, flat, make_data, r2

EPOCHS, BATCH, LR, WEIGHT_DECAY = 100, 256, 1e-3, 0.01
EMA_M0, IPE_SCALE = 0.998, 1.25  # TS-JEPA
VIC_SIM, VIC_STD, VIC_COV, VIC_EPS = 25.0, 25.0, 1.0, 1e-4  # VICReg paper
SIG_LAMBDA, SIG_SLICES = 0.05, 1024  # LeJEPA's recommended starting values
SIG_T = torch.linspace(-5, 5, 17)  # LeJEPA Algorithm 1: Epps-Pulley integration points
LOG_EVERY = 10
RESULTS = os.path.join(os.path.dirname(__file__), "results")


class SharedJEPA(torch.nn.Module):
    """Linear encoder per sensor (to the shared block) and a linear predictor per direction."""

    def __init__(self, d_x, d_z, k):
        super().__init__()
        self.enc_x, self.enc_z = torch.nn.Linear(d_x, k), torch.nn.Linear(d_z, k)
        self.pred_xz, self.pred_zx = torch.nn.Linear(k, k), torch.nn.Linear(k, k)


def variance_term(c):
    """VICReg: hinge on the SD of each embedding dimension over the batch (pushes every SD up to 1)."""
    return F.relu(1 - torch.sqrt(c.var(0) + VIC_EPS)).mean()


def covariance_term(c):
    """VICReg: squared off-diagonal covariances of the embedding, divided by its dimension."""
    c = c - c.mean(0)
    cov = c.T @ c / (len(c) - 1)
    return (cov.pow(2).sum() - cov.diagonal().pow(2).sum()) / c.shape[1]


def whiten(c):
    """W-MSE: batch whitening with the Cholesky factor of the batch covariance (covariance of the output = identity)."""
    c = c - c.mean(0)
    cov = c.T @ c / (len(c) - 1) + 1e-6 * torch.eye(c.shape[1])  # small ridge for numerical safety (own choice)
    L = torch.linalg.cholesky(cov)
    return torch.linalg.solve_triangular(L, c.T, upper=False).T  # = c L^-T


def sigreg(c, step):
    """LeJEPA Algorithm 1 (single device): Epps-Pulley distance between each random 1-d projection of the batch c and
    N(0, 1), via characteristic functions; mean over the projections."""
    g = torch.Generator().manual_seed(step)  # directions resampled every step, as LeJEPA
    A = torch.randn(c.shape[1], SIG_SLICES, generator=g)
    A = A / A.norm(p=2, dim=0)
    target = torch.exp(-0.5 * SIG_T**2)  # characteristic function of N(0, 1), also the weight window
    xt = (c @ A).unsqueeze(2) * SIG_T  # (N, slices, points)
    # |ECF - target|^2 with ECF = mean(cos) + i mean(sin): same value as LeJEPA's complex form, about 4x faster on a CPU
    err = ((torch.cos(xt).mean(0) - target).square() + torch.sin(xt).mean(0).square()) * target
    return (torch.trapezoid(err, SIG_T, dim=1) * len(c)).mean()


def rankme(e):
    """Effective rank of an embedding matrix (rows = samples): exp(entropy of the normalised singular values)."""
    s = np.linalg.svd(e - e.mean(0), compute_uv=False)
    p = s / s.sum() + 1e-7  # RankMe's epsilon
    return float(np.exp(-(p * np.log(p)).sum()))


def embed(model, x, z):
    """Embeddings of both sensors as numpy arrays (no gradient)."""
    with torch.no_grad():
        return model.enc_x(x).numpy(), model.enc_z(z).numpy()


def evaluate(model, data, ref, epoch, variant):
    """Alignment with the CCA reference, recovery of the true factors, label R^2 and collapse, on the test steps."""
    (xtr, ztr, ftr), (xte, zte, fte) = data
    ex_tr, ez_tr = embed(model, xtr, ztr)
    ex_te, ez_te = embed(model, xte, zte)
    row = {"variant": variant, "epoch": epoch}
    for side, etr, ete in (("AE", ex_tr, ex_te), ("UL", ez_tr, ez_te)):
        row[f"align_{side}"] = r2(etr, ref[side][0], ete, ref[side][1])
        for f in ("s", "a", "b"):
            row[f"recover_{f}_{side}"] = r2(etr, ftr[f], ete, fte[f])
        for k in range(K_SHARED):  # how much of the embedding lies along CCA variate k
            v = ref[side][1][:, k] - ref[side][1][:, k].mean()
            row[f"mode{k + 1}_{side}"] = float(np.sum(((ete - ete.mean(0)).T @ v / len(v)) ** 2))
        row[f"rankme_{side}"] = rankme(ete)
    row["label_AE"] = r2(ex_tr, ftr["y"], ex_te, fte["y"])
    row["label_both"] = r2(np.column_stack([ex_tr, ez_tr]), ftr["y"], np.column_stack([ex_te, ez_te]), fte["y"])
    return row


def train(variant, data, ref):
    (xtr, ztr, _), _ = data
    torch.manual_seed(SEED)
    model = SharedJEPA(xtr.shape[1], ztr.shape[1], K_SHARED)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    if variant == "ema":  # target encoders: EMA copies, never trained by gradient
        tgt_x, tgt_z = copy.deepcopy(model.enc_x), copy.deepcopy(model.enc_z)
        for q in list(tgt_x.parameters()) + list(tgt_z.parameters()):
            q.requires_grad_(False)

    log = [evaluate(model, data, ref, 0, variant)]
    gen = torch.Generator().manual_seed(SEED)
    step = 0  # optimiser steps so far (seeds SIGReg's random directions)
    for epoch in range(1, EPOCHS + 1):
        m = EMA_M0 + (epoch - 1) * (1 - EMA_M0) / (EPOCHS * IPE_SCALE)  # TS-JEPA's per-epoch schedule
        losses = []
        for idx in torch.randperm(len(xtr), generator=gen).split(BATCH):
            step += 1
            x, z = xtr[idx], ztr[idx]
            cx, cz = model.enc_x(x), model.enc_z(z)
            if variant == "ema":
                with torch.no_grad():
                    tx, tz = tgt_x(x), tgt_z(z)
                loss = F.mse_loss(model.pred_xz(cx), tz) + F.mse_loss(model.pred_zx(cz), tx)
            elif variant == "vicreg":  # the other sensor's embedding is the target, with gradient
                pred = F.mse_loss(model.pred_xz(cx), cz) + F.mse_loss(model.pred_zx(cz), cx)
                loss = (VIC_SIM * pred + VIC_STD * (variance_term(cx) + variance_term(cz))
                        + VIC_COV * (covariance_term(cx) + covariance_term(cz)))
            elif variant == "wmse":  # prediction between the whitened embeddings, gradient through the whitening
                wx, wz = whiten(cx), whiten(cz)
                loss = F.mse_loss(model.pred_xz(wx), wz) + F.mse_loss(model.pred_zx(wz), wx)
            else:  # sigreg (LeJEPA): the other sensor's embedding is the target, with gradient; no teacher
                pred = F.mse_loss(model.pred_xz(cx), cz) + F.mse_loss(model.pred_zx(cz), cx)
                reg = (sigreg(cx, step) + sigreg(cz, step)) / 2
                loss = (1 - SIG_LAMBDA) * pred + SIG_LAMBDA * reg
            opt.zero_grad()
            loss.backward()
            opt.step()
            if variant == "ema":  # EMA update of the target encoders
                with torch.no_grad():
                    for online, target in ((model.enc_x, tgt_x), (model.enc_z, tgt_z)):
                        for q, k in zip(online.parameters(), target.parameters()):
                            k.mul_(m).add_((1 - m) * q)
            losses.append(loss.item())
        if epoch % LOG_EVERY == 0:
            row = evaluate(model, data, ref, epoch, variant)
            row["loss"] = float(np.mean(losses))
            log.append(row)
            print(f"  {variant} epoch {epoch}: loss {row['loss']:.4f}, alignment AE {row['align_AE']:.3f} "
                  f"UL {row['align_UL']:.3f}, RankMe AE {row['rankme_AE']:.2f}, "
                  f"energy along CCA 1 / 2 (AE) {row['mode1_AE']:.3f} / {row['mode2_AE']:.3f}", flush=True)
    return log


def main():
    variants = sys.argv[1:] or ["ema", "vicreg", "wmse", "sigreg"]
    tr, te = make_data()

    # inputs standardised per channel with the training statistics (harness standard)
    def standardise(key):
        a_tr, a_te = flat(tr[key]), flat(te[key])
        mean, sd = a_tr.mean(0), a_tr.std(0)
        return (a_tr - mean) / sd, (a_te - mean) / sd

    (xtr, xte), (ztr, zte) = standardise("x"), standardise("z")
    factors = lambda d: {"s": flat(d["s"]), "a": flat(d["a"]), "b": flat(d["b"]), "y": flat(d["y"])}

    # linear reference: the CCA shared variates of each sensor (step 1), on training and test steps
    wx, wz, _ = cca(xtr, ztr)
    mx, mz = xtr.mean(0), ztr.mean(0)
    ref = {"AE": ((xtr - mx) @ wx[:, :K_SHARED], (xte - mx) @ wx[:, :K_SHARED]),
           "UL": ((ztr - mz) @ wz[:, :K_SHARED], (zte - mz) @ wz[:, :K_SHARED])}

    t = lambda a: torch.tensor(a, dtype=torch.float32)
    data = ((t(xtr), t(ztr), factors(tr)), (t(xte), t(zte), factors(te)))
    logs = []
    for v in variants:
        assert v in ("ema", "vicreg", "wmse", "sigreg"), f"unknown variant {v}"
        print(f"{v}:")
        logs += train(v, data, ref)

    log = pd.DataFrame(logs)
    os.makedirs(RESULTS, exist_ok=True)
    log.to_csv(os.path.join(RESULTS, "jepa_shared_log.csv"), index=False)
    final = log.groupby("variant").tail(1).set_index("variant").drop(columns=["epoch"])
    final.to_csv(os.path.join(RESULTS, "jepa_shared.csv"))
    # the CCA reference's own label R^2, for comparison with the label columns
    ref_label = r2(ref["AE"][0], factors(tr)["y"], ref["AE"][1], factors(te)["y"])
    with pd.option_context("display.width", 160, "display.precision", 3):
        print(f"\nfinal (test steps); CCA reference label R2 (AE side) {ref_label:.3f}")
        print(final.T.to_string())


if __name__ == "__main__":
    main()
