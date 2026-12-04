"""Planted-bands test of the shared-private study (Paper 2, D338): does a learnable time-frequency front end put its
filters where the shared and the private information lie?

Usage (from the repository root):
    uv run python studies/shared_private/planted_bands.py          # layout "two": one private band per sensor (D338)
    uv run python studies/shared_private/planted_bands.py many     # layout "many": four private bands per sensor (D342)
    uv run python studies/shared_private/planted_bands.py many 1   # another seed (D343): new data and initialisation

Layouts (LAYOUTS below): "two" is D338's (one shared and one private band per sensor, each in its own octave filter,
so the fixed bank already separates them); "many" (D342) keeps the shared bands and puts four private bands with
independent latents around them, more varying bands than filters, so the fixed octave bank mixes s with private
latents (generator check in the README: s from the octave filters R² about 0.3, from one matched filter about 0.8).
With several private latents, a and b below stand for a1..a4 and b1..b4, each with its own band and exp(GAIN a_k).

Generator (D338: user's design; the numbers are own choices). Per sweep (independent recordings, stationary within a
sweep, as Herning):
    s ~ N(0, 1)        shared latent, seen by both sensors
    a, b ~ N(0, 1)     private latents, seen only by AE (a) or only by UL (b)
Each sensor's signal is stationary Gaussian noise with power spectral density
    S_AE(f) = 1 + A_BAND exp(GAIN s) g(f; F_SHARED[AE]) + A_BAND exp(GAIN a) g(f; F_PRIVATE[AE])
    S_UL(f) = 1 + A_BAND exp(GAIN s) g(f; F_SHARED[UL]) + A_BAND exp(GAIN b) g(f; F_PRIVATE[UL])
where 1 is the white background noise and g(f; f0) a Gaussian bump of height 1 at f0 with FWHM = Q * f0 (constant Q).
Frequencies are normalised to Nyquist (0..1). So s sets the energy of the shared band in both sensors, a and b that
of one sensor's private band; nothing else carries information. Each sweep is cut into W windows of L samples and
only the periodogram of each window, |FFT|^2 / L (L/2 + 1 bins), is kept.

Front end (own choices following the Project brief): per path a bank of K filters with a learnable centre mu_k and
width sigma_k; the power response on the periodogram's bins is w_k(f) = exp(-(f - mu_k)^2 / (2 sigma_k^2)),
normalised to sum 1 (Gaussian in frequency, the shape of LEAF's Gabor filters, Zeghidour et al., ICLR 2021). Output
per window: log(sum_f w_k(f) P(f)), the log mean square of the window after the filter (exact for circular filtering
within the window, by Parseval), standardised per filter by batch normalisation without affine parameters (own
choice: the inputs change while the filters learn, so they cannot be standardised once beforehand).
Initialisation (D338): the top K octaves below Nyquist, centre at the octave's geometric middle, FWHM = the octave's
width (octave bands as in Paper 1, D316).

Arms (same encoder sizes, losses and training):
    fixed  one bank per sensor, not learned                 -> MLP -> c, p
    A      one learnable bank per sensor                    -> MLP -> c, p
    B      two learnable banks per sensor: shared path (bank -> MLP -> c) and private path (bank -> MLP -> p)
Encoder, losses and training as jepa_herning.py with W-MSE (D336), whose functions are reused: per-window MLP
(K -> 64 -> 64 -> out), sweep embedding = mean over windows, L = L_cross + L_priv on whitened blocks + SEP * L_sep.
In B the prediction losses reach one path each (L_cross only the shared path, L_priv only the private path); L_sep
reaches both. Block sizes c = p = 1 per sensor (D338: one planted latent of each kind). Front-end parameters without
weight decay (own choice: decay would pull the centres towards 0). Private predictor: identity instead of
jepa_herning.py's learned linear map (D340), so the private loss is MSE(z_c, z_t) = 2 - 2 corr(pc, pt) on the
standardised context and target means; the cross-sensor predictors stay learned linear maps.
Separation (D341): L_sep = normalised HSIC (Gretton et al., ALT 2005) between a sensor's c and p over the batch,
with Gaussian kernels on the standardised blocks and the median pairwise distance as bandwidth (the median heuristic
of Gretton et al.), normalised as HSIC(K, L) / sqrt(HSIC(K, K) HSIC(L, L)), in [0, 1]. It replaces jepa_herning.py's
squared correlation, which is the same quantity with linear kernels; unlike it, it is 0 only when c and p are
independent, so a p holding s^2 next to a c holding s is penalised. Weight SEP unchanged. So the loss is computed
here (loss_terms below, the W-MSE branch of jepa_herning.py with the identity private predictor and this L_sep).

Evaluation on the test sweeps (D338):
- filters: learned centre and FWHM per filter, and the fraction of its response inside the planted shared band and
  inside the planted private band of its sensor (band = the planted bump's FWHM interval); a filter matched to a band
  has 0.76 of its response inside it (Gaussian mass within +-FWHM/2);
- blocks: R^2 of a least-squares fit (with intercept, fitted on the training sweeps) from each block onto each latent:
  c -> s and p -> own private latent should be high; p -> s and c -> private latent (leakage) low;
- nonlinear leakage (added after the first run): R^2 of a least-squares fit the other way round, from a cubic
  polynomial of a latent (x, x^2, x^3, intercept; own choice) onto each block, i.e. how much of the block is a
  function of that latent; for s, the own private latent, and both (additive, no cross terms). Catches a block that
  holds e.g. s^2, which is uncorrelated with s and so invisible to the linear R^2 and to L_sep;
- linear reference (no learning): CCA between the two sensors' sweep log periodograms (coarsened to N_REF bins),
  fitted on the training sweeps; the first pair's test correlation and, per sensor, the bin whose log energy
  correlates most with the canonical variate (structure correlation): where the shared information is.

Writes results/planted_bands<suffix>.csv (arm, quantity, value) and results/planted_bands<suffix>_filters.csv (one
row per filter); suffix empty for layout "two", "_many" for layout "many".
"""

import os
import sys

import numpy as np
import pandas as pd
import torch
from scipy.special import ndtr  # standard normal CDF

import torch.nn.functional as F
from jepa_herning import MASK_RATIO, embed, whiten  # as in the Herning test (D336): mask ratio, sweep embeddings, W-MSE

# --- generator (D338; numbers own choices) ---
SEED = 0  # one seed while exploring (project convention); set from the command line in main() (D343)
N_TRAIN, N_TEST = 2000, 500  # sweeps (of the order of the Herning subset, D335)
W, L = 100, 256  # windows per sweep, samples per window (129 periodogram bins, spacing 1/128 of Nyquist)
LAYOUTS = {  # planted band centres per sensor (fraction of Nyquist): shared band, list of private bands
    "two": ({"AE": 0.15, "UL": 0.25}, {"AE": [0.40], "UL": [0.08]}),  # D338
    "many": ({"AE": 0.15, "UL": 0.25}, {"AE": [0.12, 0.19, 0.30, 0.45], "UL": [0.08, 0.20, 0.31, 0.55]}),  # D342
}
F_SHARED, F_PRIVATE = LAYOUTS["two"]  # set from the command line in main()
Q = 0.2  # FWHM of a planted band = Q * its centre
A_BAND = 4.0  # band peak / background power at latent 0
GAIN = 1.0  # change of the band's log power per SD of its latent
# --- model and training (as jepa_herning.py, D336) ---
K = 4  # filters per bank (D338)
HIDDEN = 64
EPOCHS, BATCH, LR, WEIGHT_DECAY = 100, 256, 1e-3, 0.01
SEP = 1.0
N_REF = 32  # bins of the linear reference
FWHM_TO_SIGMA = 1 / (2 * np.sqrt(2 * np.log(2)))
SENSORS = ("AE", "UL")
F_BINS = np.arange(L // 2 + 1) / (L // 2)  # periodogram bin frequencies, fraction of Nyquist
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def bump(f, f0):
    """Gaussian bump of height 1 at f0 with FWHM = Q * f0."""
    return np.exp(-0.5 * ((f - f0) / (Q * f0 * FWHM_TO_SIGMA)) ** 2)


def generate(n, rng):
    """Latents {"s": (n,), "a": (n, private bands of AE), "b": (n, of UL)} and window periodograms {"AE", "UL"}
    (n, W, L/2 + 1), float32."""
    lat = {"s": rng.standard_normal(n), "a": rng.standard_normal((n, len(F_PRIVATE["AE"]))),
           "b": rng.standard_normal((n, len(F_PRIVATE["UL"])))}  # with one private band the same draws as D338
    f = np.fft.rfftfreq(W * L) * 2  # frequencies of the whole sweep's FFT, fraction of Nyquist
    P = {}
    for sensor, priv in (("AE", "a"), ("UL", "b")):
        P[sensor] = np.empty((n, W, L // 2 + 1), np.float32)
        for i in range(0, n, 100):  # chunks of 100 sweeps to keep memory small
            j = slice(i, min(i + 100, n))
            psd = 1 + A_BAND * np.exp(GAIN * lat["s"][j, None]) * bump(f, F_SHARED[sensor])
            for k, f0 in enumerate(F_PRIVATE[sensor]):  # each private band with its own latent
                psd = psd + A_BAND * np.exp(GAIN * lat[priv][j, k, None]) * bump(f, f0)
            white = rng.standard_normal((psd.shape[0], W * L))
            x = np.fft.irfft(np.fft.rfft(white) * np.sqrt(psd), n=W * L)  # noise with the PSD above
            P[sensor][j] = np.abs(np.fft.rfft(x.reshape(-1, W, L), axis=2)) ** 2 / L
    return P, lat


class Bank(torch.nn.Module):
    """K Gaussian-in-frequency filters on window periodograms -> standardised log energies (sweeps, W, K)."""

    def __init__(self, learnable):
        super().__init__()
        edges = 2.0 ** -np.arange(K, -1, -1)  # top K octaves below Nyquist: 1/16, 1/8, 1/4, 1/2, 1 for K = 4
        lo, hi = edges[:-1], edges[1:]
        self.mu = torch.nn.Parameter(torch.tensor(np.sqrt(lo * hi), dtype=torch.float32), requires_grad=learnable)
        self.log_sigma = torch.nn.Parameter(torch.tensor(np.log((hi - lo) * FWHM_TO_SIGMA), dtype=torch.float32),
                                            requires_grad=learnable)
        self.register_buffer("f", torch.tensor(F_BINS, dtype=torch.float32))
        self.norm = torch.nn.BatchNorm1d(K, affine=False)

    def centre_width(self):
        # centres kept in [0, 1]; widths at least half a bin
        return self.mu.clamp(0, 1), self.log_sigma.exp().clamp(min=0.5 / (L // 2))

    def forward(self, P):
        mu, sigma = self.centre_width()
        w = torch.exp(-0.5 * ((self.f[None] - mu[:, None]) / sigma[:, None]) ** 2)
        w = w / w.sum(1, keepdim=True)  # (K, bins), each filter sums to 1
        e = torch.log(P @ w.T + 1e-6)  # (sweeps, W, K): log mean square per window and filter
        return self.norm(e.reshape(-1, K)).reshape(e.shape)


def mlp(out):
    return torch.nn.Sequential(torch.nn.Linear(K, HIDDEN), torch.nn.ReLU(), torch.nn.Linear(HIDDEN, HIDDEN),
                               torch.nn.ReLU(), torch.nn.Linear(HIDDEN, out))


class Model(torch.nn.Module):
    """One arm: fixed, A or B (see the docstring); blocks c and p of size 1 per sensor."""

    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        if arm == "B":  # two paths per sensor, each with its own bank and MLP
            keys = [f"{s}_{path}" for s in SENSORS for path in ("shared", "private")]
            self.banks = torch.nn.ModuleDict({k: Bank(True) for k in keys})
            self.mlps = torch.nn.ModuleDict({k: mlp(1) for k in keys})
        else:  # one bank and one MLP per sensor; output split into c and p
            self.banks = torch.nn.ModuleDict({s: Bank(arm == "A") for s in SENSORS})
            self.mlps = torch.nn.ModuleDict({s: mlp(2) for s in SENSORS})
        self.cross = torch.nn.ModuleDict({s: torch.nn.Linear(1, 1) for s in SENSORS})  # c of one sensor -> the other's
        # private predictor = identity (D340): the context mean of p predicts the target mean of p directly. A learned
        # linear predictor can start with a negative weight; since context and target means of the same sweep always
        # correlate positively, the encoder then removes all sweep information from p and gets stuck (README, D339 run)
        self.priv = torch.nn.ModuleDict({s: torch.nn.Identity() for s in SENSORS})

    def blocks(self, P, sensor):
        """Per-window c and p of one sensor: (sweeps, W, 1) each (the interface loss_terms and embed use)."""
        if self.arm == "B":
            c = self.mlps[sensor + "_shared"](self.banks[sensor + "_shared"](P))
            p = self.mlps[sensor + "_private"](self.banks[sensor + "_private"](P))
            return c, p
        h = self.mlps[sensor](self.banks[sensor](P))
        return h[..., :1], h[..., 1:]


def nhsic(a, b):
    """Normalised HSIC between the rows of a and b (batch, d): Gaussian kernels with median-heuristic bandwidth."""
    def centred_gram(z):
        z = (z - z.mean(0)) / (z.std(0) + 1e-6)  # standardise over the batch, as the blocks enter the other losses
        d2 = ((z[:, None, :] - z[None, :, :]) ** 2).sum(-1)  # squared pairwise distances
        sigma2 = d2.detach()[d2.detach() > 0].median()  # median heuristic: bandwidth = median pairwise distance
        K = torch.exp(-d2 / (2 * sigma2))
        return K - K.mean(0, keepdim=True) - K.mean(1, keepdim=True) + K.mean()  # H K H, H the centring matrix
    Kc, Lc = centred_gram(a), centred_gram(b)
    return (Kc * Lc).sum() / torch.sqrt((Kc * Kc).sum() * (Lc * Lc).sum())


def loss_terms(model, x, gen):
    """Loss and its parts for a batch x = {"AE": (B, W, bins), "UL": (B, W, bins)} (W-MSE, D336/D340/D341)."""
    B, W = x["AE"].shape[:2]
    n_tgt = int(round(MASK_RATIO * W))
    perm = torch.argsort(torch.rand(B, W, generator=gen), dim=1).to(x["AE"].device)  # per sweep, both sensors alike
    tgt, ctx = perm[:, :n_tgt], perm[:, n_tgt:]
    pick = lambda z, idx: torch.gather(z, 1, idx[..., None].expand(-1, -1, z.shape[2])).mean(1)  # mean over windows
    C, P, Pc, Pt = {}, {}, {}, {}
    for s in SENSORS:
        c, p = model.blocks(x[s], s)
        C[s], P[s] = c.mean(1), p.mean(1)  # sweep embeddings: mean over all windows
        Pc[s], Pt[s] = pick(p, ctx), pick(p, tgt)  # means over the context and the target windows
    wC = {s: whiten(C[s]) for s in SENSORS}
    cross = F.mse_loss(model.cross["AE"](wC["AE"]), wC["UL"]) + F.mse_loss(model.cross["UL"](wC["UL"]), wC["AE"])
    priv = sum(F.mse_loss(model.priv[s](whiten(Pc[s])), whiten(Pt[s])) for s in SENSORS)  # identity predictor (D340)
    sep = sum(nhsic(C[s], P[s]) for s in SENSORS)  # D341
    loss = cross + priv + SEP * sep
    return loss, {"cross": cross.item(), "priv": priv.item(), "sep": sep.item()}


def train(arm, x_tr):
    torch.manual_seed(SEED)
    model = Model(arm).to(x_tr["AE"].device)
    front = [p for n, p in model.named_parameters() if n.startswith("banks") and p.requires_grad]
    rest = [p for n, p in model.named_parameters() if not n.startswith("banks")]
    opt = torch.optim.AdamW([{"params": front, "weight_decay": 0.0}, {"params": rest, "weight_decay": WEIGHT_DECAY}],
                            lr=LR)
    gen = torch.Generator().manual_seed(SEED)
    for epoch in range(1, EPOCHS + 1):
        parts = []
        for idx in torch.randperm(N_TRAIN, generator=gen).split(BATCH):
            if len(idx) < 8:  # a tiny last batch gives no usable batch statistics
                continue
            idx = idx.to(x_tr["AE"].device)
            loss, terms = loss_terms(model, {s: v[idx] for s, v in x_tr.items()}, gen)
            opt.zero_grad()
            loss.backward()
            opt.step()
            parts.append({"loss": loss.item(), **terms})
        if epoch % 20 == 0:
            m = pd.DataFrame(parts).mean()
            centres = "; ".join(f"{k} " + " ".join(f"{c:.3f}" for c in b.centre_width()[0].tolist())
                                for k, b in model.banks.items())
            print(f"  {arm} epoch {epoch}: loss {m['loss']:.3f} (cross {m['cross']:.3f}, priv {m['priv']:.3f}, "
                  f"sep {m['sep']:.3f}); centres {centres}", flush=True)
    return model


def r2(z_tr, y_tr, z_te, y_te):
    """Test R^2 of a least-squares fit with intercept, fitted on the training rows."""
    add1 = lambda z: np.hstack([z, np.ones((len(z), 1))])
    coef = np.linalg.lstsq(add1(z_tr), y_tr, rcond=None)[0]
    return 1 - np.sum((y_te - add1(z_te) @ coef) ** 2) / np.sum((y_te - y_te.mean()) ** 2)


def cubic(*latents):
    """Columns x, x^2, x^3 of each latent (the cubic polynomial features of the nonlinear leakage probe)."""
    return np.column_stack([x ** d for x in latents for d in (1, 2, 3)])


def filter_rows(arm, model):
    """Per filter: initial and learned centre, FWHM, fraction of the response inside the planted bands."""
    init = Bank(False)
    rows = []
    for key, bank in model.banks.items():
        sensor = key.split("_")[0]
        mu, sigma = (t.detach().cpu().numpy() for t in bank.centre_width())
        row0 = {"arm": arm, "bank": key, "sensor": sensor}
        for k in range(K):
            r = {**row0, "filter": k, "centre_init": float(init.mu[k]), "centre": mu[k],
                 "fwhm": sigma[k] / FWHM_TO_SIGMA}
            for name, centres in (("shared", [F_SHARED[sensor]]), ("private", F_PRIVATE[sensor])):
                # fraction of the response inside the planted band(s)' FWHM intervals (summed over private bands)
                r[f"in_{name}_band"] = sum(ndtr((f0 * (1 + Q / 2) - mu[k]) / sigma[k])
                                           - ndtr((f0 * (1 - Q / 2) - mu[k]) / sigma[k]) for f0 in centres)
            rows.append(r)
    return rows


def reference(P_tr, P_te):
    """Linear reference: first CCA pair between the sensors' sweep log periodograms in N_REF bins."""
    def feats(P):  # log of the sweep's mean periodogram, bins 1..L/2 averaged in groups
        m = P[:, :, 1:].mean(1)
        return np.log(m.reshape(len(m), N_REF, -1).mean(2))

    def inv_sqrt(C):
        val, vec = np.linalg.eigh(C)
        return vec @ np.diag(val ** -0.5) @ vec.T

    a_tr, b_tr, a_te, b_te = feats(P_tr["AE"]), feats(P_tr["UL"]), feats(P_te["AE"]), feats(P_te["UL"])
    ma, mb = a_tr.mean(0), b_tr.mean(0)
    A, B = a_tr - ma, b_tr - mb
    n = len(A) - 1
    ia, ib = inv_sqrt(A.T @ A / n), inv_sqrt(B.T @ B / n)
    u, _, vt = np.linalg.svd(ia @ (A.T @ B / n) @ ib)
    va, vb = (a_te - ma) @ ia @ u[:, 0], (b_te - mb) @ ib @ vt[0]  # first canonical variates on the test sweeps
    centres = (np.arange(N_REF) + 0.5) / N_REF  # bin centres, fraction of Nyquist
    struct_a = [abs(np.corrcoef(a_te[:, k], va)[0, 1]) for k in range(N_REF)]
    struct_b = [abs(np.corrcoef(b_te[:, k], vb)[0, 1]) for k in range(N_REF)]
    return [{"arm": "reference", "quantity": "test canonical correlation, pair 1", "value": abs(np.corrcoef(va, vb)[0, 1])},
            {"arm": "reference", "quantity": "AE bin of peak structure correlation", "value": centres[np.argmax(struct_a)]},
            {"arm": "reference", "quantity": "UL bin of peak structure correlation", "value": centres[np.argmax(struct_b)]}]


def latent_columns(lat):
    """Named latent vectors: "s", and the private ones as "a", "b" (one band) or "a1".."a4", "b1".."b4"."""
    out = {"s": lat["s"]}
    for key in ("a", "b"):
        m = lat[key].shape[1]
        out.update({key if m == 1 else f"{key}{k + 1}": lat[key][:, k] for k in range(m)})
    return out


def main():
    global F_SHARED, F_PRIVATE, SEED
    layout = sys.argv[1] if len(sys.argv) > 1 else "two"
    SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 0  # one seed sets both the data and the training (D343)
    F_SHARED, F_PRIVATE = LAYOUTS[layout]
    suffix = "" if layout == "two" else f"_{layout}"  # results of layout "two" keep their D338 file names
    suffix += "" if SEED == 0 else f"_seed{SEED}"  # seed 0 keeps the file names of the first runs
    rng = np.random.default_rng(SEED)
    P_tr, lat_tr = generate(N_TRAIN, rng)
    P_te, lat_te = generate(N_TEST, rng)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x_tr = {s: torch.tensor(P_tr[s], device=device) for s in SENSORS}
    x_te = {s: torch.tensor(P_te[s], device=device) for s in SENSORS}
    print(f"{N_TRAIN} training and {N_TEST} test sweeps of {W} x {L} samples; device {device}", flush=True)

    rows, filters = reference(P_tr, P_te), []
    lat_tr, lat_te = latent_columns(lat_tr), latent_columns(lat_te)
    own = {s: [k for k in lat_tr if k[0] == ("a" if s == "AE" else "b")] for s in SENSORS}  # private latents per sensor
    for arm in ("fixed", "A", "B"):
        model = train(arm, x_tr)
        e_tr, e_te = embed(model, x_tr), embed(model, x_te)
        for s in SENSORS:  # block -> latent R^2: c -> s and p -> own latent should be high, the others low
            for block in ("c", "p"):
                for latent in ["s"] + own[s]:
                    rows.append({"arm": arm, "quantity": f"R2 {block}_{s} -> {latent}",
                                 "value": r2(e_tr[f"{block}_{s}"], lat_tr[latent], e_te[f"{block}_{s}"], lat_te[latent])})
                # nonlinear leakage: how much of the block is a cubic function of s, of the own private latents
                # (all together, additive), of both
                priv = ",".join(own[s])
                for name, keys in (("s", ["s"]), (priv, own[s]), (f"s + {priv}", ["s"] + own[s])):
                    rows.append({"arm": arm, "quantity": f"R2 cubic({name}) -> {block}_{s}",
                                 "value": r2(cubic(*[lat_tr[k] for k in keys]), e_tr[f"{block}_{s}"][:, 0],
                                             cubic(*[lat_te[k] for k in keys]), e_te[f"{block}_{s}"][:, 0])})
        filters += filter_rows(arm, model)

    rows, filters = pd.DataFrame(rows), pd.DataFrame(filters)
    os.makedirs(RESULTS, exist_ok=True)
    rows.to_csv(os.path.join(RESULTS, f"planted_bands{suffix}.csv"), index=False)
    filters.to_csv(os.path.join(RESULTS, f"planted_bands{suffix}_filters.csv"), index=False)
    with pd.option_context("display.width", 160, "display.max_rows", 200, "display.precision", 3):
        print(f"\nplanted bands: shared AE {F_SHARED['AE']}, UL {F_SHARED['UL']}; "
              f"private AE {F_PRIVATE['AE']}, UL {F_PRIVATE['UL']} (fraction of Nyquist)")
        print("\nlinear reference:")
        print(rows[rows.arm == "reference"][["quantity", "value"]].to_string(index=False))
        print("\nblock -> latent R2 and nonlinear leakage cubic(latent) -> block R2 on the test sweeps:")
        print(rows[rows.arm != "reference"].pivot(index="quantity", columns="arm", values="value")[
            ["fixed", "A", "B"]].to_string())
        print("\nfilters (in_*_band: fraction of the response inside the planted band; 0.76 = matched):")
        print(filters.to_string(index=False))


if __name__ == "__main__":
    main()
