"""Step 1 of the shared-private study (Paper 2, D331): synthetic two-sensor data with planted shared and private
factors, and the linear reference that a shared-private JEPA should match in the linear case.

Question: on data whose shared and private parts are known, does the linear pipeline
    cross-sensor CCA (shared block)  ->  past-future CCA of each sensor's residual (private block)
recover them, and do probes on the recovered blocks reproduce the true information split of the label
(the variance partitioning of the sensor-complementarity study, D319)?

Usage (from the repository root):
    uv run python studies/shared_private/synthetic.py

Generator (own choices, D331: the linear data model of the ideas doc, without transfer functions or delay).
Per sequence and time step t:
    s_t            K_SHARED factors, seen by both sensors
    a_t, b_t       K_PRIVATE factors each, seen only by AE (a) or only by UL (b)
each an independent AR(1) process with coefficient PHI and unit variance (predictable from the previous step);
    x_t = Mx [s_t; a_t] + NOISE * white noise     (AE, D_X channels)
    z_t = Mz [s_t; b_t] + NOISE * white noise     (UL, D_Z channels)
with Gaussian mixing matrices, and a label
    y_t = ws . s_t + wa . a_t + wb . b_t + LABEL_NOISE * white noise,
so the label has a shared part and a part unique to each sensor (true shares printed below).

Linear reference, fitted on the training sequences:
1. shared block: CCA between x_t and z_t (whitening, then SVD of the cross-covariance: the closed-form solution),
   first K_SHARED pairs; each sensor gets its own canonical variates;
2. private block: per sensor, the residual of the channels after regressing out that sensor's shared variates, then
   CCA between the residual at t and at t+1 (past-future CCA, Akaike 1975: the linear form of predicting the next
   step within one sensor), first K_PRIVATE pairs, variates taken at t.
The numbers of shared and private factors are given here (they are known in the synthetic data); on real data they
would be read off the canonical correlations, which are printed for that reason.

Evaluation on the test sequences:
- recovery: R^2 of a least-squares fit from each recovered block onto each set of true factors (mean over factors);
  a block should explain its own factors and not the others;
- label: R^2 of a least-squares fit of y from the raw channels (AE, UL, both: the variance partitioning) and from the
  recovered blocks (shared, shared + private AE, shared + private UL, all).
Least squares instead of the harness's ridge probe: at most 24 inputs against 20,000 training steps, so ridge
regularisation would not change the fit (own choice).

Writes studies/shared_private/results/synthetic.csv (one row per quantity).
"""

import os

import numpy as np
import pandas as pd

# --- generator settings (own choices, D331) ---
SEED = 0  # one seed while exploring (project convention)
K_SHARED, K_PRIVATE = 2, 2  # planted factors
D_X, D_Z = 12, 12  # channels per sensor (of the order of the band count per sensor in the Herning features)
PHI = 0.9  # AR(1) coefficient of every factor
NOISE = 0.5  # SD of the white channel noise (factors have unit variance)
N_TRAIN, N_TEST, T = 200, 50, 100  # sequences and steps per sequence; split by sequence
WS = np.array([0.8, 0.6])  # label weights: |ws|^2 = 1.0 (shared)
WA = np.array([0.5, 0.5])  # |wa|^2 = 0.5 (unique to AE)
WB = np.array([0.5, 0.0])  # |wb|^2 = 0.25 (unique to UL)
LABEL_NOISE = 0.3  # SD of the label noise (variance 0.09)

RESULTS = os.path.join(os.path.dirname(__file__), "results")


def ar1(rng, n, t, k):
    """n sequences of t steps of k independent AR(1) processes with coefficient PHI, stationary unit variance."""
    f = np.empty((n, t, k))
    f[:, 0] = rng.standard_normal((n, k))  # start in the stationary distribution
    for i in range(1, t):
        f[:, i] = PHI * f[:, i - 1] + np.sqrt(1 - PHI**2) * rng.standard_normal((n, k))
    return f


def generate(rng, n, Mx, Mz):
    """Factors, sensor channels and label for n sequences; arrays shaped (n, T, ...)."""
    s, a, b = ar1(rng, n, T, K_SHARED), ar1(rng, n, T, K_PRIVATE), ar1(rng, n, T, K_PRIVATE)
    x = np.concatenate([s, a], -1) @ Mx.T + NOISE * rng.standard_normal((n, T, D_X))
    z = np.concatenate([s, b], -1) @ Mz.T + NOISE * rng.standard_normal((n, T, D_Z))
    y = s @ WS + a @ WA + b @ WB + LABEL_NOISE * rng.standard_normal((n, T))
    return {"s": s, "a": a, "b": b, "x": x, "z": z, "y": y}


def cca(A, B):
    """CCA of two row-aligned matrices (same as studies/sensor_complementarity/cca.py, but whitening with the full
    covariance because the columns here are correlated). Returns weights wa, wb (columns -> canonical variates,
    applied to centred data) and the canonical correlations, largest first."""
    A, B = A - A.mean(0), B - B.mean(0)
    n = len(A) - 1

    def inv_sqrt(C):  # C^(-1/2) of a symmetric positive semi-definite matrix; directions without variance get 0
        val, vec = np.linalg.eigh(C)  # (pseudo-inverse: a sensor's residual has K_SHARED such directions)
        keep = val > 1e-10 * val.max()
        return vec[:, keep] @ np.diag(val[keep] ** -0.5) @ vec[:, keep].T

    ia, ib = inv_sqrt(A.T @ A / n), inv_sqrt(B.T @ B / n)
    u, rho, vt = np.linalg.svd(ia @ (A.T @ B / n) @ ib, full_matrices=False)
    return ia @ u, ib @ vt.T, rho


def r2(X_train, y_train, X_test, y_test):
    """Test R^2 of a least-squares fit with intercept; y may have several columns (then the mean R^2 over them)."""
    add = lambda X: np.column_stack([np.ones(len(X)), X])
    coef, *_ = np.linalg.lstsq(add(X_train), y_train, rcond=None)
    resid = y_test - add(X_test) @ coef
    y_test = y_test.reshape(len(y_test), -1)
    resid = resid.reshape(len(resid), -1)
    return float(np.mean(1 - resid.var(0) / y_test.var(0)))


def flat(a):
    """(sequences, steps, k) -> (sequences * steps, k); a label (sequences, steps) -> (sequences * steps,)."""
    return a.reshape(a.shape[0] * a.shape[1], *a.shape[2:])


def make_data(seed=SEED):
    """Mixing matrices, then the training and test sequences (also used by jepa_shared.py, step 2)."""
    rng = np.random.default_rng(seed)
    Mx = rng.standard_normal((D_X, K_SHARED + K_PRIVATE)) / np.sqrt(K_SHARED + K_PRIVATE)
    Mz = rng.standard_normal((D_Z, K_SHARED + K_PRIVATE)) / np.sqrt(K_SHARED + K_PRIVATE)
    return generate(rng, N_TRAIN, Mx, Mz), generate(rng, N_TEST, Mx, Mz)


def main():
    tr, te = make_data()
    rows = []

    # true shares of the label variance (factors have unit variance and are independent)
    var = {"shared": WS @ WS, "unique AE": WA @ WA, "unique UL": WB @ WB, "noise": LABEL_NOISE**2}
    total = sum(var.values())
    rows += [{"quantity": "true share", "item": k, "value": v / total} for k, v in var.items()]

    # 1. shared block: cross-sensor CCA on the training steps
    mx, mz = flat(tr["x"]).mean(0), flat(tr["z"]).mean(0)
    wx, wz, rho = cca(flat(tr["x"]), flat(tr["z"]))
    c_x = lambda d: flat(d["x"] - mx) @ wx[:, :K_SHARED]  # AE's shared variates
    c_z = lambda d: flat(d["z"] - mz) @ wz[:, :K_SHARED]  # UL's shared variates
    rows += [{"quantity": "cross-sensor rho (train)", "item": f"pair {k + 1}", "value": r} for k, r in enumerate(rho)]

    # 2. private block per sensor: residual after the shared variates, then past-future CCA
    private = {}
    for name, key, c in (("AE", "x", c_x), ("UL", "z", c_z)):
        X, C = flat(tr[key]), c(tr)
        beta, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(C)), C]), X, rcond=None)
        resid = lambda d, key=key, c=c, beta=beta: (
            flat(d[key]) - np.column_stack([np.ones(len(c(d))), c(d)]) @ beta).reshape(d[key].shape)
        R = resid(tr)
        wp, wf, rho_pf = cca(flat(R[:, :-1]), flat(R[:, 1:]))  # residual at t against t+1
        mr = flat(R[:, :-1]).mean(0)
        private[name] = lambda d, resid=resid, wp=wp, mr=mr: flat(resid(d) - mr) @ wp[:, :K_PRIVATE]
        rows += [{"quantity": f"past-future rho {name} (train)", "item": f"pair {k + 1}", "value": r}
                 for k, r in enumerate(rho_pf)]

    # recovered blocks on the training and test steps
    blocks = {"shared (AE side)": c_x, "shared (UL side)": c_z, "private AE": private["AE"], "private UL": private["UL"]}

    # recovery: how much of each set of true factors each block explains
    for bname, f in blocks.items():
        for fname in ("s", "a", "b"):
            rows.append({"quantity": "recovery R2", "item": f"{bname} -> {fname}",
                         "value": r2(f(tr), flat(tr[fname]), f(te), flat(te[fname]))})

    # label from the raw channels: variance partitioning as in the complementarity study (D319)
    raw = {"AE": lambda d: flat(d["x"]), "UL": lambda d: flat(d["z"]),
           "both": lambda d: np.column_stack([flat(d["x"]), flat(d["z"])])}
    R2 = {k: r2(f(tr), flat(tr["y"]), f(te), flat(te["y"])) for k, f in raw.items()}
    rows += [{"quantity": "label R2 raw", "item": k, "value": v} for k, v in R2.items()]
    split = {"shared": R2["AE"] + R2["UL"] - R2["both"], "unique AE": R2["both"] - R2["UL"],
             "unique UL": R2["both"] - R2["AE"]}
    rows += [{"quantity": "variance partitioning (raw)", "item": k, "value": v} for k, v in split.items()]
    true_factors = lambda d: np.column_stack([flat(d["s"]), flat(d["a"]), flat(d["b"])])
    rows.append({"quantity": "label R2 raw", "item": "true factors (ceiling)",
                 "value": r2(true_factors(tr), flat(tr["y"]), true_factors(te), flat(te["y"]))})

    # label from the recovered blocks
    # "shared (both sides)": both sensors' shared variates, i.e. two noisy readings of the same factors
    combos = {"shared (AE side)": ["shared (AE side)"], "shared (UL side)": ["shared (UL side)"],
              "shared (both sides)": ["shared (AE side)", "shared (UL side)"],
              "private AE": ["private AE"], "private UL": ["private UL"],
              "shared + private AE": ["shared (AE side)", "private AE"],
              "shared + private UL": ["shared (UL side)", "private UL"],
              "all blocks": ["shared (AE side)", "shared (UL side)", "private AE", "private UL"]}
    for cname, names in combos.items():
        get = lambda d, names=names: np.column_stack([blocks[n](d) for n in names])
        rows.append({"quantity": "label R2 blocks", "item": cname,
                     "value": r2(get(tr), flat(tr["y"]), get(te), flat(te["y"]))})

    table = pd.DataFrame(rows)
    os.makedirs(RESULTS, exist_ok=True)
    table.to_csv(os.path.join(RESULTS, "synthetic.csv"), index=False)
    with pd.option_context("display.max_rows", 200, "display.width", 120, "display.precision", 3):
        for q, part in table.groupby("quantity", sort=False):
            print(f"\n{q}")
            print(part[["item", "value"]].to_string(index=False, header=False))


if __name__ == "__main__":
    main()
