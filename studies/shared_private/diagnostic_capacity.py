"""Diagnostic after step 2 (D374): is the JEPA's shortfall on Herning (D355) a matter of capacity (16 numbers per
sweep) or of the objective? Linear references at the same sizes, no SSL.

Usage (from the repository root; needs shared_private_subset.npz and stage2_input.npz; seconds):
    uv run python studies/shared_private/diagnostic_capacity.py

Input: the step 2 input (1/3-octave log power per 0.5 ms window, D355), standardised per band with the training
sweeps' statistics (as jepa_herning.py); per sweep its mean and SD over windows (54 numbers: AE 24, UL 30).
Representations (own choices, D374), all fitted on the training sweeps only:
  - the summary itself (both, AE, UL): the bar for this input;
  - capacity: PCA of the standardised summary to 4, 8, 16, 32 dimensions; and 8 per sensor (16 in all, the JEPA's
    shape of 8 numbers per sensor);
  - linear shared/private reference at the JEPA's block sizes: shared = the top 4 canonical directions of CCA between
    the AE and UL summaries (per sensor 4, 8 in all); private = per sensor the top 4 principal components of the
    residual after the least-squares fit on its own shared directions.
Probe: the harness ridge (evaluate.ridge: standardised, alpha by 5-fold CV over 1e-4..1e4, seed 0), 100 % labels,
test R² for ln h_rel, h_rel, speed, temperature, load. Writes results/d374_diagnostic.csv; prints the table and the
test canonical correlations of the 4 shared pairs.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

DATA = "data/derived/herning_lubricant/shared_private_subset.npz"
INPUT = "data/derived/herning_lubricant/stage2_input.npz"
OUT = "studies/shared_private/results/d374_diagnostic.csv"
K = 4  # block size per sensor, as the JEPA (D355)


def main():
    from harness.evaluate import ridge

    os.chdir(Path(__file__).resolve().parents[2])  # paths are relative to the repository root
    d, inp = np.load(DATA, allow_pickle=True), np.load(INPUT)
    assert (inp["run_id"] == d["run_id"]).all() and (inp["capture_id"] == d["capture_id"]).all()
    tr, te = d["split"] == "train", d["split"] == "test"
    isAE = np.array([n.startswith("AE ") for n in inp["names"]])
    X = inp["X"].astype(float)
    m, s = X[tr].reshape(-1, X.shape[2]).mean(0), X[tr].reshape(-1, X.shape[2]).std(0)
    X = (X - m) / s  # as jepa_herning.py
    S = np.concatenate([X.mean(1), X.std(1, ddof=1)], 1)  # per sweep and band: mean and SD over windows
    colAE = np.concatenate([isAE, isAE])
    colUL = ~colAE
    targets = {"ln h_rel": np.log(d["label"]), "h_rel": d["label"], "speed": d["speed"],
               "temperature": d["temperature"], "load": d["load"]}

    zs = lambda A: (A - A[tr].mean(0)) / A[tr].std(0)  # standardise with training statistics

    def pca(A, k):
        """Scores on the top k principal components of standardised A (fitted on the training rows)."""
        Az = zs(A)
        vt = np.linalg.svd(Az[tr], full_matrices=False)[2]
        return Az @ vt[:k].T

    def inv_sqrt(C):
        val, vec = np.linalg.eigh(C)
        return vec @ np.diag(val ** -0.5) @ vec.T

    # shared: CCA between the sensors' standardised summaries (small ridge 1e-6 on the diagonals)
    A, B = zs(S[:, colAE]), zs(S[:, colUL])
    n = tr.sum() - 1
    ia = inv_sqrt(A[tr].T @ A[tr] / n + 1e-6 * np.eye(A.shape[1]))
    ib = inv_sqrt(B[tr].T @ B[tr] / n + 1e-6 * np.eye(B.shape[1]))
    u, rho, vt = np.linalg.svd(ia @ (A[tr].T @ B[tr] / n) @ ib)
    cA, cB = A @ ia @ u[:, :K], B @ ib @ vt[:K].T
    cc_test = [np.corrcoef(cA[te, k], cB[te, k])[0, 1] for k in range(K)]

    def private(M, c):
        """Top K principal components of M's residual after its least-squares fit on c (training rows)."""
        R = M - c @ np.linalg.lstsq(c[tr], M[tr], rcond=None)[0]
        R = R - R[tr].mean(0)
        return R @ np.linalg.svd(R[tr], full_matrices=False)[2][:K].T

    pA, pB = private(A, cA), private(B, cB)

    reps = {"input mean+SD both (54)": S, "input mean+SD AE (24)": S[:, colAE], "input mean+SD UL (30)": S[:, colUL]}
    for k in (4, 8, 16, 32):
        reps[f"PCA-{k} of input summary (both)"] = pca(S, k)
    reps["PCA-8 AE + PCA-8 UL (16)"] = np.hstack([pca(S[:, colAE], 8), pca(S[:, colUL], 8)])
    reps.update({"CCA shared (c_AE + c_UL, 8)": np.hstack([cA, cB]), "CCA private AE (4)": pA,
                 "CCA private UL (4)": pB, "CCA shared + private AE (12)": np.hstack([cA, cB, pA]),
                 "CCA shared + private UL (12)": np.hstack([cA, cB, pB]),
                 "CCA all blocks (16)": np.hstack([cA, cB, pA, pB])})
    rows = [{"representation": name, "dims": Z.shape[1], "target": t,
             "r2": r2_score(y[te], ridge(Z[tr], y[tr], 0).predict(Z[te]))}
            for name, Z in reps.items() for t, y in targets.items()]
    res = pd.DataFrame(rows)
    res.to_csv(OUT, index=False)
    print("CCA test canonical correlations (shared pairs):", np.round(cc_test, 3), "training:", np.round(rho[:6], 3))
    with pd.option_context("display.width", 160, "display.precision", 3):
        print(res.pivot_table(index="representation", columns="target", values="r2", sort=False)[list(targets)])
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
