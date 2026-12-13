"""DS1 within-source Mahalanobis shift margin M (Amendment 5, Section 4).

For each seed s:
  1. Load models/seed{s}.pt and rebuild ECGAbstainNet.
  2. Extract the 80-d F2 embedding (CNN 64-d + RR branch 16-d) for TRAIN and VAL DS1 beats.
  3. Fit class means mu_k and a shared covariance on TRAIN only.
  4. Compute the mean Mahalanobis-score shift between TRAIN and VAL embeddings,
     where the shift is d_s = mean(s_M | VAL) - mean(s_M | TRAIN) in absolute value.
M = 95th percentile of {d_s} across the five seeds (np.percentile, linear).

Reads only data/processed/mitdb_ds1.npz and models/*.pt. Writes nothing else except
docs/amendment5_margin.json. No target (DS2, INCART) data are read.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from ecgabs.config import SEEDS, TRAIN_RECORDS, VAL_RECORDS, N_CLASSES, LR
from ecgabs.model import ECGAbstainNet, N_RR

PROC = Path("data/processed")
MODELS = Path("models")
OUT = Path("docs/amendment5_margin.json")
LAMBDA = 0.1  # locked primary shrinkage (Amendment 5, Section 2)


@torch.no_grad()
def embed_cnn_rr(model, beats, rr, mu, sd):
    """F2 embedding: CNN trunk (64-d) concatenated with RR branch (16-d).

    Uses flatten(1) rather than squeeze(-1) so a batch of size 1 keeps its shape.
    """
    model.eval()
    X = torch.from_numpy(beats)
    R = torch.from_numpy(((rr - mu) / sd).astype(np.float32))
    feats = []
    for k in range(0, len(X), 4096):
        h = model.conv(X[k:k + 4096].unsqueeze(1)).flatten(1)
        g = model.rr(R[k:k + 4096])
        feats.append(torch.cat([h, g], dim=1).numpy())
    F = np.concatenate(feats).astype(np.float64)
    assert F.shape[1] == 80, f"F2 must be 80-d, got {F.shape[1]}"
    return F


def fit_class_stats(F, y):
    """Class means and shrunk shared covariance, fitted on TRAIN only."""
    mus = np.stack([F[y == k].mean(axis=0) for k in range(N_CLASSES)])
    resid = np.concatenate([F[y == k] - mus[k] for k in range(N_CLASSES)])
    S_hat = resid.T @ resid / (len(resid) - N_CLASSES)
    d = S_hat.shape[0]
    S = (1 - LAMBDA) * S_hat + LAMBDA * (np.trace(S_hat) / d) * np.eye(d)
    return mus, np.linalg.inv(S)


def mahalanobis_score(F, mus, P):
    """s_M(x) = - min_k (f - mu_k)^T P (f - mu_k). Higher means more typical."""
    d2 = np.stack([np.einsum("ij,jk,ik->i", F - mu, P, F - mu) for mu in mus], axis=1)
    return -d2.min(axis=1)


def seed_shift(seed):
    ckpt = torch.load(MODELS / f"seed{seed}.pt", map_location="cpu", weights_only=False)
    model = ECGAbstainNet()
    model.load_state_dict(ckpt["state"])
    mu_rr, sd_rr = ckpt["rr_mu"], ckpt["rr_sd"]

    d1 = np.load(PROC / "mitdb_ds1.npz")
    is_tr = np.isin(d1["rec"], TRAIN_RECORDS)
    is_va = np.isin(d1["rec"], VAL_RECORDS)
    assert not (is_tr & is_va).any(), "TRAIN and VAL overlap"

    F_tr = embed_cnn_rr(model, d1["beats"][is_tr], d1["rr"][is_tr], mu_rr, sd_rr)
    F_va = embed_cnn_rr(model, d1["beats"][is_va], d1["rr"][is_va], mu_rr, sd_rr)
    y_tr, y_va = d1["y"][is_tr], d1["y"][is_va]

    mus, P = fit_class_stats(F_tr, y_tr)
    s_tr = mahalanobis_score(F_tr, mus, P)
    s_va = mahalanobis_score(F_va, mus, P)
    shift = abs(float(s_va.mean() - s_tr.mean()))
    return {"seed": seed, "shift": shift, "n_train": int(len(y_tr)),
            "n_val": int(len(y_va)), "checkpoint_sha256_epochs": int(ckpt["epochs"])}


def main():
    rows = [seed_shift(s) for s in SEEDS]
    shifts = np.array([r["shift"] for r in rows])
    M = float(np.percentile(shifts, 95))  # linear interpolation, locked
    out = {"lambda": LAMBDA, "percentile": 95, "M": M,
           "per_seed": rows, "shift_mean": float(shifts.mean()),
           "shift_sd": float(shifts.std(ddof=1))}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    print(f"\nWrote {OUT}. Commit this file with the Amendment 5 text before any target evaluation.")


if __name__ == "__main__":
    sys.exit(main())