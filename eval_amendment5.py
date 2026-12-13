"""Pre-registered Amendment 5 evaluation: M0 (max softmax) vs M1 (Mahalanobis, F2, lambda=0.1)
at 80% coverage on INCART. Bound to commit 1001cf9 and margin M from docs/amendment5_margin.json.

Primary endpoint: Delta = R_M1(tau_M1) - R_M0(tau_M0) on INCART, thresholds from VAL.
Interval: record-level cluster bootstrap on INCART (patient clusters, 1000 per seed),
then across-seed Student t (df = 4, t = 2.776445).

Refuses to run if: the amendment hash does not verify, the margin file is absent or
does not match the amendment, the working tree is dirty, or the pre-registration commit
is not an ancestor of HEAD.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import stats

from ecgabs.config import SEEDS, TRAIN_RECORDS, VAL_RECORDS, N_CLASSES, PRIMARY_COVERAGE, BOOT_SEED, N_BOOT
from ecgabs.model import ECGAbstainNet
from ecgabs.metrics import softmax, threshold_for_coverage, risk_at, cluster_indices, draw

PREREG_COMMIT = "1001cf9"
AMEND_TEXT_FILE = Path("docs/amendments.md")
HASH_FILE = Path("docs/amendment5.sha256")
MARGIN_FILE = Path("docs/amendment5_margin.json")
PROC = Path("data/processed")
MODELS = Path("models")
PREDS = Path("preds")
RES = Path("results/amendment5")
LAMBDA = 0.1
EXPECTED_M = 11.224496931008398
TCRIT = 2.776445


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def preconditions():
    if git("status", "--porcelain"):
        raise SystemExit("Working tree is dirty. Commit or revert before the pre-registered evaluation.")
    head = git("rev-parse", "HEAD")
    prereg = git("rev-parse", PREREG_COMMIT)
    if subprocess.call(["git", "merge-base", "--is-ancestor", prereg, head]) != 0:
        raise SystemExit("Pre-registration commit is not an ancestor of HEAD.")
    # Amendment text: the hash was computed over the text block only, so recover that block.
    text = AMEND_TEXT_FILE.read_text(encoding="utf-8")
    start = text.index("\n## Amendment 5: ")
    block = text[start:]
    digest = hashlib.sha256(block.encode("utf-8")).hexdigest()
    recorded = HASH_FILE.read_text(encoding="utf-8").split()[0]
    if digest != recorded:
        raise SystemExit(f"Amendment 5 hash mismatch: text {digest} vs recorded {recorded}.")
    margin = json.loads(MARGIN_FILE.read_text(encoding="utf-8"))
    if abs(margin["M"] - EXPECTED_M) > 1e-9:
        raise SystemExit(f"Margin M={margin['M']} does not equal the pre-registered {EXPECTED_M}.")
    return head, margin["M"]


def mahalanobis_fit(F, y):
    mus = np.stack([F[y == k].mean(axis=0) for k in range(N_CLASSES)])
    resid = np.concatenate([F[y == k] - mus[k] for k in range(N_CLASSES)])
    S_hat = resid.T @ resid / (len(resid) - N_CLASSES)
    d = S_hat.shape[0]
    S = (1 - LAMBDA) * S_hat + LAMBDA * (np.trace(S_hat) / d) * np.eye(d)
    return mus, np.linalg.inv(S)


def mahalanobis_score(F, mus, P):
    d2 = np.stack([np.einsum("ij,jk,ik->i", F - mu, P, F - mu) for mu in mus], axis=1)
    return -d2.min(axis=1)


@torch.no_grad()
def f2_embedding(model, beats, rr, mu, sd):
    model.eval()
    X = torch.from_numpy(beats)
    R = torch.from_numpy(((rr - mu) / sd).astype(np.float32))
    out = []
    for k in range(0, len(X), 4096):
        h = model.conv(X[k:k + 4096].unsqueeze(1)).flatten(1)
        out.append(torch.cat([h, model.rr(R[k:k + 4096])], dim=1).numpy())
    F = np.concatenate(out).astype(np.float64)
    assert F.shape[1] == 80
    return F


def risk_and_cov(score, err_mask, tau):
    acc = score >= tau
    return float(err_mask[acc].mean()), float(acc.mean())


def seed_result(seed):
    ckpt = torch.load(MODELS / f"seed{seed}.pt", map_location="cpu", weights_only=False)
    model = ECGAbstainNet()
    model.load_state_dict(ckpt["state"])
    mu_rr, sd_rr = ckpt["rr_mu"], ckpt["rr_sd"]

    d1 = np.load(PROC / "mitdb_ds1.npz")
    is_tr = np.isin(d1["rec"], TRAIN_RECORDS)
    is_va = np.isin(d1["rec"], VAL_RECORDS)
    di = np.load(PROC / "incart.npz")

    F_tr = f2_embedding(model, d1["beats"][is_tr], d1["rr"][is_tr], mu_rr, sd_rr)
    F_va = f2_embedding(model, d1["beats"][is_va], d1["rr"][is_va], mu_rr, sd_rr)
    F_in = f2_embedding(model, di["beats"], di["rr"], mu_rr, sd_rr)
    y_tr, y_va, y_in = d1["y"][is_tr], d1["y"][is_va], di["y"]
    pat_in, rec_in = di["pat"], di["rec"]

    mus, P = mahalanobis_fit(F_tr, y_tr)
    s_va_M = mahalanobis_score(F_va, mus, P)
    s_in_M = mahalanobis_score(F_in, mus, P)

    v = np.load(PREDS / f"val_seed{seed}.npz")
    i = np.load(PREDS / f"incart_seed{seed}.npz")
    p_va = softmax(v["logits"].astype(np.float64))
    p_in = softmax(i["logits"].astype(np.float64))
    s_va_0 = p_va.max(axis=1)
    s_in_0 = p_in.max(axis=1)
    err_in = (p_in.argmax(axis=1) != i["y"]).astype(np.float64)
    err_in_M = (p_in.argmax(axis=1) != i["y"]).astype(np.float64)  # same classifier decision

    tau_M0 = threshold_for_coverage(s_va_0, PRIMARY_COVERAGE)
    tau_M1 = threshold_for_coverage(s_va_M, PRIMARY_COVERAGE)
    r0, c0 = risk_and_cov(s_in_0, err_in, tau_M0)
    r1, c1 = risk_and_cov(s_in_M, err_in_M, tau_M1)
    delta = r1 - r0

    # Record-level / patient-level cluster bootstrap on INCART, same seed scheme as evaluate.py
    rng = np.random.default_rng(BOOT_SEED + seed)
    _, clusters = cluster_indices(pat_in)
    boots = np.empty(N_BOOT)
    for b in range(N_BOOT):
        idx = draw(clusters, rng)
        r0b, _ = risk_and_cov(s_in_0[idx], err_in[idx], tau_M0)
        r1b, _ = risk_and_cov(s_in_M[idx], err_in_M[idx], tau_M1)
        boots[b] = r1b - r0b

    shift_in = abs(float(s_in_M.mean() - s_va_M.mean()))
    return {"seed": seed, "risk_M0": r0, "risk_M1": r1, "delta": delta,
            "cov_M0": c0, "cov_M1": c1,
            "boot_ci_lo": float(np.percentile(boots, 2.5)),
            "boot_ci_hi": float(np.percentile(boots, 97.5)),
            "boot_p_le0": float((boots <= 0).mean()),
            "mahal_shift_incart_vs_val": shift_in}


def main():
    head, M = preconditions()
    RES.mkdir(parents=True, exist_ok=True)
    rows = [seed_result(s) for s in SEEDS]
    deltas = np.array([r["delta"] for r in rows])
    mean = float(deltas.mean())
    sd = float(deltas.std(ddof=1))
    half = TCRIT * sd / np.sqrt(len(deltas))
    lo, hi = mean - half, mean + half
    if hi < 0:
        verdict = "M1 helps: across-seed interval entirely below zero"
    elif lo > 0:
        verdict = "M1 hurts: across-seed interval entirely above zero"
    else:
        verdict = "no detectable effect: across-seed interval includes zero"
    shift_flag = [r["mahal_shift_incart_vs_val"] > M for r in rows]
    out = {"evaluated_at_commit": head, "prereg_commit": PREREG_COMMIT, "M": M,
           "lambda": LAMBDA, "primary_delta_mean": mean, "primary_delta_sd": sd,
           "primary_delta_ci": [lo, hi], "verdict": verdict,
           "shift_exceeds_M_per_seed": shift_flag,
           "per_seed": rows}
    (RES / "primary_result.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("primary_delta_mean", "primary_delta_ci", "verdict",
                                          "shift_exceeds_M_per_seed")}, indent=2))


if __name__ == "__main__":
    sys.exit(main())