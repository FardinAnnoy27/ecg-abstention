"""Pre-registered reverse-direction (INCART -> MIT-BIH) training and evaluation.

Bound to:
- commit 0ade332632f82787c7b77e9cd1ac7848505b4d3c (or a later commit with a clean tree)
- docs/amendment6_split.json (split_seed = 42, val_frac = 0.25)
- Amendment 6 as committed in docs/amendments.md (commit b219849)

Primary endpoint (target minus source, 80% target coverage, float64):
    Delta_rev = R_MIT_DS2(tau_INCART_VAL) - R_INCART_VAL(tau_INCART_VAL)
  tau_INCART_VAL is the 80% quantile of max-softmax on INCART_VAL, frozen before any
  MIT-BIH evaluation.

Writes only to models_reverse/, preds_reverse/, and results_reverse/. Refuses to overwrite.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import ecgabs.config as cfg
from ecgabs.config import (SEEDS, EPOCHS, BATCH, LR, N_CLASSES, PRIMARY_COVERAGE,
                           N_BOOT, BOOT_SEED)
from ecgabs.model import ECGAbstainNet
from ecgabs.train import class_weights, fit_rr_stats, set_seed, predict_logits
from ecgabs.metrics import cluster_indices, draw, aurc, threshold_for_coverage, risk_at

MIN_CLASS_BEATS = getattr(cfg, "MIN_CLASS_BEATS", 30)
MIN_CLASS_PATIENTS = getattr(cfg, "MIN_CLASS_PATIENTS", 5)

COMMIT_PIN = "0ade332632f82787c7b77e9cd1ac7848505b4d3c"
AMEND_TEXT_FILE = Path("docs/amendments.md")
HASH_FILE = Path("docs/amendment6.sha256")
SPLIT_FILE = Path("docs/amendment6_split.json")
PROC = Path("data/processed")
MODELS = Path("models_reverse")
PREDS = Path("preds_reverse")
RES = Path("results_reverse")
VALID_BAND = (0.70, 0.90)
TCRIT = 2.776445


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def preconditions():
    if git("status", "--porcelain"):
        raise SystemExit("Working tree is dirty. Commit or revert before the pre-registered run.")
    head = git("rev-parse", "HEAD")
    pin = git("rev-parse", COMMIT_PIN)
    if subprocess.call(["git", "merge-base", "--is-ancestor", pin, head]) != 0:
        raise SystemExit(f"HEAD does not descend from pinned commit {COMMIT_PIN}.")

    # Verify Amendment 6 text block against its locked SHA-256 hash
    text = AMEND_TEXT_FILE.read_text(encoding="utf-8")
    start = text.index("\n## Amendment 6: ")
    end = text.index("\n## Results entry: Amendment 5 evaluation")
    block = text[start:end]
    digest = hashlib.sha256(block.encode("utf-8")).hexdigest()
    recorded = HASH_FILE.read_text(encoding="utf-8").split()[0]
    if digest != recorded:
        raise SystemExit(f"Amendment 6 hash mismatch: text {digest} vs recorded {recorded}.")

    for d in (MODELS, PREDS, RES):
        if d.exists() and any(d.iterdir()):
            raise SystemExit(f"{d} already contains outputs. Refusing to overwrite a reverse run.")
    split = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    return head, split


def build_arrays(split):
    di = np.load(PROC / "incart.npz")
    tr_ids = set(split["train_patients"])
    va_ids = set(split["val_patients"])
    if tr_ids & va_ids:
        raise SystemExit("Split patient lists overlap.")
    is_tr = np.isin(di["pat"], list(tr_ids))
    is_va = np.isin(di["pat"], list(va_ids))
    if int(is_tr.sum()) != split["n_train_beats"] or int(is_va.sum()) != split["n_val_beats"]:
        raise SystemExit("Beat counts do not match the committed split file.")
    d2 = np.load(PROC / "mitdb_ds2.npz")
    d1 = np.load(PROC / "mitdb_ds1.npz")
    return di, is_tr, is_va, d2, d1


def support_decision(y, groups):
    out = []
    for c in range(N_CLASSES):
        m = y == c
        n_beats = int(m.sum())
        n_pat = int(len(np.unique(groups[m]))) if m.any() else 0
        out.append({"class": c, "beats": n_beats, "patients": n_pat,
                    "estimable": bool(n_beats >= MIN_CLASS_BEATS and n_pat >= MIN_CLASS_PATIENTS)})
    return out


def gated_per_class_metrics(p, y, tau, sup_list):
    conf = p.max(axis=1)
    pred = p.argmax(axis=1)
    acc = conf >= tau
    out = {}
    for c in range(N_CLASSES):
        sup = sup_list[c]
        if not sup["estimable"]:
            out[f"class_{c}"] = {"status": "not estimable", "beats": sup["beats"], "patients": sup["patients"]}
            continue
        m = y == c
        mc = m & acc
        out[f"class_{c}"] = {
            "status": "estimable",
            "beats": sup["beats"],
            "patients": sup["patients"],
            "abstain_rate": float(1.0 - acc[m].mean()),
            "selective_risk": float(1.0 - (pred[mc] == c).mean()) if mc.any() else np.nan,
        }
    return out


def train_seed(seed, di, is_tr):
    set_seed(seed)
    X = torch.from_numpy(di["beats"][is_tr])
    rr_raw = di["rr"][is_tr]
    y_np = di["y"][is_tr]
    mu, sd = fit_rr_stats(rr_raw)
    R = torch.from_numpy(((rr_raw - mu) / sd).astype(np.float32))
    y = torch.from_numpy(y_np)

    model = ECGAbstainNet()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(y_np))
    gen = torch.Generator().manual_seed(seed)
    n = len(y)
    for _ in range(EPOCHS):
        model.train()
        perm = torch.randperm(n, generator=gen)
        for k in range(0, n, BATCH):
            idx = perm[k:k + BATCH]
            opt.zero_grad()
            loss = loss_fn(model(X[idx], R[idx]), y[idx])
            loss.backward()
            opt.step()
    MODELS.mkdir(exist_ok=True)
    torch.save({"state": model.state_dict(), "rr_mu": mu, "rr_sd": sd, "seed": seed,
                "epochs": EPOCHS, "direction": "INCART->MIT"},
               MODELS / f"seed{seed}.pt")
    return model, mu, sd


def write_preds(seed, model, mu, sd, di, is_va, d2, d1):
    PREDS.mkdir(parents=True, exist_ok=True)
    val_logits = predict_logits(model, di["beats"][is_va], di["rr"][is_va], mu, sd)
    ds2_logits = predict_logits(model, d2["beats"], d2["rr"], mu, sd)
    ds1_logits = predict_logits(model, d1["beats"], d1["rr"], mu, sd)
    np.savez(PREDS / f"incart_val_seed{seed}.npz", logits=val_logits,
             y=di["y"][is_va], pat=di["pat"][is_va], rec=di["rec"][is_va])
    np.savez(PREDS / f"mit_ds2_seed{seed}.npz", logits=ds2_logits,
             y=d2["y"], pat=d2["pat"], rec=d2["rec"])
    np.savez(PREDS / f"mit_ds1_seed{seed}.npz", logits=ds1_logits,
             y=d1["y"], pat=d1["pat"], rec=d1["rec"])


def sm64(logits):
    z = logits.astype(np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def seed_endpoint(seed, support):
    v = np.load(PREDS / f"incart_val_seed{seed}.npz")
    t = np.load(PREDS / f"mit_ds2_seed{seed}.npz")
    d1 = np.load(PREDS / f"mit_ds1_seed{seed}.npz")

    p_v = sm64(v["logits"])
    p_t = sm64(t["logits"])
    p_1 = sm64(d1["logits"])

    tau = threshold_for_coverage(p_v.max(axis=1), PRIMARY_COVERAGE)

    r_t, c_t = risk_at(p_t, t["y"], tau)
    r_v, c_v = risk_at(p_v, v["y"], tau)
    r_1, c_1 = risk_at(p_1, d1["y"], tau)
    delta = r_t - r_v

    rng = np.random.default_rng(BOOT_SEED + seed)
    _, cl_t = cluster_indices(t["pat"])
    _, cl_v = cluster_indices(v["pat"])
    boots = np.empty(N_BOOT)
    for b in range(N_BOOT):
        it = draw(cl_t, rng)
        iv = draw(cl_v, rng)
        rtb, _ = risk_at(p_t[it], t["y"][it], tau)
        rvb, _ = risk_at(p_v[iv], v["y"][iv], tau)
        boots[b] = rtb - rvb

    return {"seed": seed, "tau_incart_val": float(tau),
            "risk_mit_ds2": r_t, "risk_incart_val": r_v, "delta_rev": float(delta),
            "coverage_mit_ds2": c_t, "coverage_incart_val": c_v,
            "coverage_in_valid_band": bool(VALID_BAND[0] <= c_t <= VALID_BAND[1]),
            "aurc_mit_ds2": aurc(p_t, t["y"]),
            "aurc_incart_val": aurc(p_v, v["y"]),
            "secondary_mit_ds1": {"risk": r_1, "coverage": c_1, "aurc": aurc(p_1, d1["y"])},
            "per_class_mit_ds2": gated_per_class_metrics(p_t, t["y"], tau, support["mit_ds2"]),
            "per_class_incart_val": gated_per_class_metrics(p_v, v["y"], tau, support["incart_val"]),
            "boot_ci_lo": float(np.percentile(boots, 2.5)),
            "boot_ci_hi": float(np.percentile(boots, 97.5)),
            "boot_p_le0": float((boots <= 0).mean())}


def main():
    head, split = preconditions()
    di, is_tr, is_va, d2, d1 = build_arrays(split)
    support = {
        "incart_train": support_decision(di["y"][is_tr], di["pat"][is_tr]),
        "incart_val": support_decision(di["y"][is_va], di["pat"][is_va]),
        "mit_ds2": support_decision(d2["y"], d2["pat"]),
    }

    rows = []
    for seed in SEEDS:
        print(f"Training reverse seed {seed} on INCART_TRAIN (n={int(is_tr.sum())})...")
        model, mu, sd = train_seed(seed, di, is_tr)
        write_preds(seed, model, mu, sd, di, is_va, d2, d1)
        rows.append(seed_endpoint(seed, support))

    RES.mkdir(parents=True, exist_ok=True)
    deltas = np.array([r["delta_rev"] for r in rows])
    m = float(deltas.mean())
    half = TCRIT * float(deltas.std(ddof=1)) / np.sqrt(len(deltas))
    cov_mean = float(np.mean([r["coverage_mit_ds2"] for r in rows]))
    in_band = VALID_BAND[0] <= cov_mean <= VALID_BAND[1]
    if not in_band:
        verdict = ("descriptive only: across-seed mean realized MIT-BIH DS2 coverage "
                   f"{cov_mean:.3f} is outside the pre-specified band {VALID_BAND}; "
                   "no directional claim")
    elif m - half > 0:
        verdict = "INCART->MIT target risk higher: across-seed interval entirely above zero"
    elif m + half < 0:
        verdict = "INCART->MIT target risk lower: across-seed interval entirely below zero"
    else:
        verdict = "no detectable effect: across-seed interval includes zero"

    out = {"direction": "INCART->MIT",
           "endpoint": "Delta_rev = R_MIT_DS2(tau_INCART_VAL) - R_INCART_VAL(tau_INCART_VAL)",
           "evaluated_at_commit": head, "pin": COMMIT_PIN,
           "primary_mean": m, "primary_ci": [m - half, m + half],
           "mean_coverage_mit_ds2": cov_mean, "coverage_band": list(VALID_BAND),
           "verdict": verdict, "support": support, "per_seed": rows}
    (RES / "reverse_primary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("primary_mean", "primary_ci",
                                          "mean_coverage_mit_ds2", "verdict")}, indent=2))


if __name__ == "__main__":
    sys.exit(main())