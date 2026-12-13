"""ResNet audit: the primary cross-source decomposition on ECGResNet predictions.

Same definitions as evaluate.py (frozen VAL threshold at 80%, DS2 and INCART comparison,
patient/record cluster bootstrap, seed scheme BOOT_SEED + seed), computed in float64.
Reads preds_resnet/ only. Writes results_resnet/. Does not touch the CNN results.
"""
import json
from pathlib import Path

import numpy as np

from ecgabs.config import SEEDS, PRIMARY_COVERAGE, N_BOOT, BOOT_SEED
from ecgabs.metrics import softmax, threshold_for_coverage, risk_at, cluster_indices, draw, aurc

PREDS = Path("preds_resnet")
RES = Path("results_resnet")
TCRIT = 2.776445


def load(split, seed):
    d = np.load(PREDS / f"{split}_seed{seed}.npz")
    return {k: d[k] for k in d.files}


def decomposition(p2, y2, pi, yi, tau_frozen, tau_o2, tau_oi):
    r2f, _ = risk_at(p2, y2, tau_frozen)
    r2o, _ = risk_at(p2, y2, tau_o2)
    rif, cif = risk_at(pi, yi, tau_frozen)
    rio, _ = risk_at(pi, yi, tau_oi)
    return {"total_gap": rif - r2f, "thr_inc": rif - rio, "rank": rio - r2o,
            "thr_ds2": r2o - r2f, "cov_dev_incart": cif - PRIMARY_COVERAGE,
            "aurc_diff": aurc(pi, yi) - aurc(p2, y2)}


def seed_result(seed):
    v = load("val", seed)
    t2 = load("ds2", seed)
    ti = load("incart", seed)
    p_v = softmax(v["logits"].astype(np.float64))
    p2 = softmax(t2["logits"].astype(np.float64))
    pi = softmax(ti["logits"].astype(np.float64))
    tau = threshold_for_coverage(p_v.max(axis=1), PRIMARY_COVERAGE)
    tau_o2 = threshold_for_coverage(p2.max(axis=1), PRIMARY_COVERAGE)
    tau_oi = threshold_for_coverage(pi.max(axis=1), PRIMARY_COVERAGE)
    point = decomposition(p2, t2["y"], pi, ti["y"], tau, tau_o2, tau_oi)

    rng = np.random.default_rng(BOOT_SEED + seed)
    _, ds2_cl = cluster_indices(t2["rec"])
    _, inc_cl = cluster_indices(ti["pat"])
    boots = {k: np.empty(N_BOOT) for k in point}
    for b in range(N_BOOT):
        i2 = draw(ds2_cl, rng)
        ii = draw(inc_cl, rng)
        d = decomposition(p2[i2], t2["y"][i2], pi[ii], ti["y"][ii], tau, tau_o2, tau_oi)
        for k in point:
            boots[k][b] = d[k]
    ci = {k: (float(np.percentile(boots[k], 2.5)), float(np.percentile(boots[k], 97.5)))
          for k in point}
    return {"seed": seed, "point": point, "ci": ci}


def across_seed(vals):
    v = np.asarray(vals, dtype=np.float64)
    m = v.mean()
    half = TCRIT * v.std(ddof=1) / np.sqrt(len(v))
    return {"mean": float(m), "ci": [float(m - half), float(m + half)]}


def main():
    RES.mkdir(parents=True, exist_ok=True)
    rows = [seed_result(s) for s in SEEDS]
    keys = rows[0]["point"].keys()
    agg = {k: across_seed([r["point"][k] for r in rows]) for k in keys}
    out = {"n_seeds": len(rows), "primary_coverage": PRIMARY_COVERAGE,
           "across_seed": agg, "per_seed": rows,
           "note": "float64 softmax; ResNet F2 dimension is 40 (not 80); architecture confound stated in Amendment 5 Section 8."}
    (RES / "resnet_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    for k in ("total_gap", "thr_inc", "rank", "thr_ds2", "aurc_diff"):
        a = agg[k]
        print(f"{k:10s} mean={a['mean']:+.4f}  across-seed t-CI=[{a['ci'][0]:+.4f}, {a['ci'][1]:+.4f}]")


if __name__ == "__main__":
    main()