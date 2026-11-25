"""Evaluation (Amendment 3). tau is calibrated on VAL only. The frozen tau is
applied to DS2 (same device) and INCART (cross device). Gap decomposition and
cluster bootstrap: INCART by patient, DS2 by record."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from .config import (SEEDS, PRIMARY_COVERAGE, SECONDARY_COVERAGES, N_BOOT,
                     BOOT_SEED, MIN_CLASS_BEATS, MIN_CLASS_PATIENTS, N_CLASSES)
from .metrics import (softmax, threshold_for_coverage, selective_metrics, aurc,
                      ece, brier, fit_temperature, risk_at, decompose, holm,
                      cluster_indices, draw, boot_p_one_sided)

PREDS = Path("preds")
RES = Path("results")
CLASS_NAMES = ["N", "S", "V", "F"]
SECONDARY = (["thr_inc", "rank", "thr_ds2", "cov_dev_incart", "aurc_diff", "f1_diff"]
             + [f"sel_risk_diff_{c}" for c in CLASS_NAMES])


def load_split(seed, split):
    d = np.load(PREDS / f"{split}_seed{seed}.npz")
    return {k: d[k] for k in d.files}


def gap_stats(p2, y2, pi, yi, tau):
    """All contrasts at the frozen tau, on (possibly resampled) arrays."""
    tau_o2 = threshold_for_coverage(p2.max(axis=1), PRIMARY_COVERAGE)
    tau_oi = threshold_for_coverage(pi.max(axis=1), PRIMARY_COVERAGE)
    r2f, _ = risk_at(p2, y2, tau)
    r2o, _ = risk_at(p2, y2, tau_o2)
    rif, cif = risk_at(pi, yi, tau)
    rio, _ = risk_at(pi, yi, tau_oi)
    out = dict(decompose(rif, rio, r2o, r2f))
    m2 = selective_metrics(p2, y2, tau)
    mi = selective_metrics(pi, yi, tau)
    out["cov_dev_incart"] = cif - PRIMARY_COVERAGE
    out["abs_cov_dev_incart"] = abs(cif - PRIMARY_COVERAGE)
    out["aurc_diff"] = aurc(pi, yi) - aurc(p2, y2)
    out["f1_diff"] = mi["selective_macro_f1"] - m2["selective_macro_f1"]
    for c in range(N_CLASSES):
        out[f"sel_risk_diff_{CLASS_NAMES[c]}"] = mi[f"sel_risk_{c}"] - m2[f"sel_risk_{c}"]
    return out


def estimability(y, groups):
    est = {}
    for c, name in enumerate(CLASS_NAMES):
        m = y == c
        est[name] = bool(m.sum() >= MIN_CLASS_BEATS and len(np.unique(groups[m])) >= MIN_CLASS_PATIENTS)
    return est


def bootstrap_draws(seed, t2, ti, tau):
    rng = np.random.default_rng(BOOT_SEED + seed)
    _, ds2_cl = cluster_indices(t2["rec"])
    _, inc_cl = cluster_indices(ti["pat"])
    p2 = softmax(t2["logits"])
    pi = softmax(ti["logits"])
    y2, yi = t2["y"], ti["y"]
    draws = []
    for _ in range(N_BOOT):
        i2 = draw(ds2_cl, rng)
        ii = draw(inc_cl, rng)
        draws.append(gap_stats(p2[i2], y2[i2], pi[ii], yi[ii], tau))
    return draws


def summarise(point, draws, est):
    rows = []
    for k, v in point.items():
        if k.startswith("sel_risk_diff_") and not est[k.rsplit("_", 1)[1]]:
            rows.append({"key": k, "point": v, "ci_lo": np.nan, "ci_hi": np.nan,
                         "p_one_sided": np.nan, "note": "not estimable (support rule)"})
            continue
        vals = np.array([d[k] for d in draws], dtype=np.float64)
        ok = ~np.isnan(vals)
        lo, hi = np.percentile(vals[ok], [2.5, 97.5]) if ok.any() else (np.nan, np.nan)
        rows.append({"key": k, "point": v, "ci_lo": lo, "ci_hi": hi,
                     "p_one_sided": boot_p_one_sided(vals), "note": ""})
    df = pd.DataFrame(rows)
    sec = df.key.isin(SECONDARY)
    p_raw = df.loc[sec, "p_one_sided"].fillna(1.0).values
    df["holm_p"] = np.nan
    df.loc[sec, "holm_p"] = holm(p_raw)
    return df


def run_seed(seed):
    v = load_split(seed, "val")
    t2 = load_split(seed, "ds2")
    ti = load_split(seed, "incart")

    T = fit_temperature(v["logits"], v["y"])
    p_val = softmax(v["logits"])
    covs = [PRIMARY_COVERAGE] + SECONDARY_COVERAGES
    taus = {c: threshold_for_coverage(p_val.max(axis=1), c) for c in covs}

    p2 = softmax(t2["logits"])
    pi = softmax(ti["logits"])
    y2, yi = t2["y"], ti["y"]

    rec = {"seed": seed, "temperature": T,
           "n_val": int(len(v["y"])), "n_ds2": int(len(y2)), "n_incart": int(len(yi)),
           "ece_ds2_raw": ece(p2, y2), "ece_incart_raw": ece(pi, yi),
           "ece_ds2_ts": ece(softmax(t2["logits"] / T), y2),
           "ece_incart_ts": ece(softmax(ti["logits"] / T), yi),
           "brier_ds2": brier(p2, y2), "brier_incart": brier(pi, yi),
           "aurc_ds2": aurc(p2, y2), "aurc_incart": aurc(pi, yi)}

    for c in covs:
        key = f"cov{int(round(c * 100))}"
        rec[f"{key}_tau"] = taus[c]
        rec[f"{key}_ds2"] = selective_metrics(p2, y2, taus[c])
        rec[f"{key}_incart"] = selective_metrics(pi, yi, taus[c])

    tau_p = taus[PRIMARY_COVERAGE]
    point = gap_stats(p2, y2, pi, yi, tau_p)
    est = {**{f"ds2_{k}": v for k, v in estimability(y2, t2["rec"]).items()},
           **estimability(yi, ti["pat"])}
    est_both = {k: est[k] and est[f"ds2_{k}"] for k in CLASS_NAMES}

    draws = bootstrap_draws(seed, t2, ti, tau_p)
    rec["primary_summary"] = summarise(point, draws, est_both).to_dict("records")
    rec["estimable"] = est_both
    return rec


def main():
    RES.mkdir(exist_ok=True)
    per_seed = [run_seed(s) for s in SEEDS]

    with open(RES / "results.json", "w") as f:
        json.dump(per_seed, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))

    rows = []
    for r in per_seed:
        for row in r["primary_summary"]:
            rows.append({"seed": r["seed"], **row})
    long = pd.DataFrame(rows)
    long.to_csv(RES / "per_seed_primary.csv", index=False)

    agg = long.groupby("key")["point"].agg(["mean", "std"]).reset_index()
    agg.to_csv(RES / "aggregate_point_estimates.csv", index=False)
    print("Per-seed primary endpoint (total_gap) and decomposition:")
    print(long[long.key.isin(["total_gap", "thr_inc", "rank", "thr_ds2", "frac_threshold",
                              "cov_dev_incart", "abs_cov_dev_incart"])]
          .to_string(index=False))
    print(f"\nWritten to {RES}/")


if __name__ == "__main__":
    main()
