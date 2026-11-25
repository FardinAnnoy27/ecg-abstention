"""Seed aggregation and descriptive per-class accepted counts (post-evaluation).

Reads results/results.json and the preds/ files. Writes results/aggregate_*.csv.
Does not refit anything and does not change any primary result.

Across-seed interval: t-interval on the five seed means, df = 4, two-sided 95%.
This rule was declared in docs/amendments.md before this script was run."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

from .config import SEEDS, PRIMARY_COVERAGE, MIN_CLASS_BEATS, MIN_CLASS_PATIENTS
from .metrics import softmax, threshold_for_coverage

RES = Path("results")
PREDS = Path("preds")
CLASSES = ["N", "S", "V", "F"]
KEYS = ["total_gap", "thr_inc", "rank", "thr_ds2",
        "cov_dev_incart", "abs_cov_dev_incart",
        "aurc_diff", "f1_diff",
        "sel_risk_diff_N", "sel_risk_diff_S", "sel_risk_diff_V", "sel_risk_diff_F"]


def seed_t_interval(values, alpha=0.05):
    v = np.asarray(values, dtype=np.float64)
    n = len(v)
    mean = v.mean()
    sd = v.std(ddof=1)
    tcrit = stats.t.ppf(1 - alpha / 2, df=n - 1)   # 2.776 for n = 5
    half = tcrit * sd / np.sqrt(n)
    return {"mean": mean, "sd": sd, "n": n, "df": n - 1, "t_crit": tcrit,
            "ci_lo": mean - half, "ci_hi": mean + half}


def aggregate_primary(per_seed_csv):
    df = pd.read_csv(per_seed_csv)
    rows = []
    for key in KEYS:
        vals = df.loc[df.key == key, "point"].values
        if len(vals) != len(SEEDS):
            raise ValueError(f"{key}: expected {len(SEEDS)} seeds, got {len(vals)}")
        s = seed_t_interval(vals)
        rows.append({"key": key, **s,
                     "n_seeds_ci_excludes_0": int(((df.loc[df.key == key, "ci_lo"] > 0) |
                                                   (df.loc[df.key == key, "ci_hi"] < 0)).sum())})
    return pd.DataFrame(rows)


def accepted_counts(seed):
    """Per-class beat and patient counts, and accepted-beat counts at 80% coverage.
    tau is taken from VAL, exactly as in evaluate.py."""
    v = np.load(PREDS / f"val_seed{seed}.npz")
    tau = threshold_for_coverage(softmax(v["logits"]).max(axis=1), PRIMARY_COVERAGE)
    rows = []
    for split, group_col in [("ds2", "rec"), ("incart", "pat")]:
        d = np.load(PREDS / f"{split}_seed{seed}.npz")
        p = softmax(d["logits"])
        y = d["y"]
        acc = p.max(axis=1) >= tau
        pred = p.argmax(axis=1)
        groups = d[group_col]
        for c, name in enumerate(CLASSES):
            m = y == c
            ma = m & acc
            rows.append({
                "seed": seed, "split": split, "class": name,
                "beats": int(m.sum()),
                "patients_or_records": int(len(np.unique(groups[m]))) if m.any() else 0,
                "estimable_support_rule": bool(m.sum() >= MIN_CLASS_BEATS and
                                               len(np.unique(groups[m])) >= MIN_CLASS_PATIENTS),
                "accepted_beats": int(ma.sum()),
                "accepted_patients_or_records": int(len(np.unique(groups[ma]))) if ma.any() else 0,
                "accepted_fraction": float(ma.sum() / m.sum()) if m.any() else np.nan,
                "accepted_correct": int((pred[ma] == c).sum()),
                "sel_risk_observed": (float(1 - (pred[ma] == c).mean()) if ma.any() else np.nan),
                "tau": float(tau),
            })
    return rows


def main():
    RES.mkdir(exist_ok=True)

    agg = aggregate_primary(RES / "per_seed_primary.csv")
    agg.to_csv(RES / "aggregate_seed_tint.csv", index=False)

    counts = []
    for s in SEEDS:
        counts += accepted_counts(s)
    cdf = pd.DataFrame(counts)
    cdf.to_csv(RES / "per_class_accepted_by_seed.csv", index=False)

    summ = (cdf.groupby(["split", "class"])
            .agg(beats=("beats", "first"),
                 patients_or_records=("patients_or_records", "first"),
                 estimable=("estimable_support_rule", "first"),
                 accepted_mean=("accepted_beats", "mean"),
                 accepted_min=("accepted_beats", "min"),
                 accepted_max=("accepted_beats", "max"),
                 sel_risk_mean=("sel_risk_observed", "mean"),
                 sel_risk_sd=("sel_risk_observed", "std"))
            .reset_index())
    summ.to_csv(RES / "per_class_accepted_summary.csv", index=False)

    print("Across-seed t-intervals (df = 4, two-sided 95%):")
    print(agg[["key", "mean", "sd", "t_crit", "ci_lo", "ci_hi",
               "n_seeds_ci_excludes_0"]].to_string(index=False))
    print("\nPer-class accepted beats at 80% coverage (summary across seeds):")
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()