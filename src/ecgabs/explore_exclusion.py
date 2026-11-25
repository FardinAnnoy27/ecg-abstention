"""Exploratory sensitivity analysis: exclude INCART records I05 ('5') and I57 ('57').

Pre-registered in docs/amendments.md (Clarification 2).
Reuses exact gap_stats and bootstrap_draws from evaluate.py.
All outputs are strictly exploratory and saved under results/exploratory_*."""
from pathlib import Path
import numpy as np
import pandas as pd

from .config import SEEDS, PRIMARY_COVERAGE, N_BOOT, BOOT_SEED
from .metrics import softmax, threshold_for_coverage
from .evaluate import gap_stats, bootstrap_draws
from .aggregate import seed_t_interval

PREDS = Path("preds")
RES = Path("results")
EXCL_RECS = ["5", "57"]  # I05 and I57 in INCART npz encoding
EXPECTED_RECS = 73
EXPECTED_BEATS = 170383
KEYS = ["total_gap", "thr_inc", "rank", "thr_ds2",
        "cov_dev_incart", "abs_cov_dev_incart",
        "aurc_diff", "f1_diff",
        "sel_risk_diff_N", "sel_risk_diff_S", "sel_risk_diff_V", "sel_risk_diff_F"]


def verify_log_incart():
    log_df = pd.read_csv("data/processed/log_incart.csv")
    sub = log_df[log_df["record"].astype(str).str.lstrip("I0").isin(EXCL_RECS)]
    excluded_kept = int(sub["kept"].sum())
    total_kept = int(log_df["kept"].sum())
    assert excluded_kept == 2110, f"Expected 2110 excluded beats in log_incart.csv, got {excluded_kept}"
    assert total_kept - excluded_kept == EXPECTED_BEATS, "Mismatch with EXPECTED_BEATS!"
    print(f"Verified log_incart.csv: records {EXCL_RECS} have kept={excluded_kept} (remaining={total_kept - excluded_kept}).")


def eval_seed_excluded(seed):
    v = np.load(PREDS / f"val_seed{seed}.npz")
    d = np.load(PREDS / f"ds2_seed{seed}.npz")
    i = np.load(PREDS / f"incart_seed{seed}.npz")

    # Record-encoding and count assertions (stop immediately if violated)
    rec_inc = i["rec"].astype(str)
    keep = ~np.isin(rec_inc, EXCL_RECS)
    kept_recs = set(rec_inc[keep])
    assert "5" not in kept_recs and "57" not in kept_recs, "Excluded records still present!"
    assert len(kept_recs) == EXPECTED_RECS, f"Expected {EXPECTED_RECS} records, got {len(kept_recs)}"
    assert int(keep.sum()) == EXPECTED_BEATS, f"Expected {EXPECTED_BEATS} beats, got {int(keep.sum())}"

    pv = softmax(v["logits"])
    pd_ = softmax(d["logits"])
    pi = softmax(i["logits"])[keep]
    yi = i["y"][keep]
    pati = i["pat"][keep]

    # Frozen VAL threshold unchanged; INCART oracle recomputed inside gap_stats on 73 records
    tau = threshold_for_coverage(pv.max(axis=1), PRIMARY_COVERAGE)
    pt = gap_stats(pd_, d["y"], pi, yi, tau, PRIMARY_COVERAGE)
    draws = bootstrap_draws(pd_, d["y"], d["rec"], pi, yi, pati,
                            tau, PRIMARY_COVERAGE, N_BOOT, BOOT_SEED + seed)

    rows = []
    for k, val in pt.items():
        if k == "frac_threshold":
            continue
        arr = draws[k]
        ok = arr[~np.isnan(arr)]
        lo, hi = np.percentile(ok, [2.5, 97.5]) if len(ok) else (np.nan, np.nan)
        p1 = float(np.mean(ok <= 0)) if len(ok) else np.nan
        rows.append({"seed": seed, "key": k, "point": val,
                     "ci_lo": lo, "ci_hi": hi, "p_one_sided": p1})
    return rows


def main():
    verify_log_incart()
    RES.mkdir(exist_ok=True)
    rows = []
    for s in SEEDS:
        rows += eval_seed_excluded(s)
    long = pd.DataFrame(rows)
    long.to_csv(RES / "exploratory_per_seed_excl_I05_I57.csv", index=False)

    agg_rows = []
    for key in KEYS:
        vals = long.loc[long.key == key, "point"].values
        st = seed_t_interval(vals)
        n_excl0 = int(((long.loc[long.key == key, "ci_lo"] > 0) |
                       (long.loc[long.key == key, "ci_hi"] < 0)).sum())
        agg_rows.append({"key": key, **st, "n_seeds_ci_excludes_0": n_excl0})
    agg = pd.DataFrame(agg_rows)
    agg.to_csv(RES / "exploratory_aggregate_excl_I05_I57.csv", index=False)

    print("\nEXPLORATORY (I05 & I57 excluded; 73 INCART records, 170,383 beats)")
    print("Across-seed t-intervals (df = 4, two-sided 95%):")
    print(agg[["key", "mean", "sd", "t_crit", "ci_lo", "ci_hi",
               "n_seeds_ci_excludes_0"]].to_string(index=False))

    # Check pre-registered survival criterion (point > 0 and ci_lo > 0)
    r_row = agg.loc[agg.key == "rank"].iloc[0]
    a_row = agg.loc[agg.key == "aurc_diff"].iloc[0]
    survived = (r_row["mean"] > 0 and r_row["ci_lo"] > 0 and
                a_row["mean"] > 0 and a_row["ci_lo"] > 0)
    print(f"\nPre-registered survival check (rank & aurc_diff mean > 0 and ci_lo > 0): {survived}")


if __name__ == "__main__":
    main()