from pathlib import Path
import numpy as np
import pandas as pd

from .config import SEEDS, PRIMARY_COVERAGE
from .metrics import softmax, threshold_for_coverage
from .evaluate import gap_stats, estimability, bootstrap_draws, summarise
from .aggregate import seed_t_interval

PREDS = Path("preds")
RES = Path("results")
EXCL_RECS = ["5", "57"]
EXPECTED_RECS = 73
EXPECTED_BEATS = 170383
KEYS = ["total_gap", "thr_inc", "rank", "thr_ds2", "cov_dev_incart", "abs_cov_dev_incart", "aurc_diff", "f1_diff", "sel_risk_diff_N", "sel_risk_diff_S", "sel_risk_diff_V", "sel_risk_diff_F"]

def verify_log_incart():
    log_df = pd.read_csv("data/processed/log_incart.csv")
    sub = log_df[log_df["record"].astype(str).str.lstrip("I0").isin(EXCL_RECS)]
    excluded_kept = int(sub["kept"].sum())
    total_kept = int(log_df["kept"].sum())
    assert excluded_kept == 2110, f"Expected 2110 excluded beats, got {excluded_kept}"
    assert total_kept - excluded_kept == EXPECTED_BEATS, "Mismatch with EXPECTED_BEATS!"
    print(f"Verified log_incart.csv: records {EXCL_RECS} have kept={excluded_kept} (remaining={total_kept - excluded_kept}).")

def eval_seed_excluded(seed):
    v = np.load(PREDS / f"val_seed{seed}.npz")
    d = np.load(PREDS / f"ds2_seed{seed}.npz")
    i = np.load(PREDS / f"incart_seed{seed}.npz")
    rec_inc = i["rec"].astype(str)
    keep = ~np.isin(rec_inc, EXCL_RECS)
    kept_recs = set(rec_inc[keep])
    assert "5" not in kept_recs and "57" not in kept_recs, "Excluded records still present!"
    assert len(kept_recs) == EXPECTED_RECS, f"Expected {EXPECTED_RECS} records, got {len(kept_recs)}"
    assert int(keep.sum()) == EXPECTED_BEATS, f"Expected {EXPECTED_BEATS} beats, got {int(keep.sum())}"
    t2 = {k: d[k] for k in d.files}
    ti = {k: i[k][keep] for k in i.files}
    pv = softmax(v["logits"])
    pd_ = softmax(t2["logits"])
    pi = softmax(ti["logits"])
    tau = threshold_for_coverage(pv.max(axis=1), PRIMARY_COVERAGE)
    pt = gap_stats(pd_, t2["y"], pi, ti["y"], tau)
    est = estimability(ti["y"], ti["pat"])
    draws = bootstrap_draws(seed, t2, ti, tau)
    df = summarise(pt, draws, est)
    df.insert(0, "seed", seed)
    return df

def main():
    verify_log_incart()
    RES.mkdir(exist_ok=True)
    dfs = [eval_seed_excluded(s) for s in SEEDS]
    long = pd.concat(dfs, ignore_index=True)
    long.to_csv(RES / "exploratory_per_seed_excl_I05_I57.csv", index=False)
    agg_rows = []
    for key in KEYS:
        vals = long.loc[long.key == key, "point"].values
        st = seed_t_interval(vals)
        n_excl0 = int(((long.loc[long.key == key, "ci_lo"] > 0) | (long.loc[long.key == key, "ci_hi"] < 0)).sum())
        agg_rows.append({"key": key, **st, "n_seeds_ci_excludes_0": n_excl0})
    agg = pd.DataFrame(agg_rows)
    agg.to_csv(RES / "exploratory_aggregate_excl_I05_I57.csv", index=False)
    print("\nEXPLORATORY (I05 and I57 excluded; 73 INCART records, 170,383 beats)")
    print("Across-seed t-intervals (df = 4, two-sided 95%):")
    print(agg[["key", "mean", "sd", "t_crit", "ci_lo", "ci_hi", "n_seeds_ci_excludes_0"]].to_string(index=False))
    r_row = agg.loc[agg.key == "rank"].iloc[0]
    a_row = agg.loc[agg.key == "aurc_diff"].iloc[0]
    survived = bool(r_row["mean"] > 0 and r_row["ci_lo"] > 0 and a_row["mean"] > 0 and a_row["ci_lo"] > 0)
    print(f"\nPre-registered survival check (rank and aurc_diff mean  and ci_lo  {survived}")

if __name__ == "__main__":
    main()
