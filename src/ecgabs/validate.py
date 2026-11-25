"""Detector gate, Amendment 2. Run DS1 first; DS2 only after DS1 passes.
Gate uses ±150 ms. The ±75 ms result and per-record offset/miss diagnostic
are reported alongside. Outputs are written under data/validation/."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from .config import (DS1, DS2, PACED_EXCLUDED, FS_TARGET, MATCH_TOL_S,
                     MATCH_TOL_V1_S, DETECTOR_GATE, BEAT_SYMBOLS,
                     DETECTOR, AMENDMENT)
from .records import load_record
from .build import resample_signal
from .detect import detect_peaks, nearest_within

OUT = Path("data/validation")
DS1_PASS_FLAG = OUT / f"gate_ds1_amend{AMENDMENT}_passed.txt"


def _rate(num, den):
    return float(num) / float(den) if den else float("nan")


def evaluate(recs):
    tol_hi = int(round(MATCH_TOL_S * FS_TARGET))
    tol_lo = int(round(MATCH_TOL_V1_S * FS_TARGET))
    rows = []
    for rec in recs:
        x_raw, fs, ref_samp, ref_sym, _ = load_record("mitdb", str(rec))
        x = resample_signal(x_raw, fs, FS_TARGET)
        keep = np.array([s in BEAT_SYMBOLS for s in ref_sym])
        ref = np.round(ref_samp[keep] * FS_TARGET / fs).astype(np.int64)
        det = detect_peaks(x, FS_TARGET)

        ref_hi = nearest_within(ref, det, tol_hi)
        det_hi = nearest_within(det, ref, tol_hi)
        ref_lo = nearest_within(ref, det, tol_lo)
        det_lo = nearest_within(det, ref, tol_lo)

        matched_lo = ref_lo >= 0
        matched_hi = ref_hi >= 0
        offset_only = matched_hi & ~matched_lo
        missed = ~matched_hi

        rows.append({
            "record": rec,
            "n_ref": len(ref), "n_det": len(det),
            "tp_ref_75": int(matched_lo.sum()),
            "tp_ref_150": int(matched_hi.sum()),
            "tp_det_75": int((det_lo >= 0).sum()),
            "tp_det_150": int((det_hi >= 0).sum()),
            "ref_offset_band_75_150": int(offset_only.sum()),
            "ref_missed_150": int(missed.sum()),
        })
    return pd.DataFrame(rows)


def summarise(df, suffix):
    se = _rate(df[f"tp_ref_{suffix}"].sum(), df.n_ref.sum())
    ppv = _rate(df[f"tp_det_{suffix}"].sum(), df.n_det.sum())
    return se, ppv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--set", required=True, choices=["ds1", "ds2"])
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    if args.set == "ds2" and not DS1_PASS_FLAG.exists():
        print("Refusing: DS1 must pass the Amendment 2 gate before DS2 is evaluated.")
        sys.exit(2)

    recs = DS1 if args.set == "ds1" else DS2
    recs = [r for r in recs if r not in PACED_EXCLUDED]
    df = evaluate(recs)
    df.to_csv(OUT / f"detector_{args.set}_{DETECTOR}_amend{AMENDMENT}.csv", index=False)

    se150, ppv150 = summarise(df, "150")
    se75, ppv75 = summarise(df, "75")
    summary = {
        "set": args.set, "detector": DETECTOR, "amendment": AMENDMENT,
        "gate_tolerance_s": MATCH_TOL_S,
        "sensitivity_150": se150, "ppv_150": ppv150,
        "sensitivity_75_reported": se75, "ppv_75_reported": ppv75,
        "offset_band_75_150_total": int(df.ref_offset_band_75_150.sum()),
        "missed_150_total": int(df.ref_missed_150.sum()),
        "gate": DETECTOR_GATE,
    }
    (OUT / f"summary_{args.set}_amend{AMENDMENT}.json").write_text(
        json.dumps(summary, indent=2))

    print(f"[{args.set}] detector={DETECTOR} amendment={AMENDMENT} records={len(recs)}")
    print(f"  Gate (±150 ms): Sensitivity={se150:.4f}  PPV={ppv150:.4f}  gate={DETECTOR_GATE}")
    print(f"  Reported (±75 ms): Sensitivity={se75:.4f}  PPV={ppv75:.4f}")
    print(f"  Reference beats: offset band 75-150 ms={summary['offset_band_75_150_total']}  "
          f"missed within 150 ms={summary['missed_150_total']}")
    worst = df.assign(se150=df.tp_ref_150 / df.n_ref).nsmallest(5, "se150")
    print("Lowest-sensitivity records at ±150 ms:")
    print(worst[["record", "n_ref", "tp_ref_150", "ref_offset_band_75_150",
                 "ref_missed_150", "se150"]].to_string(index=False))

    if se150 < DETECTOR_GATE or ppv150 < DETECTOR_GATE:
        print(f"GATE FAILED on {args.set} (Amendment {AMENDMENT}). "
              "Stop. Any further change is Amendment 3 and needs supervisor sign-off.")
        sys.exit(1)

    if args.set == "ds1":
        DS1_PASS_FLAG.write_text(f"DS1 passed Amendment {AMENDMENT} gate with {DETECTOR} at ±150 ms\n")
    print(f"GATE PASSED on {args.set} (Amendment {AMENDMENT}).")


if __name__ == "__main__":
    main()
