"""Build beat datasets. Amendment 3 (2026-11-25):
- labels matched against beat annotations only (same definition as the gate);
- first and last detected beat of each record excluded explicitly;
- local RR mean uses up to 10 preceding intervals.
Deterministic: no randomness."""
import argparse
from pathlib import Path
from fractions import Fraction
import numpy as np
import pandas as pd
from scipy.signal import resample_poly
import wfdb

from .config import (FS_TARGET, BEAT_HALF, MATCH_TOL_S, CLASSES, DS1, DS2,
                     PACED_EXCLUDED, MITBIH_SYM_TO_CLASS, INCART_SYM_TO_CLASS,
                     BEAT_SYMBOLS)
from .records import load_record
from .detect import detect_peaks, nearest_within


def resample_signal(x, fs_in, fs_out):
    frac = Fraction(fs_out, int(round(fs_in)))
    return resample_poly(x, frac.numerator, frac.denominator)


def process_record(db, rec, sym_to_class):
    x_raw, fs, ref_samp, ref_sym, pid = load_record(db, str(rec))
    x = resample_signal(x_raw, fs, FS_TARGET).astype(np.float64)
    ref_all = np.round(np.asarray(ref_samp) * FS_TARGET / fs).astype(np.int64)

    keep = np.array([s in BEAT_SYMBOLS for s in ref_sym], dtype=bool)
    ref = ref_all[keep]
    ref_sym_b = [s for s, k in zip(ref_sym, keep) if k]

    det = detect_peaks(x, FS_TARGET)
    counts = {"detected": int(len(det)), "dropped_first_last": 0,
              "dropped_no_label": 0, "dropped_unmapped": 0,
              "dropped_edge": 0, "kept": 0}
    if len(det) < 3:
        return None, counts, pid

    tol = int(round(MATCH_TOL_S * FS_TARGET))
    j = nearest_within(det, ref, tol)
    rr_all = np.diff(det) / FS_TARGET
    counts["dropped_first_last"] = 2

    beats, rr, y = [], [], []
    for i in range(1, len(det) - 1):
        if j[i] < 0:
            counts["dropped_no_label"] += 1
            continue
        cls = sym_to_class.get(ref_sym_b[j[i]])
        if cls is None:
            counts["dropped_unmapped"] += 1
            continue
        r = int(det[i])
        if r - BEAT_HALF < 0 or r + BEAT_HALF > len(x):
            counts["dropped_edge"] += 1
            continue
        w = x[r - BEAT_HALF:r + BEAT_HALF].astype(np.float32)
        w = (w - w.mean()) / (w.std() + 1e-8)
        pre = rr_all[i - 1]
        post = rr_all[i]
        local = rr_all[max(0, i - 10):i].mean()
        beats.append(w)
        rr.append([pre, post, local, pre / (post + 1e-8),
                   pre / (local + 1e-8), post / (local + 1e-8)])
        y.append(CLASSES.index(cls))
        counts["kept"] += 1

    counts["ref_beats_in_record"] = int(len(ref))
    if not beats:
        return None, counts, pid
    return (np.stack(beats).astype(np.float32),
            np.asarray(rr, dtype=np.float32),
            np.asarray(y, dtype=np.int64)), counts, pid


def build(db, recs, sym_to_class, out_path):
    B, R, Y, REC, PAT, log = [], [], [], [], [], []
    for rec in recs:
        out, counts, pid = process_record(db, rec, sym_to_class)
        log.append({"db": db, "record": str(rec), "patient": pid, **counts})
        if out is None:
            continue
        beats, rr, y = out
        rec_id = int(rec) if db == "mitdb" else int(str(rec)[1:])
        B.append(beats); R.append(rr); Y.append(y)
        REC.append(np.full(len(y), rec_id, dtype=np.int64))
        PAT.append(np.full(len(y), pid, dtype=np.int64))
    np.savez(out_path,
             beats=np.concatenate(B), rr=np.concatenate(R),
             y=np.concatenate(Y), rec=np.concatenate(REC),
             pat=np.concatenate(PAT))
    return log


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--set", required=True, choices=["ds1", "ds2", "incart"])
    p.add_argument("--out", default="data/processed")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.set in ("ds1", "ds2"):
        recs = DS1 if args.set == "ds1" else DS2
        recs = [r for r in recs if r not in PACED_EXCLUDED]
        log = build("mitdb", recs, MITBIH_SYM_TO_CLASS, out / f"mitdb_{args.set}.npz")
    else:
        recs = wfdb.get_record_list("incartdb")
        log = build("incartdb", recs, INCART_SYM_TO_CLASS, out / "incart.npz")

    pd.DataFrame(log).to_csv(out / f"log_{args.set}.csv", index=False)
    print(f"Done: {args.set}. Records processed: {len(log)}")


if __name__ == "__main__":
    main()
