"""Read-only detector diagnostics (Amendment 4). No model, no thresholds.
Writes per-record, per-class recall, median matching offset, and label-ambiguity counts."""
from pathlib import Path
import numpy as np
import pandas as pd
import wfdb
from .config import (DS1, DS2, PACED_EXCLUDED, FS_TARGET, MATCH_TOL_S, BEAT_SYMBOLS,
                     CLASSES, MITBIH_SYM_TO_CLASS, INCART_SYM_TO_CLASS)
from .records import load_record
from .build import resample_signal
from .detect import detect_peaks, nearest_within

OUT = Path("data/validation")


def per_record(db, rec, sym_to_class):
    x_raw, fs, ref_all, sym_all, _ = load_record(db, str(rec))
    x = resample_signal(x_raw, fs, FS_TARGET)
    ref_all = np.round(np.asarray(ref_all) * FS_TARGET / fs).astype(np.int64)
    keep = np.array([s in BEAT_SYMBOLS for s in sym_all], dtype=bool)
    ref = ref_all[keep]
    rsym = [s for s, k in zip(sym_all, keep) if k]
    cls = np.array([sym_to_class.get(s) or "" for s in rsym])

    det = detect_peaks(x, FS_TARGET)
    tol = int(round(MATCH_TOL_S * FS_TARGET))
    j = nearest_within(ref, det, tol)
    hit = j >= 0

    off_ms = (det[j[hit]] - ref[hit]) * 1000.0 / FS_TARGET
    med_off = float(np.median(off_ms)) if len(off_ms) else np.nan
    med_abs = float(np.median(np.abs(off_ms))) if len(off_ms) else np.nan

    d_lo = np.searchsorted(ref, det - tol, side="left")
    d_hi = np.searchsorted(ref, det + tol, side="right")
    amb_det = int(((d_hi - d_lo) >= 2).sum())

    r_lo = np.searchsorted(det, ref - tol, side="left")
    r_hi = np.searchsorted(det, ref + tol, side="right")
    amb_ref = int(((r_hi - r_lo) >= 2).sum())

    mapped = cls != ""
    rows = []
    for c in CLASSES:
        m = cls == c
        n = int(m.sum())
        h = int((hit & m).sum())
        rows.append({"db": db, "record": str(rec), "class": c, "n_ref": n,
                     "n_hit": h, "n_missed": n - h,
                     "recall": h / n if n else np.nan})
    summary = {"db": db, "record": str(rec), "n_det": int(len(det)),
               "n_ref_mapped": int(mapped.sum()),
               "recall_mapped": float(hit[mapped].mean()) if mapped.any() else np.nan,
               "median_offset_ms": med_off, "median_abs_offset_ms": med_abs,
               "ambiguous_detections": amb_det, "ambiguous_references": amb_ref}
    return rows, summary


def run(tag, db, recs, sym_to_class):
    OUT.mkdir(parents=True, exist_ok=True)
    cls_rows, sum_rows = [], []
    for rec in recs:
        if rec in PACED_EXCLUDED:
            continue
        r, s = per_record(db, rec, sym_to_class)
        cls_rows += r
        sum_rows.append(s)
    cls_df = pd.DataFrame(cls_rows)
    summ = pd.DataFrame(sum_rows)
    cls_df.to_csv(OUT / f"recall_by_class_{tag}.csv", index=False)
    summ.to_csv(OUT / f"recall_by_record_{tag}.csv", index=False)

    tot = cls_df.groupby("class")[["n_ref", "n_hit", "n_missed"]].sum()
    tot["recall"] = tot.n_hit / tot.n_ref
    print(f"== {tag} == records={len(summ)}")
    print(tot.to_string())
    print("Lowest per-record mapped recall:")
    print(summ.nsmallest(8, "recall_mapped")[["record", "n_ref_mapped", "recall_mapped",
                                              "median_offset_ms", "ambiguous_detections"]]
          .to_string(index=False))
    print(f"Records with mapped recall < 0.95: {int((summ.recall_mapped < 0.95).sum())}")


if __name__ == "__main__":
    run("ds1", "mitdb", DS1, MITBIH_SYM_TO_CLASS)
    run("ds2", "mitdb", DS2, MITBIH_SYM_TO_CLASS)
    run("incart", "incartdb", wfdb.get_record_list("incartdb"), INCART_SYM_TO_CLASS)
