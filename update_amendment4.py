from pathlib import Path

amendment4_text = """
## Amendment 4: Detector Recall Diagnostics and Reporting Addition
- **Date:** 2026-11-26. **Supervisor sign-off:** ________
- **Trigger:** Exact reconciliation of reference annotations against detections, run before training, shows class-dependent and record-dependent detector losses that the Amendment 2 gate does not constrain. The identity closes exactly on all three sets: DS1 mapped reference beats 51,013 = 50,597 matched + 416 missed; DS2 49,705 = 49,563 + 142; INCART 175,869 = 172,610 + 3,259.
- **Observations:**
  - DS1: S-class missed 66 of 944. Symbol `a`: 65 of 100 missed (recall 0.35). Symbol `A`: 1 of 810 missed (recall 0.999). V-class missed 241 of 3,683 (recall 0.935). Per-record V distribution: to be reported by `recall_report.py`.
  - DS2: symbol `a` recall 0.80 (10 of 50); V recall 0.970 (95 of 3,220 missed).
  - INCART: 3,259 of 175,869 missed. Records I57 (1,905 of 2,869 missed) and I05 (626 of 1,776) account for 2,531 of these (77.7%). Aggregate recall across the other 73 records is 99.6%. Per-record and per-class recall is not asserted here and will be reported from the script output.
  - Record 208 (DS1): at ±75 ms the gate missed 790 of 2,955 beats; at ±150 ms, 109 mapped beats are missed. The reduction is attributed to offset-band matching (75–150 ms), not to additional detections.
  - Duplicate matches: none in DS1 or DS2; 24 in INCART, where one reference beat was matched by more than one detection and each detection was kept as a separate sample.
- **Decision:** Training proceeds under Option A. Detector, ±150 ms tolerance, class mapping, split, model, training procedure, seeds, and primary endpoint are unchanged. Detector recall is reported as an upstream stage. The abstention decomposition is interpreted as conditional on detection.
- **Interpretation limits:** (i) All evaluation populations are detector-selected, so results describe beats the detector found. (ii) Training S-class under-represents aberrated beats (symbol `a`, DS1 recall 0.35), so the model's S class is trained on a non-representative subset. (iii) INCART records I57 and I05 contribute most of the INCART misses. Their effect on the primary endpoint depends on detector behaviour, not only on classifier behaviour.
- **Pre-specified reporting:**
  1. Per-record, per-class recall tables for DS1, DS2, and INCART (`recall_report.py`).
  2. Per-record median matching offset and label-ambiguity counts.
  3. Primary INCART endpoint computed on all 75 pre-registered records.
  4. Exploratory, post hoc, and labelled as such: the primary analysis repeated excluding INCART records whose mapped detector recall is below 0.95. The exclusion list is taken from the script output, not chosen by hand. Exploratory results cannot change the primary conclusion.
  5. Duplicate INCART matches are retained and reported. A duplicate-removed analysis is exploratory.
- **Disclosure:** Detector diagnostics on DS2 and INCART were examined before training. No classifier output on DS2 or INCART has been observed. No abstention threshold has been fitted.
- **Stopping rule:** If the I57 or I05 investigation finds label misalignment rather than detection failure, training may proceed, but no evaluation runs until a further amendment documents the fix. Any change to the detector, tolerance, or labels after this point requires a new amendment.
"""

amd_path = Path("docs/amendments.md")
existing = amd_path.read_text(encoding="utf-8") if amd_path.exists() else "# Protocol Amendments\n"
if "Amendment 4:" not in existing:
    amd_path.write_text(existing.rstrip() + "\n" + amendment4_text, encoding="utf-8")
    print("Appended Amendment 4 to docs/amendments.md")

recall_code = '''"""Read-only detector diagnostics (Amendment 4). No model, no thresholds.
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
'''

Path("src/ecgabs/recall_report.py").write_text(recall_code, encoding="utf-8")
print("Wrote src/ecgabs/recall_report.py")