from pathlib import Path

code = '''"""Exact per-record reconciliation (read-only). Amendment 4 prerequisite.

Definitions (aligned with build.py, Amendment 3):
  mapped ref beat   : annotation symbol in the class map (BEAT_SYMBOLS and mapped)
  hit               : some detection's nearest reference is this beat (within tol)
  missed            : mapped ref beat with no hit
  kept detection    : detection i in 1..n-2, nearest ref mapped, label found
  first/last        : detection 0 or n-1 (dropped before labelling)
  no-label          : detection in 1..n-2 with no ref within tol (false positive)
  unmapped          : detection whose nearest ref symbol is unmapped
  dup               : kept detections that share a reference beat with another kept detection
"""
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import wfdb
from .config import (DS1, DS2, PACED_EXCLUDED, FS_TARGET, MATCH_TOL_S,
                     BEAT_SYMBOLS, MITBIH_SYM_TO_CLASS, INCART_SYM_TO_CLASS)
from .records import load_record
from .build import resample_signal
from .detect import detect_peaks, nearest_within

OUT = Path("data/validation")


def account(db, rec, sym_to_class):
    x_raw, fs, ref_all, sym_all, _ = load_record(db, str(rec))
    x = resample_signal(x_raw, fs, FS_TARGET)
    ref_all = np.round(np.asarray(ref_all) * FS_TARGET / fs).astype(np.int64)
    keep = np.array([s in BEAT_SYMBOLS for s in sym_all], dtype=bool)
    ref = ref_all[keep]
    rsym = [s for s, k in zip(sym_all, keep) if k]

    det = detect_peaks(x, FS_TARGET)
    n = len(det)
    tol = int(round(MATCH_TOL_S * FS_TARGET))
    j = nearest_within(det, ref, tol)

    mapped = np.array([sym_to_class.get(s) is not None for s in rsym], dtype=bool)
    hit = np.unique(j[j >= 0])
    hit_mapped = np.intersect1d(hit, np.where(mapped)[0])
    missed_idx = np.setdiff1d(np.where(mapped)[0], hit_mapped)

    kept_mask = np.zeros(n, dtype=bool)
    first_last = 0
    no_label = unmapped = 0
    for i in range(n):
        if i in (0, n - 1):
            if j[i] >= 0 and mapped[j[i]]:
                first_last += 1
            continue
        if j[i] < 0:
            no_label += 1
        elif not mapped[j[i]]:
            unmapped += 1
        else:
            kept_mask[i] = True
    kept = int(kept_mask.sum())
    kept_refs = np.unique(j[kept_mask])
    dup = kept - len(kept_refs)

    rec_row = {"db": db, "record": str(rec), "n_detected": n,
               "n_ref_mapped": int(mapped.sum()), "n_hit_mapped": int(len(hit_mapped)),
               "n_missed_mapped": int(len(missed_idx)),
               "kept": kept, "first_last_matched": first_last,
               "no_label_fp": no_label, "unmapped_det": unmapped, "dup_kept": dup}
    miss_by_sym = Counter(rsym[k] for k in missed_idx)
    ref_by_sym = Counter(s for s, m in zip(rsym, mapped) if m)
    return rec_row, ref_by_sym, miss_by_sym


def run(tag, db, recs, sym_to_class):
    OUT.mkdir(parents=True, exist_ok=True)
    rows, ref_tot, miss_tot = [], Counter(), Counter()
    for rec in recs:
        if rec in PACED_EXCLUDED:
            continue
        r, rt, mt = account(db, rec, sym_to_class)
        rows.append(r)
        ref_tot.update(rt)
        miss_tot.update(mt)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"reconcile_exact_{tag}.csv", index=False)

    sym = pd.DataFrame({"symbol": sorted(set(ref_tot) | set(miss_tot))})
    sym["ref_count"] = sym.symbol.map(lambda s: ref_tot.get(s, 0))
    sym["missed"] = sym.symbol.map(lambda s: miss_tot.get(s, 0))
    sym["recall"] = 1 - sym.missed / sym.ref_count.clip(lower=1)
    sym.to_csv(OUT / f"missed_by_symbol_{tag}.csv", index=False)

    print(f"== {tag} ==")
    print(df[["n_ref_mapped", "n_hit_mapped", "n_missed_mapped", "kept",
              "first_last_matched", "no_label_fp", "unmapped_det", "dup_kept"]].sum().to_string())
    print("Missed reference beats by symbol:")
    print(sym.to_string(index=False))
    print("Worst records by missed mapped beats:")
    print(df.nlargest(5, "n_missed_mapped")[["record", "n_ref_mapped", "n_missed_mapped"]]
          .to_string(index=False))


if __name__ == "__main__":
    run("ds1", "mitdb", DS1, MITBIH_SYM_TO_CLASS)
    run("ds2", "mitdb", DS2, MITBIH_SYM_TO_CLASS)
    run("incart", "incartdb", wfdb.get_record_list("incartdb"), INCART_SYM_TO_CLASS)
'''

Path("src/ecgabs/reconcile_exact.py").write_text(code, encoding="utf-8")
print("Wrote src/ecgabs/reconcile_exact.py")