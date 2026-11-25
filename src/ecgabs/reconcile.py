"""Reconcile processed counts with reference-annotation counts (Amendment 3).
Reads annotation files only. Run after rebuilding and before any training."""
from pathlib import Path
import numpy as np
import wfdb
from .config import (DS1, DS2, PACED_EXCLUDED, CLASSES,
                     MITBIH_SYM_TO_CLASS, INCART_SYM_TO_CLASS)

PROC = Path("data/processed")


def reference_counts(db, recs, sym_to_class):
    c = {k: 0 for k in CLASSES}
    pn = "mitdb" if db == "mitdb" else "incartdb"
    for rec in recs:
        ann = wfdb.rdann(str(rec), "atr", pn_dir=pn)
        for s in ann.symbol:
            cls = sym_to_class.get(s)
            if cls:
                c[cls] += 1
    return c


def processed_counts(name):
    y = np.load(PROC / f"{name}.npz")["y"]
    return {k: int((y == i).sum()) for i, k in enumerate(CLASSES)}


def report(title, ref, proc):
    print(title)
    for k in CLASSES:
        d = proc[k] - ref[k]
        pct = 100.0 * d / max(ref[k], 1)
        print(f"  {k}: reference={ref[k]:7d}  processed={proc[k]:7d}  diff={d:+d} ({pct:+.2f}%)")


def main():
    for name, recs in [("mitdb_ds1", DS1), ("mitdb_ds2", DS2)]:
        recs = [r for r in recs if r not in PACED_EXCLUDED]
        report(name, reference_counts("mitdb", recs, MITBIH_SYM_TO_CLASS),
               processed_counts(name))
    inc_recs = wfdb.get_record_list("incartdb")
    report("incart", reference_counts("incartdb", inc_recs, INCART_SYM_TO_CLASS),
           processed_counts("incart"))


if __name__ == "__main__":
    main()
