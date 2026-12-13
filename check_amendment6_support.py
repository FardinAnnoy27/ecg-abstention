"""Check beat counts and unique patient counts per class for Amendment 6 splits
against the Amendment 3 support rule (>= 30 beats and >= 5 patients/records).
"""
import json
from pathlib import Path
import numpy as np
from ecgabs.config import N_CLASSES

CLASS_NAMES = ["N", "S", "V", "F"]
PROC = Path("data/processed")
SPLIT_FILE = Path("docs/amendment6_split.json")


def summarize(name, y, pat):
    print(f"\n=== {name} (total beats={len(y)}, unique patients={len(np.unique(pat))}) ===")
    for c in range(N_CLASSES):
        m = y == c
        n_beats = int(m.sum())
        n_pats = int(len(np.unique(pat[m]))) if n_beats > 0 else 0
        ok = (n_beats >= 30) and (n_pats >= 5)
        status = "ESTIMABLE" if ok else "NOT ESTIMABLE (<30 beats or <5 patients)"
        print(f"  Class {c} ({CLASS_NAMES[c]}): beats={n_beats:6d}, patients={n_pats:2d} -> {status}")


def main():
    sp = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    di = np.load(PROC / "incart.npz")
    d2 = np.load(PROC / "mitdb_ds2.npz")

    is_tr = np.isin(di["pat"], sp["train_patients"])
    is_va = np.isin(di["pat"], sp["val_patients"])

    summarize("INCART_TRAIN (source train)", di["y"][is_tr], di["pat"][is_tr])
    summarize("INCART_VAL   (source val)", di["y"][is_va], di["pat"][is_va])
    summarize("MITDB_DS2    (target test)", d2["y"], d2["pat"])


if __name__ == "__main__":
    main()