from pathlib import Path

files = {
    "docs/amendments.md": """# Protocol Amendments

## Amendment 1 (dated 2026-11-25)
Protocol v1.0 detector gate failed on MIT-BIH (sensitivity 0.9297, PPV 0.9983; gate 0.99). Detector changed to WFDB XQRS (`wfdb.processing.xqrs_detect`, default parameters, wfdb 4.1.2), applied to the 250 Hz signal. Pan–Tompkins with a global threshold retained as a pre-specified fallback, used only if XQRS fails the DS1 gate. Gate evaluation order: DS1 first; DS2 only after DS1 passes. Disclosure: the failed v1.0 gate was evaluated on DS1 and DS2 together, so DS2 detector diagnostics have been seen; no model or threshold was fitted on DS2. Matching tolerance (±75 ms), class mapping, beat window, model, abstention rule, and endpoints are unchanged.
""",

    "src/ecgabs/config.py": '''"""Locked protocol constants (v1.0 + Amendment 1). Any change requires a dated amendment."""

FS_TARGET = 250            # Hz, both databases resampled to this
BEAT_HALF = 125            # samples each side of R -> 250-sample window
MATCH_TOL_S = 0.075        # s, label-matching tolerance
REFRACTORY_S = 0.200       # s, minimum separation between detected peaks
DETECTOR_GATE = 0.99       # sensitivity and PPV gate before modelling
DETECTOR = "xqrs"          # Amendment 1, 2026-11-25. Fallback: "pan_tompkins".

DS1 = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122,
       124, 201, 203, 205, 207, 208, 209, 215, 220, 223, 230]
DS2 = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210,
       212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234]
PACED_EXCLUDED = [102, 104, 107, 217]

VAL_RECORDS = [sorted(DS1)[i] for i in (0, 5, 10, 15, 20)]
TRAIN_RECORDS = [r for r in sorted(DS1) if r not in VAL_RECORDS]

CLASSES = ["N", "S", "V", "F"]

MITBIH_MAP = {
    "N": ["N", "L", "R", "e", "j"],
    "S": ["A", "a", "J", "S"],
    "V": ["V", "E"],
    "F": ["F"],
}

INCART_MAP = {
    "N": ["N", "R", "B", "j"],
    "S": ["A", "S"],
    "V": ["V"],
    "F": ["F"],
}

BEAT_SYMBOLS = set("NLRBAaJSVrFejnEfQ/")

def invert(mapping):
    out = {}
    for cls, syms in mapping.items():
        for s in syms:
            if s in out:
                raise ValueError(f"symbol {s} maps to two classes")
            out[s] = cls
    return out

MITBIH_SYM_TO_CLASS = invert(MITBIH_MAP)
INCART_SYM_TO_CLASS = invert(INCART_MAP)
''',

    "src/ecgabs/detect.py": '''"""R-peak detection. Amendment 1 (2026-11-25): primary detector is WFDB XQRS.
Simplified Pan-Tompkins is retained only as the pre-specified fallback."""
import numpy as np
import wfdb.processing
from scipy.signal import butter, filtfilt, find_peaks
from .config import REFRACTORY_S, DETECTOR


def xqrs_peaks(x, fs):
    """WFDB XQRS adaptive QRS detector. Deterministic for a given input."""
    peaks = wfdb.processing.xqrs_detect(
        sig=np.asarray(x, dtype=np.float64), fs=fs, verbose=False)
    return np.unique(np.asarray(peaks, dtype=np.int64))


def pan_tompkins(x, fs):
    """Simplified Pan-Tompkins (fallback only). Global threshold."""
    x = np.asarray(x, dtype=np.float64)
    b, a = butter(2, [5.0, 15.0], btype="bandpass", fs=fs)
    bp = filtfilt(b, a, x)
    deriv = np.convolve(bp, np.array([-1.0, -2.0, 0.0, 2.0, 1.0]) * (fs / 8.0),
                        mode="same")
    sq = deriv ** 2
    win = max(1, int(round(0.150 * fs)))
    integ = np.convolve(sq, np.ones(win) / win, mode="same")
    refr = int(round(REFRACTORY_S * fs))
    height = 0.3 * np.percentile(integ, 99)
    cand, _ = find_peaks(integ, height=height, distance=refr)
    half = int(round(0.1 * fs))
    r = []
    for p in cand:
        lo, hi = max(0, p - half), min(len(bp), p + half + 1)
        r.append(lo + int(np.argmax(np.abs(bp[lo:hi]))))
    return np.unique(np.asarray(r, dtype=np.int64))


def detect_peaks(x, fs, method=None):
    """Dispatch to the detector named in config.DETECTOR (or an override)."""
    method = method or DETECTOR
    if method == "xqrs":
        return xqrs_peaks(x, fs)
    if method == "pan_tompkins":
        return pan_tompkins(x, fs)
    raise ValueError(f"unknown detector: {method}")


def nearest_within(a, b, tol):
    """For each element of a, index into sorted b of the nearest element,
    or -1 if no element of b lies within tol samples."""
    a = np.asarray(a, dtype=np.int64)
    b = np.sort(np.asarray(b, dtype=np.int64))
    out = np.full(len(a), -1, dtype=np.int64)
    if len(a) == 0 or len(b) == 0:
        return out
    j = np.searchsorted(b, a)
    jl = np.clip(j - 1, 0, len(b) - 1)
    jr = np.clip(j, 0, len(b) - 1)
    dl = np.abs(b[jl] - a)
    dr = np.abs(b[jr] - a)
    best = np.where(dl <= dr, jl, jr)
    ok = np.minimum(dl, dr) <= tol
    out[ok] = best[ok]
    return out
''',

    "src/ecgabs/build.py": '''"""Build beat datasets. Deterministic: no randomness anywhere in this file."""
import argparse
from pathlib import Path
import numpy as np
import wfdb
from fractions import Fraction
from scipy.signal import resample_poly

from .config import (FS_TARGET, BEAT_HALF, MATCH_TOL_S, CLASSES,
                     DS1, DS2, PACED_EXCLUDED,
                     MITBIH_SYM_TO_CLASS, INCART_SYM_TO_CLASS)
from .records import load_record
from .detect import detect_peaks, nearest_within


def resample_signal(x, fs_in, fs_out):
    frac = Fraction(fs_out, int(round(fs_in)))
    return resample_poly(x, frac.numerator, frac.denominator)


def process_record(db, rec, sym_to_class):
    x_raw, fs, ref_samp, ref_sym, pid = load_record(db, str(rec))
    x = resample_signal(x_raw, fs, FS_TARGET).astype(np.float64)
    ref = np.round(ref_samp * FS_TARGET / fs).astype(np.int64)
    det = detect_peaks(x, FS_TARGET)

    tol = int(round(MATCH_TOL_S * FS_TARGET))
    counts = {"detected": len(det), "dropped_no_label": 0,
              "dropped_unmapped": 0, "dropped_edge": 0, "kept": 0}
    beats, rr, y = [], [], []
    if len(det) < 12:
        return None, counts, pid

    j = nearest_within(det, ref, tol)
    rr_all = np.diff(det) / FS_TARGET
    eps = 1e-8

    for i in range(10, len(det) - 1):
        if j[i] < 0:
            counts["dropped_no_label"] += 1
            continue
        cls = sym_to_class.get(ref_sym[j[i]])
        if cls is None:
            counts["dropped_unmapped"] += 1
            continue
        r = det[i]
        if r - BEAT_HALF < 0 or r + BEAT_HALF > len(x):
            counts["dropped_edge"] += 1
            continue
        w = x[r - BEAT_HALF:r + BEAT_HALF].astype(np.float32)
        w = (w - w.mean()) / (w.std() + eps)
        pre = rr_all[i - 1]
        post = rr_all[i]
        local = rr_all[i - 10:i].mean()
        beats.append(w)
        rr.append([pre, post, local, pre / (post + eps),
                   pre / (local + eps), post / (local + eps)])
        y.append(CLASSES.index(cls))
        counts["kept"] += 1

    if not beats:
        return None, counts, pid
    return (np.stack(beats).astype(np.float32),
            np.asarray(rr, dtype=np.float32),
            np.asarray(y, dtype=np.int64),
            pid, counts), counts, pid


def build(db, recs, sym_to_class, out_path):
    B, R, Y, REC, PAT, log = [], [], [], [], [], []
    for rec in recs:
        out, counts, pid = process_record(db, rec, sym_to_class)
        log.append({"db": db, "record": str(rec), "patient": pid, **counts})
        if out is None:
            continue
        beats, rr, y, pid, _ = out
        B.append(beats); R.append(rr); Y.append(y)
        rec_id = int(rec) if db == "mitdb" else int(str(rec)[1:])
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
        log = build("mitdb", recs, MITBIH_SYM_TO_CLASS,
                    out / f"mitdb_{args.set}.npz")
    else:
        recs = wfdb.get_record_list("incartdb")
        log = build("incartdb", recs, INCART_SYM_TO_CLASS,
                    out / "incart.npz")

    import pandas as pd
    pd.DataFrame(log).to_csv(out / f"log_{args.set}.csv", index=False)
    print(f"Done: {args.set}. Records processed: {len(log)}")


if __name__ == "__main__":
    main()
''',

    "src/ecgabs/validate.py": '''"""Detector gate (Amendment 1). Run DS1 first; DS2 only after DS1 passes."""
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from .config import (DS1, DS2, PACED_EXCLUDED, FS_TARGET, MATCH_TOL_S,
                     DETECTOR_GATE, BEAT_SYMBOLS, DETECTOR)
from .records import load_record
from .build import resample_signal
from .detect import detect_peaks, nearest_within

OUT = Path("data/validation")
DS1_PASS_FLAG = OUT / "gate_ds1_passed.txt"


def evaluate(recs):
    tol = int(round(MATCH_TOL_S * FS_TARGET))
    rows = []
    for rec in recs:
        x_raw, fs, ref_samp, ref_sym, _ = load_record("mitdb", str(rec))
        x = resample_signal(x_raw, fs, FS_TARGET)
        keep = np.array([s in BEAT_SYMBOLS for s in ref_sym])
        ref = np.round(ref_samp[keep] * FS_TARGET / fs).astype(np.int64)
        det = detect_peaks(x, FS_TARGET)
        m_ref = nearest_within(ref, det, tol)
        m_det = nearest_within(det, ref, tol)
        rows.append({"record": rec,
                     "n_ref": len(ref), "tp_ref": int((m_ref >= 0).sum()),
                     "n_det": len(det), "tp_det": int((m_det >= 0).sum())})
    df = pd.DataFrame(rows)
    se = df.tp_ref.sum() / df.n_ref.sum()
    ppv = df.tp_det.sum() / df.n_det.sum()
    return df, se, ppv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--set", required=True, choices=["ds1", "ds2"])
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    if args.set == "ds2" and not DS1_PASS_FLAG.exists():
        print("Refusing: DS1 gate must pass before DS2 is evaluated (Amendment 1).")
        sys.exit(2)

    recs = DS1 if args.set == "ds1" else DS2
    recs = [r for r in recs if r not in PACED_EXCLUDED]
    df, se, ppv = evaluate(recs)
    df.to_csv(OUT / f"detector_{args.set}_{DETECTOR}.csv", index=False)

    print(f"[{args.set}] detector={DETECTOR} records={len(recs)} "
          f"Sensitivity={se:.4f} PPV={ppv:.4f} gate={DETECTOR_GATE}")
    worst = df.assign(se=df.tp_ref / df.n_ref).nsmallest(5, "se")
    print("Lowest-sensitivity records:")
    print(worst[["record", "n_ref", "tp_ref", "se"]].to_string(index=False))

    if se < DETECTOR_GATE or ppv < DETECTOR_GATE:
        print(f"GATE FAILED on {args.set}. Do not build datasets. "
              "Stop; any further change requires Amendment 2.")
        sys.exit(1)

    if args.set == "ds1":
        DS1_PASS_FLAG.write_text(f"DS1 gate passed with {DETECTOR}\\n")
    print(f"GATE PASSED on {args.set}.")


if __name__ == "__main__":
    main()
''',

    "tests/test_detect.py": '''from pathlib import Path
import numpy as np
import pytest
from ecgabs.detect import detect_peaks, nearest_within
from ecgabs.records import load_record
from ecgabs.build import resample_signal
from ecgabs.config import FS_TARGET, MATCH_TOL_S


def test_xqrs_sanity_on_ds1_record_101_first_30s():
    x_raw, fs, ref_samp, ref_sym, _ = load_record("mitdb", "101")
    x = resample_signal(x_raw, fs, FS_TARGET)[: 30 * FS_TARGET]
    ref = np.round(ref_samp * FS_TARGET / fs).astype(np.int64)
    ref = ref[ref < len(x)]
    det = detect_peaks(x, FS_TARGET)
    det = det[det < len(x)]
    matched = nearest_within(ref, det, int(round(MATCH_TOL_S * FS_TARGET)))
    assert (matched >= 0).mean() > 0.9
'''
}

for path, content in files.items():
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    print(f"Updated {path} ({len(content)} bytes)")