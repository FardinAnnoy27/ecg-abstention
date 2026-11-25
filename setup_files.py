from pathlib import Path

files = {
    "src/ecgabs/__init__.py": "",
    "src/ecgabs/config.py": '''"""Locked protocol constants (v1.0). Any change requires a dated amendment."""

FS_TARGET = 250            # Hz, both databases resampled to this
BEAT_HALF = 125            # samples each side of R -> 250-sample window
MATCH_TOL_S = 0.075        # s, label-matching tolerance
REFRACTORY_S = 0.200       # s, minimum separation between detected peaks
DETECTOR_GATE = 0.99       # sensitivity and PPV gate before modelling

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

    "src/ecgabs/records.py": '''"""Deterministic WFDB loading. Reads one lead only to limit RAM."""
import re
import numpy as np
import wfdb

PN_DIR = {"mitdb": "mitdb", "incartdb": "incartdb"}
LEAD = {"mitdb": "MLII", "incartdb": "II"}


def _lead_index(sig_names, wanted, rec):
    names = [s.strip().upper() for s in sig_names]
    if wanted.upper() not in names:
        raise ValueError(f"{rec}: lead {wanted} not found. Leads: {sig_names}")
    return names.index(wanted.upper())


def patient_id(db, rec, comments):
    if db == "mitdb":
        return int(rec)
    text = " ".join(comments)
    m = re.search(r"[Pp]atient\\D*(\\d+)", text)
    if not m:
        raise ValueError(f"{rec}: patient number not found in header: {text[:200]}")
    return int(m.group(1))


def load_record(db, rec):
    """Return (signal float64, fs, ref_samples, ref_symbols, patient_id)."""
    pn = PN_DIR[db]
    hdr = wfdb.rdheader(rec, pn_dir=pn)
    idx = _lead_index(hdr.sig_name, LEAD[db], rec)
    sig = wfdb.rdrecord(rec, pn_dir=pn, channels=[idx])
    x = sig.p_signal[:, 0].astype(np.float64)
    ann = wfdb.rdann(rec, "atr", pn_dir=pn)
    return (x, float(hdr.fs), np.asarray(ann.sample, dtype=np.int64),
            list(ann.symbol), patient_id(db, rec, hdr.comments))
''',

    "src/ecgabs/detect.py": '''"""Simplified Pan-Tompkins R-peak detector and nearest-match helper."""
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks
from .config import REFRACTORY_S


def pan_tompkins(x, fs):
    """Return sorted R-peak sample indices (int64). Deterministic."""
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


def nearest_within(a, b, tol):
    """For each element of a, index into sorted b of nearest element, or -1."""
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
from .detect import pan_tompkins, nearest_within


def resample_signal(x, fs_in, fs_out):
    frac = Fraction(fs_out, int(round(fs_in)))
    return resample_poly(x, frac.numerator, frac.denominator)


def process_record(db, rec, sym_to_class):
    x_raw, fs, ref_samp, ref_sym, pid = load_record(db, rec)
    x = resample_signal(x_raw, fs, FS_TARGET).astype(np.float64)
    ref = np.round(ref_samp * FS_TARGET / fs).astype(np.int64)
    det = pan_tompkins(x, FS_TARGET)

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
        rec_num = int(rec) if db == "mitdb" else int(str(rec)[1:])
        B.append(beats); R.append(rr); Y.append(y)
        REC.append(np.full(len(y), rec_num, dtype=np.int64))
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

    "src/ecgabs/validate.py": '''"""Detector gate: sensitivity and PPV on DS1 and DS2 reference beats."""
import sys
import numpy as np
from .config import (DS1, DS2, PACED_EXCLUDED, FS_TARGET, MATCH_TOL_S,
                     DETECTOR_GATE, BEAT_SYMBOLS)
from .records import load_record
from .build import resample_signal
from .detect import pan_tompkins, nearest_within


def main():
    tol = int(round(MATCH_TOL_S * FS_TARGET))
    tp_ref = n_ref = n_det = tp_det = 0
    for rec in [r for r in DS1 + DS2 if r not in PACED_EXCLUDED]:
        x_raw, fs, ref_samp, ref_sym, _ = load_record("mitdb", str(rec))
        x = resample_signal(x_raw, fs, FS_TARGET)
        keep = np.array([s in BEAT_SYMBOLS for s in ref_sym])
        ref = np.round(ref_samp[keep] * FS_TARGET / fs).astype(np.int64)
        det = pan_tompkins(x, FS_TARGET)
        m_ref = nearest_within(ref, det, tol)
        m_det = nearest_within(det, ref, tol)
        tp_ref += int((m_ref >= 0).sum()); n_ref += len(ref)
        tp_det += int((m_det >= 0).sum()); n_det += len(det)
    se = tp_ref / n_ref
    ppv = tp_det / n_det
    print(f"Sensitivity={se:.4f}  PPV={ppv:.4f}  gate={DETECTOR_GATE}")
    if se < DETECTOR_GATE or ppv < DETECTOR_GATE:
        print("GATE FAILED. Do not build datasets. Log an amendment first.")
        sys.exit(1)
    print("GATE PASSED.")


if __name__ == "__main__":
    main()
''',

    "tests/test_config.py": '''from ecgabs.config import (DS1, DS2, VAL_RECORDS, TRAIN_RECORDS,
                           MITBIH_SYM_TO_CLASS, INCART_SYM_TO_CLASS)

def test_split_sizes_and_disjointness():
    assert len(DS1) == 22 and len(DS2) == 22
    assert set(DS1).isdisjoint(DS2)

def test_threshold_set_inside_ds1_and_train_excludes_it():
    assert set(VAL_RECORDS) <= set(DS1)
    assert set(TRAIN_RECORDS).isdisjoint(VAL_RECORDS)

def test_no_symbol_maps_to_two_classes():
    assert MITBIH_SYM_TO_CLASS["N"] == "N"
    assert INCART_SYM_TO_CLASS["B"] == "N"
    assert "n" not in INCART_SYM_TO_CLASS
    assert "Q" not in MITBIH_SYM_TO_CLASS
''',

    "tests/test_detect.py": '''import numpy as np
from ecgabs.detect import pan_tompkins

def test_detects_synthetic_spikes_within_3_samples():
    fs = 250
    x = np.zeros(10 * fs)
    truth = np.arange(100, len(x) - 100, 200)
    for t in truth:
        n = np.arange(-10, 11)
        x[t + n] += np.exp(-0.5 * (n / 3.0) ** 2)
    det = pan_tompkins(x, fs)
    matched = [np.min(np.abs(det - t)) <= 3 for t in truth]
    assert np.mean(matched) > 0.95
''',

    "tests/test_match.py": '''import numpy as np
from ecgabs.detect import nearest_within

def test_nearest_within_respects_tolerance():
    b = np.array([100, 200, 300])
    a = np.array([102, 150, 299])
    out = nearest_within(a, b, tol=5)
    assert out.tolist() == [0, -1, 2]
'''
}

for path, content in files.items():
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    print(f"Wrote {path} ({len(content)} bytes)")