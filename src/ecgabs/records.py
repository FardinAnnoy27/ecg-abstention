"""Deterministic WFDB loading. Reads one lead only to limit RAM."""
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
    m = re.search(r"[Pp]atient\D*(\d+)", text)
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
