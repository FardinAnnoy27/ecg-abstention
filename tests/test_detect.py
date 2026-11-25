from pathlib import Path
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
