"""R-peak detection. Amendment 1 (2026-11-25): primary detector is WFDB XQRS.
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
