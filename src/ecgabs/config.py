"""Locked protocol constants. Amendment 2 (2026-11-25) applies.
Any change requires a dated amendment in docs/amendments.md."""

AMENDMENT = 2

FS_TARGET = 250            # Hz, both databases resampled to this
BEAT_HALF = 125            # samples each side of R -> 250-sample window
MATCH_TOL_S = 0.150        # s, ANSI/AAMI EC57 matching window (Amendment 2)
MATCH_TOL_V1_S = 0.075     # s, Amendment 1 window, reported for transparency only
REFRACTORY_S = 0.200       # s, minimum separation between detected peaks
DETECTOR_GATE = 0.99       # sensitivity and PPV gate
DETECTOR = "xqrs"          # Amendment 1; fallback "pan_tompkins" is not in use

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

# --- Amendment 3 / pre-training specification (2026-11-25) ---
N_CLASSES = 4
SEEDS = [0, 1, 2, 3, 4]
EPOCHS = 15               # fixed; no early stopping
BATCH = 256
LR = 1e-3
PRIMARY_COVERAGE = 0.80
SECONDARY_COVERAGES = [0.95, 0.90, 0.85]
ECE_BINS = 15
N_BOOT = 1000
BOOT_SEED = 20261125
MIN_CLASS_BEATS = 30
MIN_CLASS_PATIENTS = 5
