"""Append Amendment 6 (Bidirectional Audit: INCART -> MIT-BIH) to docs/amendments.md
and record its SHA-256 and deterministic INCART patient split.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
from ecgabs.config import N_CLASSES, SEEDS, PRIMARY_COVERAGE, BOOT_SEED, N_BOOT

AMEND_ID = 6
AMEND_FILE = Path("docs/amendments.md")
HASH_FILE = Path("docs/amendment6.sha256")
SPLIT_FILE = Path("docs/amendment6_split.json")
AMEND5_RES = Path("results/amendment5/primary_result.json")
PROC = Path("data/processed")
MARKER = f"## Amendment {AMEND_ID}:"
SPLIT_SEED = 42
VAL_FRAC = 0.25


def make_incart_split():
    di = np.load(PROC / "incart.npz")
    pats = np.unique(di["pat"])
    rng = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(pats)
    n_val = int(round(len(pats) * VAL_FRAC))
    val_pats = sorted(perm[:n_val].tolist())
    train_pats = sorted(perm[n_val:].tolist())
    assert set(train_pats).isdisjoint(set(val_pats))

    is_tr = np.isin(di["pat"], train_pats)
    is_va = np.isin(di["pat"], val_pats)
    tr_counts = np.bincount(di["y"][is_tr], minlength=N_CLASSES).tolist()
    va_counts = np.bincount(di["y"][is_va], minlength=N_CLASSES).tolist()
    return {
        "split_seed": SPLIT_SEED,
        "val_frac": VAL_FRAC,
        "n_total_patients": int(len(pats)),
        "train_patients": train_pats,
        "val_patients": val_pats,
        "n_train_beats": int(is_tr.sum()),
        "n_val_beats": int(is_va.sum()),
        "train_class_counts": tr_counts,
        "val_class_counts": va_counts,
    }


def build_text(split_info):
    return f"""
## Amendment 6: Pre-registered bidirectional audit (INCART -> MIT-BIH)

**Status.** Pre-registered after completion of forward Amendment 5 (commit 1121fe7) and
before any reverse-direction (INCART-trained) model training or MIT-BIH evaluation.

### 1. Patient-level split of INCART (locked)
- Total INCART patients: {split_info['n_total_patients']}.
- Held-out validation fraction: {split_info['val_frac']:.2f} ({len(split_info['val_patients'])} validation patients,
  {len(split_info['train_patients'])} training patients), assigned via a single deterministic permutation
  (`np.random.default_rng({split_info['split_seed']})`) fixed across all seeds `{list(SEEDS)}`.
- Exact split recorded in `docs/amendment6_split.json`:
  - `train_patients`: {split_info['train_patients']} (n = {split_info['n_train_beats']} beats; class counts = {split_info['train_class_counts']})
  - `val_patients`: {split_info['val_patients']} (n = {split_info['n_val_beats']} beats; class counts = {split_info['val_class_counts']})

### 2. Class support rule
- INCART contains 213 total class F beats across all 32 patients. Under the Amendment 3
  support rule, class F (and any other class) will be reported as **not estimable** if it
  fails minimum support in either the INCART train/validation split or the MIT-BIH test split.

### 3. Primary endpoint and statistical inference
- Architecture: `ECGAbstainNet` trained from scratch on `INCART_TRAIN` across the 5 seeds
  `{list(SEEDS)}` using the identical hyperparameters, loss weighting, and per-training-split
  RR normalization as `train.py`.
- Primary contrast: reverse frozen-threshold selective risk gap at {int(PRIMARY_COVERAGE*100)}% target coverage,
  defined as `Delta_rev = R_MIT_DS2(tau_INCART_VAL) - R_INCART_VAL(tau_INCART_VAL)`, where
  `tau_INCART_VAL` is fixed on INCART validation at {int(PRIMARY_COVERAGE*100)}% coverage.
- Secondary diagnostic: `MIT-BIH DS1` evaluated under the same frozen threshold `tau_INCART_VAL`.
- Numerical precision: all logits cast to `float64` prior to softmax, threshold selection,
  and AURC computation (`float32` softmax is not used).
- Interval: within-seed patient/record cluster bootstrap (`N_BOOT = {N_BOOT}`, `BOOT_SEED = {BOOT_SEED}`),
  aggregated via the across-seed two-sided Student t-interval (`df = 4`, `t = 2.776445`),
  without narrowing.

### 4. Coverage confound handling
- Realized coverage on MIT-BIH DS2 will be reported alongside selective risk for every seed.
- Pre-specified validity band: `[0.70, 0.90]`. If across-seed mean realized coverage on MIT-BIH DS2
  falls outside `[0.70, 0.90]`, the frozen-threshold selective risk difference is reported
  descriptively as confounded by coverage drift, and no directional superiority/inferiority
  claim is made.
"""


def main():
    if not AMEND5_RES.exists():
        raise SystemExit("Missing results/amendment5/primary_result.json.")
    existing = AMEND_FILE.read_text(encoding="utf-8") if AMEND_FILE.exists() else ""
    if MARKER in existing:
        raise SystemExit(f"Amendment {AMEND_ID} already recorded.")
    split_info = make_incart_split()
    SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_FILE.write_text(json.dumps(split_info, indent=2), encoding="utf-8")

    text = build_text(split_info)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    with open(AMEND_FILE, "a", encoding="utf-8") as f:
        f.write(text)
    HASH_FILE.write_text(f"{digest}  amendment{AMEND_ID}\n", encoding="utf-8")
    print(f"Amendment {AMEND_ID} appended. SHA-256: {digest}")
    print(f"INCART split: {len(split_info['train_patients'])} train pats ({split_info['n_train_beats']} beats), "
          f"{len(split_info['val_patients'])} val pats ({split_info['n_val_beats']} beats)")


if __name__ == "__main__":
    main()