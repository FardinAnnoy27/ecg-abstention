"""Append dated results/support entries and Amendment 6 endpoint clarification
to docs/amendments.md without altering existing pre-registered blocks.
"""
from pathlib import Path

AMEND_FILE = Path("docs/amendments.md")
MARKER = "## Results entry: Amendment 5 evaluation"

ENTRIES = """
## Results entry: Amendment 5 evaluation (recorded 2026-12-14)

- **Evaluated at commit:** 1121fe744cb9d280165f332f5373ec9cded5d067 (clean tree).
- **Pre-registration commit:** 1001cf9. Margin M = 11.224496931008398 (docs/amendment5_margin.json).
- **Pre-registered verdict rule:** M1 helps only if the across-seed 95% interval for Delta lies entirely below zero; hurts only if entirely above zero; otherwise no detectable effect.
- **Primary result (Delta = risk(M1) - risk(M0), INCART, 80% target coverage):**
  - mean = -0.007156; SD = 0.011381; across-seed t-interval = [-0.021287, +0.006975]
  - **Verdict under the pre-registered rule: no detectable effect (interval includes zero).**
- **Per-seed mean Mahalanobis shift, INCART vs VAL:** 60.87, 76.55, 67.82, 69.72, 66.38, all exceeding M = 11.22 (pre-registered Section 4 control passed on every seed).
- **Coverage on INCART at frozen thresholds:**
  - M0: 0.770, 0.849, 0.822, 0.668, 0.810.
  - M1: 0.557, 0.445, 0.475, 0.499, 0.566.
- **Scope note (recorded as an observed limitation, not a new rule):** The primary contrast compares selective risk at frozen thresholds whose realized INCART coverage differs substantially between M0 and M1. The M1 comparison is therefore not a comparison at equal coverage. The pre-registered verdict is reported as obtained; no revised endpoint is inferred from this result.
- **Shift interpretation:** Passing the Section 4 control is a formal result under the pre-registered rule. The margin was estimated from within-MIT-BIH split variation; it does not establish that the INCART shift is representation change rather than acquisition differences (lead, gain, resampling).

## Results entry: multi-class max-softmax temperature flip test (recorded 2026-12-14)

- **Script:** check_temp_flips.py. Pairwise order flips of max-softmax at T = 1 versus T = T_fit, per seed and split.
- **Finding:** Flip rate increases with |log T_fit| (T_fit ranged 0.735 to 1.893 across seeds) and is 3 to 4 times higher among beat pairs with top-2 logit margin below 1.0 than among pairs at or above 1.0 (for example, seed 2 DS2: 0.1152 versus 0.0337).
- **Implication for claims:** Multi-class max-softmax is not strictly order-preserving under temperature scaling. Only the top-2 logit margin is invariant (|AURC_raw - AURC_scaled| = 9.861e-10). Earlier wording describing temperature scaling as an order-preserving control applies only to the top-2 margin and must not be extended to max-softmax.
- **Relation to earlier AURC values:** The maximum multi-class AURC shift under temperature scaling is 4.044e-3 (float64). The flip rates above describe the mechanism; they do not by themselves establish that the flips account for that AURC shift.

## Support entry: Amendment 6 per-class patient counts (recorded 2026-12-14)

- **Source:** check_amendment6_support.py, applied to the split in docs/amendment6_split.json (split_seed = 42, val_frac = 0.25).
- **Rule (Amendment 3):** class is estimable if it has at least 30 beats and at least 5 distinct patients.
- **INCART_TRAIN (24 patients, 124,940 beats):** N 112,811 beats / 24 patients; S 1,898 / 13; V 10,116 / 22; F 115 / 6. All estimable.
- **INCART_VAL (8 patients, 47,553 beats):** N 37,888 / 8; S 34 / 5; V 9,533 / 8; F 98 / 7. All estimable, but S is at the boundary of the rule (34 beats, 5 patients).
- **MIT-BIH DS2 (22 patients, 49,520 beats):** N 44,189 / 22; S 1,824 / 16; V 3,124 / 14; F 383 / 7. All estimable.
- **Status:** Support is confirmed by this check under the Amendment 3 rule. The S estimate in INCART_VAL is marginal and is reported with its patient count.
- **Note:** These counts are recorded from the committed split file. The Amendment 6 text was committed at b219849 before this check was run; the check is a verification, not a change to the locked split.

## Clarification entry: Amendment 6 primary endpoint sign and reference split (recorded 2026-12-14)

- **Endpoint confirmation:** `Delta_rev = R_MIT_DS2(tau_INCART_VAL) - R_INCART_VAL(tau_INCART_VAL)` (Target minus Source; positive values indicate higher selective risk on cross-source MIT-BIH DS2 than on within-source `INCART_VAL`), where `tau_INCART_VAL` is frozen on `INCART_VAL` at 80% target coverage in `float64`.
- **Reference split and bootstrap limitation:** Because INCART is partitioned into `INCART_TRAIN` (24 patients) and `INCART_VAL` (8 patients) with no separate INCART test set, `INCART_VAL` serves both as the frozen-threshold calibration split and the within-source reference split. Within-seed patient-cluster bootstrap on `INCART_VAL` resamples only 8 clusters and is recorded as unstable; the across-seed two-sided Student t-interval (`df = 4`, `t = 2.776445`) across the 5 seeds on this fixed split (`split_seed = 42`) is the primary interval.
- **Validity band note:** The `[0.70, 0.90]` realized-coverage validity band on MIT-BIH DS2 was pre-specified prior to any reverse-direction training or evaluation, with the forward Amendment 5 coverage drift (`0.45–0.57`) in view.
"""


def main():
    existing = AMEND_FILE.read_text(encoding="utf-8")
    if MARKER in existing:
        raise SystemExit("Entries already appended.")
    with open(AMEND_FILE, "a", encoding="utf-8") as f:
        f.write(ENTRIES)
    print("Appended dated entries and Amendment 6 clarification to docs/amendments.md.")


if __name__ == "__main__":
    main()