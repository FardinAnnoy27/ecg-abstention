"""Append Amendment 5 to docs/amendments.md and record its SHA-256.

Preconditions (checked):
  - results/srsd_synthetic/summary.json exists and records the synthetic outcome.
  - docs/amendment5_margin.json exists (produced by the DS1 margin script).
Run once. Commit docs/amendments.md and docs/amendment5.sha256 BEFORE any
Mahalanobis evaluation on INCART or any other target split.
"""
import hashlib
import json
from pathlib import Path

AMEND_ID = 5
AMEND_FILE = Path("docs/amendments.md")
HASH_FILE = Path("docs/amendment5.sha256")
MARGIN_FILE = Path("docs/amendment5_margin.json")
SYNTH_FILE = Path("results/srsd_synthetic/summary.json")
MARKER = f"## Amendment {AMEND_ID} "


def load_preconditions():
    if not SYNTH_FILE.exists():
        raise SystemExit("Missing synthetic summary. Run tests/validate_srsd_synthetic.py first.")
    if not MARGIN_FILE.exists():
        raise SystemExit("Missing margin file. Run the DS1 margin script first; M must be fixed before this step.")
    synth = json.loads(SYNTH_FILE.read_text(encoding="utf-8"))
    margin = json.loads(MARGIN_FILE.read_text(encoding="utf-8"))
    return synth, margin


def build_text(synth, margin):
    checks = synth["checks"]
    n_pass = sum(bool(v) for v in checks.values())
    n_total = len(checks)
    failed = sorted(k for k, v in checks.items() if not v)
    M = margin["M"]
    return f"""
## Amendment 5: Pre-registered mitigation benchmark (Mahalanobis, feature-space abstention)

**Status.** Written after the SRSD synthetic validation and after the DS1 within-source
margin was computed. Pre-registered before any Mahalanobis evaluation on INCART or any
other target split. Supervisor sign-off: ________ (date: ________).

**Synthetic validation (reported as observed).** SRSD synthetic validation over 200 seeds:
{n_pass} of {n_total} pre-specified checks passed. Failed checks: {', '.join(failed) if failed else 'none'}.
The A_rank_near_zero rule (all seeds with |T_rank| < 0.005) was applied as written and is
recorded as failed; it was not revised after observing the result. Mean T_rank in
Scenario A = {synth['A']['mean_T_rank']:.5f}. The decomposition identity held on every seed.
Scenario B threshold term is zero by construction (marginals matched by quantile mapping);
Scenario B therefore tests that SRSD assigns no threshold effect when marginals are equal,
not that it detects threshold failures in real data.

### 1. Hypotheses
- H5.1 (primary): class-conditional Mahalanobis abstention on the joint embedding (F2)
  reduces deployable selective risk at 80% coverage on INCART relative to max softmax (M0),
  with thresholds fixed on source validation.
- H5.2: any reduction in H5.1 is attributable to lower ranking degradation (T_rank),
  measured by SRSD, rather than to threshold placement.
- H5.3 (control): the INCART Mahalanobis-score shift exceeds the within-source margin M
  defined in Section 4; otherwise the shift is reported as possibly confounded by
  preprocessing or acquisition.

### 2. Scores (locked)
- Primary embedding F2: CNN trunk output (64-d) concatenated with RR branch output (16-d),
  immediately before the head. Dimension 80 for ECGAbstainNet.
- Secondary embedding F1: CNN trunk output only (64-d).
- Class means mu_k and shared covariance Sigma_hat are fitted on TRAIN_RECORDS only.
- Shrinkage: Sigma_lambda = (1 - lambda) Sigma_hat + lambda (tr(Sigma_hat)/d) I, with
  lambda = 0.1 (primary). Sensitivity grid lambda in {{0.01, 0.1, 0.3}}; secondary only.
- Score: s_M(x) = - min_k (f(x) - mu_k)^T Sigma_lambda^(-1) (f(x) - mu_k). Higher means
  more typical, matching the max-softmax convention.
- Architecture note: ECGResNet (14, 24 channels) has F2 dimension 40, not 80. Any ResNet
  Mahalanobis result is reported with this dimension difference stated.

### 3. Rare classes
- S (684 training beats) and F (394 training beats) are retained in the class-mean fit with
  equal weight.
- Sensitivity: refit with S and F excluded from the mean fit. Secondary; cannot change the
  primary result.

### 4. Within-source margin (acquisition confound control)
- Margin M = {M:.6f}, the 95th percentile (linear interpolation) across the five seeds of the
  absolute difference in mean Mahalanobis score between DS1 TRAIN and DS1 VAL embeddings.
  Computed by the margin script on existing checkpoints; output recorded in
  docs/amendment5_margin.json (committed alongside this amendment).
- Acceptance: the INCART shift in mean Mahalanobis score is treated as genuine representation
  shift only if it exceeds M. Otherwise it is reported as possibly confounded by preprocessing
  or acquisition differences (lead, sampling rate, amplitude).
- The margin is estimated from MIT-BIH only and may not transfer to INCART. This is stated as
  a limitation.

### 5. Baselines (deployable)
- M0: max softmax, threshold tau_s(0.80) from source validation.
- M1: Mahalanobis score, threshold tau_M(0.80) from source validation.
- Oracle thresholds from SRSD are diagnostic only and never used to choose a threshold.

### 6. Primary endpoint and comparison rule
- Delta = deployable selective risk at 80% coverage on INCART under M1 minus M0.
- Interval: record-level cluster bootstrap on INCART (patient clusters, 1000 replicates per
  seed), then the across-seed two-sided Student t-interval (df = 4, t = 2.776445).
- M1 helps only if the across-seed interval lies entirely below zero. M1 hurts only if it lies
  entirely above zero. Any other outcome is reported as no detectable effect.

### 7. Stopping rule
- Candidate set fixed at {{M0, M1}}. No third score, lambda value, or embedding is a primary
  result on INCART.
- Secondary analyses (F1 versus F2, lambda grid, S and F exclusion) are exploratory and
  cannot alter the primary conclusion.
- The result is reported regardless of direction, with equal prominence.

### 8. Scope limits
- Class F on INCART has 213 beats; the support rule of Amendment 3 applies unchanged, and an
  unestimable class is reported as not estimable.
- The ResNet comparison differs from ECGAbstainNet in depth, channel width, and downsampling
  (strided convolution versus max pooling). Reported as a confound, not as an effect of
  residual connections.
"""


def main():
    if MARKER in (AMEND_FILE.read_text(encoding="utf-8") if AMEND_FILE.exists() else ""):
        raise SystemExit(f"Amendment {AMEND_ID} already recorded. Use Amendment 6 for any change.")
    synth, margin = load_preconditions()
    text = build_text(synth, margin)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    AMEND_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(AMEND_FILE, "a", encoding="utf-8") as f:
        f.write(text)
    HASH_FILE.write_text(f"{digest}  amendment{AMEND_ID}\n", encoding="utf-8")
    print(f"Amendment {AMEND_ID} appended. SHA-256 of text block: {digest}")
    print("Commit docs/amendments.md, docs/amendment5.sha256, docs/amendment5_margin.json now.")


if __name__ == "__main__":
    main()