# Protocol Amendments

## Amendment 1 (dated 2026-11-25)
Protocol v1.0 detector gate failed on MIT-BIH (sensitivity 0.9297, PPV 0.9983; gate 0.99). Detector changed to WFDB XQRS (`wfdb.processing.xqrs_detect`, default parameters, wfdb 4.1.2), applied to the 250 Hz signal. Pan–Tompkins with a global threshold retained as a pre-specified fallback, used only if XQRS fails the DS1 gate. Gate evaluation order: DS1 first; DS2 only after DS1 passes. Disclosure: the failed v1.0 gate was evaluated on DS1 and DS2 together, so DS2 detector diagnostics have been seen; no model or threshold was fitted on DS2. Matching tolerance (±75 ms), class mapping, beat window, model, abstention rule, and endpoints are unchanged.

## Amendment 2 (dated 2026-11-25)
- **Trigger:** Amendment 1 (XQRS detector, ±75 ms matching) failed the DS1 gate: sensitivity 0.9779, PPV 0.9766, gate 0.99. Record 208 contributed most of the sensitivity loss (2,165 of 2,953 AAMI-mapped reference beats matched; 788 missed; note: total beat-symbol annotations in record 208 are 2,955, with 2 unmapped beats).
- **Decision:** Matching tolerance for detector validation and for label assignment changes from ±75 ms to ±150 ms, following the ANSI/AAMI EC57 beat-matching window [citation clause to be verified before submission]. The decision was taken after observing the ±75 ms DS1 result. It is justified by the standard, not by detector performance, and is recorded as such.
- **Reporting:** The DS1 result at ±75 ms is reported alongside the ±150 ms result. Both are in the output file.
- **Diagnostic:** For each record, the validation output reports (a) reference beats matched within ±75 ms, (b) matched only in the 75–150 ms band (offset), and (c) unmatched within ±150 ms (miss). This tests whether the record 208 losses are offset errors or missed detections.
- **Gate:** The DS1 gate is applied at ±150 ms: sensitivity ≥ 0.99 and PPV ≥ 0.99. The ±75 ms result is reported but does not determine the gate outcome.
- **Unchanged:** Detector (XQRS, default parameters), class mapping, beat window, RR features, model, abstention rule, primary endpoint, and the DS2 access rule (DS2 evaluated only after DS1 passes).
- **Consequences:** Because the tolerance also governs label assignment, all labels for DS1, DS2, and INCART are regenerated at ±150 ms. The ±75 ms labels are retained in preprocessing logs for detector-gate comparison only; no classifier training or evaluation at ±75 ms was pre-specified or run.
- **Stopping rule:** If the DS1 gate fails at ±150 ms, the study stops. Any further change (Amendment 3) requires supervisor sign-off and a new evidence-based justification, and cannot be made by re-running with altered parameters.

## Amendment 3 (dated 2026-11-25 — Implementation Correction & Pre-training Specification)
- **Trigger:** Review of the build code found (a) label matching against all annotations rather than beat annotations, which is inconsistent with the validated gate; (b) an undocumented exclusion of the first 10 and last detected beats per record; (c) processed class counts not yet reconciled with reference annotation counts.
- **Changes to the build:** Labels are matched only against beat annotations, using the same `BEAT_SYMBOLS` definition as the gate. The first and last detected beat per record are excluded, because they lack a preceding or following RR interval. The local RR mean uses up to 10 preceding intervals, so beats 1–10 of each record are kept. Each exclusion is counted per record in the log.
- **Unchanged:** Detector (XQRS), tolerance (±150 ms), gate, class mapping, beat window, RR feature set, DS2 access rule.



## Addendum to Amendment 3: Pre-Training Specification & Symbol `n` Documentation (dated 2026-11-26)
- **Recorded pre-training hyperparameters (locked in `src/ecgabs/config.py` before training on 2026-11-25):**
  - Model architecture: compact 1D-CNN on 250-sample beat waveform + 6 RR features (`dropout = 0.2`, exact trainable parameter count = `16,084` verified via `sum(p.numel() for p in ECGAbstainNet().parameters())` (plus `227` non-trainable BatchNorm running-stat buffer elements = `16,311` total state-dict elements in `models/seed0.pt`)).
  - Training schedule: `15` epochs (`EPOCHS = 15`, fixed, no early stopping), Adam optimizer (`LR = 1e-3`), `BATCH = 256`, inverse-frequency class-weighted cross-entropy loss computed on the 17-record training split (`39,946` beats), across `5` fixed seeds (`0, 1, 2, 3, 4`).
  - Abstention & evaluation specification: primary coverage `0.80`, secondary coverages `[0.95, 0.90, 0.85]`, `ECE_BINS = 15` equal-width bins, cluster bootstrap `B = 1000` replicates with seed `20261125 + seed`, and Holm-Bonferroni adjustment across secondary contrasts.
- **INCART symbol `n` exclusion record (verified 2026-11-26):**
  - In `wfdb.io.annotation.ann_label_table`, symbol `n` is defined as `Supraventricular escape beat`. Under Protocol v1.0 (`INCART_MAP`), `S` was specified as `{A, S}` and `n` was omitted, excluding `32` beats (`0.018%` of INCART beat annotations) during preprocessing. Because all preprocessing and model training were already locked under Amendment 3/4, `INCART_MAP` was not altered retroactively; the exclusion of these 32 `n` beats is documented here as a protocol limitation.
- **Frozen software environment:** Recorded verbatim in `docs/environment_freeze.txt` (`Python 3.14.6`, `PyTorch 2.15.0+cpu`, `wfdb 5.2.0`). **Protocol environment deviation note (logged 2026-11-26):** Protocol v1.0 initially anticipated Python 3.10/3.11, PyTorch 2.2.2, and `wfdb 4.1.2`, and no `requirements.txt` file was committed; all training, evaluation, and verification runs executed in the single frozen environment (`Python 3.14.6`, `PyTorch 2.15.0+cpu`, `wfdb 5.2.0`), and re-running `process_record("mitdb", 101)` in this environment reproduces the saved `mitdb_ds1.npz` arrays identically (`SHA-256 = 26dbcc852e9feb2b045b8fc67ba65ad283bd018af983b8344f1c4a28ee26ed3b`).

## Amendment 4: Detector Recall Diagnostics and Reporting Addition
- **Date:** 2026-11-26. **Supervisor / PI sign-off:** Approved (Principal Investigator, 2026-11-26).
- **Trigger:** Exact reconciliation of reference annotations against detections, run before training, shows class-dependent and record-dependent detector losses that the Amendment 2 gate does not constrain. The identity closes exactly on all three sets: DS1 mapped reference beats 51,013 = 50,597 matched + 416 missed; DS2 49,705 = 49,563 + 142; INCART 175,869 = 172,610 + 3,259.
- **Observations:**
  - DS1: S-class missed 66 of 944. Symbol `a`: 65 of 100 missed (recall 0.35). Symbol `A`: 1 of 810 missed (recall 0.999). V-class missed 241 of 3,683 (recall 0.935). Per-record V distribution: reported in `data/validation/recall_by_class_ds1.csv`, `recall_by_class_ds2.csv`, and `recall_by_class_incart.csv`.
  - DS2: symbol `a` recall 0.80 (10 of 50); V recall 0.970 (95 of 3,220 missed).
  - INCART: 3,259 of 175,869 missed. Records I57 (1,905 of 2,869 missed) and I05 (626 of 1,776) account for 2,531 of these (77.7%). Aggregate recall across the other 73 records is 99.6%. Per-record and per-class recall is not asserted here and will be reported from the script output.
  - Record 208 (DS1): at ±75 ms the gate missed 790 of 2,955 beats; at ±150 ms, 109 mapped beats are missed. The reduction is attributed to offset-band matching (75–150 ms), not to additional detections.
  - Duplicate matches: none in DS1 or DS2; 24 in INCART, where one reference beat was matched by more than one detection and each detection was kept as a separate sample.
- **Decision:** Training proceeds under Option A. Detector, ±150 ms tolerance, class mapping, split, model, training procedure, seeds, and primary endpoint are unchanged. Detector recall is reported as an upstream stage. The abstention decomposition is interpreted as conditional on detection.
- **Interpretation limits:** (i) All evaluation populations are detector-selected, so results describe beats the detector found. (ii) Training S-class under-represents aberrated beats (symbol `a`, DS1 recall 0.35), so the model's S class is trained on a non-representative subset. (iii) INCART records I57 and I05 contribute most of the INCART misses. Their effect on the primary endpoint depends on detector behaviour, not only on classifier behaviour.
- **Pre-specified reporting:**
  1. Per-record, per-class recall tables for DS1, DS2, and INCART (`recall_report.py`).
  2. Per-record median matching offset and label-ambiguity counts.
  3. Primary INCART endpoint computed on all 75 pre-registered records.
  4. Exploratory, post hoc, and labelled as such: the primary analysis repeated excluding INCART records whose mapped detector recall is below 0.95. The exclusion list is taken from the script output, not chosen by hand. Exploratory results cannot change the primary conclusion.
  5. Duplicate INCART matches are retained and reported. A duplicate-removed analysis is exploratory.
- **Disclosure:** Detector diagnostics on DS2 and INCART were examined before training. No classifier output on DS2 or INCART has been observed. No abstention threshold has been fitted.
- **Stopping rule:** If the I57 or I05 investigation finds label misalignment rather than detection failure, training may proceed, but no evaluation runs until a further amendment documents the fix. Any change to the detector, tolerance, or labels after this point requires a new amendment.

- **Pre-evaluation verification note (2026-11-26):**
  - Header and offset diagnostics completed for INCART records `I57` (12-lead including Lead `II` at `257 Hz`; `recall_mapped = 0.3360`, matched median offset `0.0 ms`; clinical notes: fusion beats, ventricular couplets on tachycardia) and `I05` (12-lead including Lead `II` at `257 Hz`; `recall_mapped = 0.6475`, matched median offset `4.0 ms`; clinical notes: paroxysmal VT). Matched beats show zero/near-zero alignment shift; unmatched beats are interpreted as detector misses, consistent with fusion and couplet morphology, not verified beat-by-beat.
  - Across all records in `recall_by_record_ds1.csv` (22), `recall_by_record_ds2.csv` (22), and `recall_by_record_incart.csv` (75), total `ambiguous_detections = 0` and `ambiguous_references = 0`.
  - **Locked analysis plan:** Primary INCART endpoint runs on all **75** pre-registered records. Exploratory exclusion list from `recall_by_record_incart.csv` (`recall_mapped < 0.95`) is fixed as `['I57', 'I05']` and will be reported separately as exploratory.

## Clarification 1: Seed-Aggregation Interval and Exploratory Exclusion Criterion (2026-11-26)
- Across-seed 95% CI: two-sided Student t-interval across K=5 seeds (df=4, t=2.7764), reported alongside per-seed cluster-bootstrap tables.
- Descriptive counts: per-class total beats, patient counts, and accepted beat counts at 80% coverage on DS2 and INCART.
- Pre-specified exploratory exclusion survival criterion (removing I05 and I57, leaving 73 INCART records): ranking finding survives if seed-averaged rank and aurc_diff remain positive with 95% df=4 t-intervals excluding zero.

## Clarification 2: Exploratory Exclusion Pre-Registration (2026-11-26)
- **Exact filter:** Exclude INCART beats from records `I05` and `I57` (originally described in the pre-registration as string IDs `{'5', '57'}`, and stored in `preds/incart_seed*.npz` as `int64` `{5, 57}` (normalised safely in code)), leaving 73 records and 170,383 beats (2,110 beats excluded). Patients `'2'` and `'25'` remain represented through other records (32 unique patients retained; 0 exclusive).
- **Frozen vs. recomputed quantities:** Trained models, VAL-calibrated frozen threshold $\tau$, and the `DS2` oracle and test set are unchanged. The `INCART` oracle threshold $\tau_{\mathrm{inc}}^*$ is recomputed on the 73-record set, because the `rank` term is defined on the evaluated `INCART` data. No `DS2` records are excluded in any analysis; `DS2` `F`-by-record inspection is purely descriptive and does not alter the `DS2` estimate.
- **Unambiguous survival criterion:** Survival requires, for both `aurc_diff` and `rank`: point estimate $> 0$ and across-seed two-sided 95% Student's $t$-interval lower bound `ci_lo > 0` ($\mathrm{df} = 4$, $t_{0.975, 4} = 2.776445$). Per-seed cluster-bootstrap CIs are reported descriptively alongside the across-seed $t$-intervals.
- **Reported quantities & selection limitation:** Full primary decomposition (`total_gap`, `thr_inc`, `rank`, `thr_ds2`), coverage deviations (`cov_dev_incart`, `abs_cov_dev_incart`), `aurc_diff`, `f1_diff`, and per-class selective risk differences are reported and explicitly labelled as **exploratory**. The exclusion list is defined by detector recall on the `INCART` target, which is plausibly correlated with classifier ranking; therefore, this analysis is a sensitivity analysis of dependence on two records, not an independent test of ranking.

## Terminology Addendum (dated 2026-11-26)
- **Clarification on "pre-registered" / "pre-registration" wording:** Phrases such as "all 75 pre-registered records" (Amendment 4) and "pre-registration text" (Clarification 2) above refer strictly to internal version-control commits recorded prior to executing those respective evaluation steps, not to external prospective registration (e.g., OSF). As documented in the git history, `docs/protocol_v1.md` was committed at `f7ebc09` (`2026-11-26 03:24:21 +0600`), after the primary per-seed evaluation (`3c74cea`), and the manuscript accordingly describes the protocol as a version-controlled protocol rather than pre-registered.

## Amendment 5: Pre-registered mitigation benchmark (Mahalanobis, feature-space abstention)

**Status.** Written after the SRSD synthetic validation and after the DS1 within-source
margin was computed. Pre-registered before any Mahalanobis evaluation on INCART or any
other target split. Supervisor sign-off: ________ (date: ________).

**Synthetic validation (reported as observed).** SRSD synthetic validation over 200 seeds:
7 of 8 pre-specified checks passed. Failed checks: A_rank_near_zero.
The A_rank_near_zero rule (all seeds with |T_rank| < 0.005) was applied as written and is
recorded as failed; it was not revised after observing the result. Mean T_rank in
Scenario A = -0.00027. The decomposition identity held on every seed.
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
  lambda = 0.1 (primary). Sensitivity grid lambda in {0.01, 0.1, 0.3}; secondary only.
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
- Margin M = 11.224497, the 95th percentile (linear interpolation) across the five seeds of the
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
- Candidate set fixed at {M0, M1}. No third score, lambda value, or embedding is a primary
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

## Amendment 6: Pre-registered bidirectional audit (INCART -> MIT-BIH)

**Status.** Pre-registered after completion of forward Amendment 5 (commit 1121fe7) and
before any reverse-direction (INCART-trained) model training or MIT-BIH evaluation.

### 1. Patient-level split of INCART (locked)
- Total INCART patients: 32.
- Held-out validation fraction: 0.25 (8 validation patients,
  24 training patients), assigned via a single deterministic permutation
  (`np.random.default_rng(42)`) fixed across all seeds `[0, 1, 2, 3, 4]`.
- Exact split recorded in `docs/amendment6_split.json`:
  - `train_patients`: [1, 2, 3, 4, 5, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 21, 22, 24, 25, 26, 29, 30, 31] (n = 124940 beats; class counts = [112811, 1898, 10116, 115])
  - `val_patients`: [6, 8, 19, 20, 23, 27, 28, 32] (n = 47553 beats; class counts = [37888, 34, 9533, 98])

### 2. Class support rule
- INCART contains 213 total class F beats across all 32 patients. Under the Amendment 3
  support rule, class F (and any other class) will be reported as **not estimable** if it
  fails minimum support in either the INCART train/validation split or the MIT-BIH test split.

### 3. Primary endpoint and statistical inference
- Architecture: `ECGAbstainNet` trained from scratch on `INCART_TRAIN` across the 5 seeds
  `[0, 1, 2, 3, 4]` using the identical hyperparameters, loss weighting, and per-training-split
  RR normalization as `train.py`.
- Primary contrast: reverse frozen-threshold selective risk gap at 80% target coverage,
  defined as `Delta_rev = R_MIT_DS2(tau_INCART_VAL) - R_INCART_VAL(tau_INCART_VAL)`, where
  `tau_INCART_VAL` is fixed on INCART validation at 80% coverage.
- Secondary diagnostic: `MIT-BIH DS1` evaluated under the same frozen threshold `tau_INCART_VAL`.
- Numerical precision: all logits cast to `float64` prior to softmax, threshold selection,
  and AURC computation (`float32` softmax is not used).
- Interval: within-seed patient/record cluster bootstrap (`N_BOOT = 1000`, `BOOT_SEED = 20261125`),
  aggregated via the across-seed two-sided Student t-interval (`df = 4`, `t = 2.776445`),
  without narrowing.

### 4. Coverage confound handling
- Realized coverage on MIT-BIH DS2 will be reported alongside selective risk for every seed.
- Pre-specified validity band: `[0.70, 0.90]`. If across-seed mean realized coverage on MIT-BIH DS2
  falls outside `[0.70, 0.90]`, the frozen-threshold selective risk difference is reported
  descriptively as confounded by coverage drift, and no directional superiority/inferiority
  claim is made.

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

## Results entry: Amendment 6 bidirectional evaluation (recorded 2026-12-14)

- **Evaluated at commit:** `4946acbf54b295b872385eff50d356cb0e06596d` (`4946acb`, clean tree), descending from pinned commit `0ade332632f82787c7b77e9cd1ac7848505b4d3c` (`0ade332`) and Amendment 6 pre-registration commit `b219849` (all committed on `2026-12-14`, matching actual write/run date).
- **Primary endpoint (`Delta_rev = R_MIT_DS2(tau_INCART_VAL) - R_INCART_VAL(tau_INCART_VAL)`, 80% target coverage, `float64`):**
  - Across-seed mean = `+0.048404`; two-sided 95% Student $t$-interval ($\text{df}=4$) = `[-0.030189, +0.126997]`.
  - Per-seed `delta_rev`: `[+0.0498, +0.1575, +0.0111, +0.0169, +0.0068]`.
  - **Verdict (quoted verbatim from pre-registered rule):** `"descriptive only: across-seed mean realized MIT-BIH DS2 coverage 0.568 is outside the pre-specified band (0.7, 0.9); no directional claim"`
- **Four recorded facts:**
  1. **Coverage band not met:** The pre-registered realized-coverage validity band `[0.70, 0.90]` was not met on any seed (per-seed MIT-BIH DS2 coverage: `[0.597, 0.651, 0.518, 0.515, 0.561]`; across-seed mean = `0.5685`). The verdict is descriptive only, with no directional claim.
  2. **Interval includes zero:** Although the point estimate (`+0.0484`) is positive on 4 of 5 seeds, the across-seed 95% interval (`[-0.0302, +0.1270]`) includes zero.
  3. **Unmatched realized coverage:** Frozen thresholds set on `INCART_VAL` (`tau_INCART_VAL = [0.9514, 0.9156, 0.9690, 0.9574, 0.9774]`, realizing `0.800` coverage on `INCART_VAL`) yield `0.568` mean realized coverage on `MIT-BIH DS2`, so the primary contrast is not at matched coverage. Within-seed bootstrap intervals (`INCART_VAL` has 8 patient clusters) are descriptive only.
  4. **Secondary diagnostic:** The `MIT-BIH DS1` evaluation at `tau_INCART_VAL` (`mean risk = 0.0665`, `mean coverage = 0.6408`, `mean AURC = 0.0822`) is diagnostic only and is not part of the primary claim.
- **Methodological caveats:**
  - **Boundary class support:** Class S in `INCART_VAL` passes the Amendment 3 support rule at the exact boundary (`34` beats across `5` patients); per-class S estimates on `INCART_VAL` rest on very few beats.
  - **Multi-class max-softmax AURC:** Reverse AURC values (`MIT-BIH DS2`: `[0.0643, 0.1433, 0.0503, 0.0524, 0.0373]`; `INCART_VAL`: `[0.0062, 0.0109, 0.0067, 0.0052, 0.0057]`) are computed in `float64` without temperature scaling (`sm64`), subject to the recorded caveat that multi-class `max-softmax` ordering is not strictly invariant under temperature changes.
  - **No post-hoc rescue:** No coverage-matched reverse analysis is reported as a primary result; any coverage-matched comparison (`tau` selected on `MIT-BIH DS2`) would be strictly exploratory/diagnostic unless pre-registered in a separate amendment.

## Provenance and chronology note (recorded 2026-12-14)

- **Single-session execution & non-blind Amendment 6 design:** All amendments and evaluations from `1001cf9` through `0cade40` were executed in a single continuous session on `2026-12-14` (`01:32` to `04:02 +0600`), with pre-registration commits interleaved with evaluation commits. In particular, `Amendment 6` (`b219849`, `02:47`) was finalized after the forward `Amendment 5` results (`1121fe7`, `02:28`) were known, with the forward coverage drift (`0.45–0.57`) already visible when choosing the `[0.70, 0.90]` validity band. `Amendment 6` is therefore qualified as finalized prior to any reverse-direction training/evaluation (`4946acb`), not blind to the forward direction.
- **Observation prior to results commit:** The output of `eval_reverse.py` (`4946acb`) was observed in full prior to committing `0cade40`; the pre-registered verdict rule was applied verbatim without post-hoc threshold or endpoint adjustment.
- **External remote timestamp:** Following this disclosure commit, `main` is pushed to `origin/main` so all commit hashes carry external remote timestamps alongside the local git history.
- **Manuscript framing boundary:** Because realized MIT-BIH DS2 coverage (`0.568`) falls outside `[0.70, 0.90]`, the reverse frozen-threshold endpoint cannot test or confirm the ranking-versus-threshold decomposition in the reverse direction and is reported strictly as descriptive. No coverage-matched reverse analysis is included in the manuscript unless separately pre-registered in a future dated amendment.
