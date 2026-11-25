# Pre-Registered Study Protocol v1.0 (Locked Before Analysis)

## 1. Objectives and Hypotheses
We evaluate selective classification (abstention) under cross-device distribution shift by training a 1D-CNN + RR-feature classifier on MIT-BIH Arrhythmia Database (DS1) and evaluating on same-device MIT-BIH (DS2) and cross-device St. Petersburg INCART (12-lead Holter, Lead II).

- **H1 (Cross-device degradation):** Overall selective risk at 80% target coverage is higher on cross-device INCART than on same-device DS2 (`total_gap = R_INC(tau) - R_DS2(tau) > 0`), and area under the risk-coverage curve (`AURC`) and macro-F1 degrade on INCART.
- **H2 (Threshold vs. ranking decomposition):** The cross-device selective-risk gap decomposes into an INCART threshold-shift term (`thr_inc = R_INC(tau) - R_INC(tau_INC*)`), a ranking term (`rank = R_INC(tau_INC*) - R_DS2(tau_DS2*)`), and a DS2 threshold-control term (`thr_ds2 = R_DS2(tau_DS2*) - R_DS2(tau)`).
- **H3 (Threshold mechanism hypothesis):** If cross-device degradation is primarily driven by confidence threshold miscalibration, `thr_inc` accounts for the majority of `total_gap` (`frac_threshold > 0.5`).
- **H4 (Realised coverage shift):** Freezing the validation-calibrated threshold `tau` on cross-device INCART causes realised coverage to deviate from the nominal 80% target (`cov_dev_incart != 0`).

## 2. Primary and Secondary Endpoints
- **Primary endpoint:** Cross-device selective-risk gap `total_gap` and its exact decomposition (`thr_inc`, `rank`, `thr_ds2`) at nominal 80% coverage (`PRIMARY_COVERAGE = 0.80`), calibrated once on the DS1 validation split (`VAL_RECORDS = [101, 114, 122, 207, 220]`).
- **Secondary endpoints:** Selective risk at secondary coverages (`0.95, 0.90, 0.85`), `AURC` difference (`aurc_diff`), macro-F1 difference (`f1_diff`), realised INCART coverage deviation (`cov_dev_incart`, `abs_cov_dev_incart`), per-class selective risk (reported only when `>= 30` beats and `>= 5` patients/records), expected calibration error (`ECE`, 15 equal-width bins), and Brier score before and after temperature scaling.

## 3. Statistical Support Rule and Uncertainty Quantification
- **Within-seed uncertainty:** Two-sided 95% cluster-bootstrap confidence intervals (`B = 1000` replicates, `BOOT_SEED = 20261125 + seed`), resampling by patient on INCART (32 clusters) and by record on DS2 (22 clusters), with one-sided p-values and Holm adjustment across secondary contrasts.
- **Across-seed aggregation (Clarification 1):** Two-sided 95% Student t-intervals across `K = 5` fixed seeds (`0..4`, `df = 4`, `t = 2.776445`). A directional hypothesis is supported only when the across-seed point estimate is in the hypothesized direction and its 95% t-interval excludes zero.

## 4. Datasets and Initial v1.0 Pipeline Specification
- **Datasets:** MIT-BIH DS1 (22 records) and DS2 (22 records) per de Chazal et al. (2004), excluding paced records `{102, 104, 107, 217}`; St. Petersburg INCART (75 records from 32 patients), resampled to 250 Hz.
- **Class mapping (v1.0):** MIT-BIH: `N={N,L,R,e,j}`, `S={A,a,J,S}`, `V={V,E}`, `F={F}`; INCART: `N={N,R,B,j}`, `S={A,S}`, `V={V}`, `F={F}`. Non-mapped symbols (including INCART `n`) excluded.
- **Initial detector gate (v1.0):** Simplified Pan-Tompkins detector with +/-75 ms matching tolerance, requiring sensitivity >= 0.99 and PPV >= 0.99 on DS1 before evaluating DS2.
