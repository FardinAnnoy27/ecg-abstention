"""Synthetic validation of Selective Risk Shift Decomposition (SRSD)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from scipy.stats import spearmanr

N_PER_DOMAIN = 50_000
N_SEEDS = 200
PI_POS = 0.2
MU0, MU1 = -1.0, 1.0
COVERAGE = 0.80
ALPHA_GRID = (1.0, 0.8, 0.6, 0.4)
SHIFT_B = 1.5
N_MC_REF = 10_000_000
MC_BLOCK = 1_000_000

A_RANK_TOL = 0.005
A_THR_MIN = 0.02
B_THR_TOL = 0.01
B_RANK_MIN = 0.02
B_SPEARMAN_MIN = 0.95
C_IDENT_TOL = 1e-10
C_TERM_MIN = 0.01
C_TERM_FRAC = 0.90
C_AGREE_MIN = 0.95
PASS_FRAC = 0.95

RESULTS = Path("results/srsd_synthetic")


def draw_latent(rng: np.random.Generator, n: int):
    y = (rng.random(n) < PI_POS).astype(np.int8)
    z = rng.normal(loc=np.where(y == 1, MU1, MU0), scale=1.0)
    err = ((z > 0).astype(np.int8) != y).astype(np.int8)
    return z, err


def source_scores(z: np.ndarray) -> np.ndarray:
    return expit(np.abs(z))


def shifted_scores(z: np.ndarray, b: float) -> np.ndarray:
    return expit(np.abs(z) + b)


def noisy_confidence(z: np.ndarray, alpha: float, rng: np.random.Generator) -> np.ndarray:
    eps = rng.normal(size=z.shape)
    return alpha * np.abs(z) + np.sqrt(1.0 - alpha ** 2) * eps


def quantile_match(values: np.ndarray, reference_sorted: np.ndarray) -> np.ndarray:
    ranks = np.argsort(np.argsort(values, kind="stable"), kind="stable")
    u = (ranks + 0.5) / values.size
    idx = np.clip((u * reference_sorted.size).astype(int), 0, reference_sorted.size - 1)
    return reference_sorted[idx]


def _quantile_tau(score: np.ndarray, coverage: float) -> float:
    n = score.size
    k = int(np.ceil(coverage * n))
    tau = float(np.partition(score, n - k)[n - k])
    if int(np.sum(score == tau)) != 1:
        raise AssertionError("tie at threshold; tie-free draw required")
    return tau


def _risk(score, err, tau):
    acc = score >= tau
    if not acc.any():
        raise AssertionError("empty accepted set")
    return float(err[acc].mean())


def srsd_terms(s_S, e_S, s_T, e_T, c=COVERAGE):
    tau_s = _quantile_tau(s_S, c)
    tau_T = _quantile_tau(s_T, c)
    R_S = _risk(s_S, e_S, tau_s)
    R_T = _risk(s_T, e_T, tau_s)
    rho_S = _risk(s_S, e_S, tau_s)
    rho_T = _risk(s_T, e_T, tau_T)
    dR = R_T - R_S
    T_thr = R_T - rho_T
    T_rank = rho_T - rho_S
    T_src = rho_S - R_S
    return {"dR": dR, "T_thr": T_thr, "T_rank": T_rank, "T_src": T_src,
            "identity_residual": dR - (T_thr + T_rank + T_src)}


def make_domains(rng: np.random.Generator, scenario: str, alpha: float = 1.0):
    z_S, e_S = draw_latent(rng, N_PER_DOMAIN)
    s_S = source_scores(z_S)
    z_T, e_T = draw_latent(rng, N_PER_DOMAIN)
    if scenario == "A":
        s_T = shifted_scores(z_T, SHIFT_B)
    elif scenario in ("B", "grid"):
        c_T = noisy_confidence(z_T, alpha, rng)
        s_T = quantile_match(expit(c_T), np.sort(s_S))
    elif scenario == "C":
        c_T = noisy_confidence(z_T, 0.6, rng)
        s_base = quantile_match(c_T, np.sort(s_S))
        s_T = expit(logit(np.clip(s_base, 1e-12, 1.0 - 1e-12)) + SHIFT_B)
    else:
        raise ValueError(scenario)
    return s_S, e_S, s_T, e_T


def run_scenario(scenario: str, n_seeds: int = N_SEEDS, alpha: float = 1.0) -> list[dict]:
    rows = []
    for seed in range(n_seeds):
        rng = np.random.default_rng(10_000 + seed)
        s_S, e_S, s_T, e_T = make_domains(rng, scenario, alpha)
        t = srsd_terms(s_S, e_S, s_T, e_T)
        if abs(t["identity_residual"]) >= C_IDENT_TOL:
            raise AssertionError(f"identity violated, scenario {scenario} seed {seed}")
        rows.append({"seed": seed, **{k: float(v) for k, v in t.items()}})
    return rows


def mc_reference(scenario: str, seed: int = 999) -> dict:
    rng = np.random.default_rng(seed)
    sS, eS, sT, eT = [], [], [], []
    for _ in range(N_MC_REF // MC_BLOCK):
        s_S, e_S, s_T, e_T = make_domains(rng, scenario)
        sS.append(s_S); eS.append(e_S); sT.append(s_T); eT.append(e_T)
    return srsd_terms(np.concatenate(sS), np.concatenate(eS),
                      np.concatenate(sT), np.concatenate(eT))


def _frac(rows, key, pred):
    return float(np.mean([pred(r[key]) for r in rows]))


def evaluate() -> dict:
    RESULTS.mkdir(parents=True, exist_ok=True)
    checks: dict[str, bool] = {}
    report: dict = {"locked": dict(N=N_PER_DOMAIN, seeds=N_SEEDS, pi=PI_POS,
                                   coverage=COVERAGE, shift_b=SHIFT_B)}

    rows_A = run_scenario("A")
    checks["A_rank_near_zero"] = bool(all(abs(r["T_rank"]) < A_RANK_TOL for r in rows_A))
    checks["A_thr_detected"] = _frac(rows_A, "T_thr", lambda x: x > A_THR_MIN) >= PASS_FRAC
    report["A"] = {"mean_T_thr": float(np.mean([r["T_thr"] for r in rows_A])),
                   "mean_T_rank": float(np.mean([r["T_rank"] for r in rows_A]))}

    rows_B = run_scenario("B", alpha=0.4)
    checks["B_thr_insensitive"] = _frac(rows_B, "T_thr", lambda x: abs(x) < B_THR_TOL) >= PASS_FRAC
    checks["B_rank_detected"] = _frac(rows_B, "T_rank", lambda x: x > B_RANK_MIN) >= PASS_FRAC

    grid = []
    for a in ALPHA_GRID:
        rows_g = run_scenario("grid", alpha=a)
        grid.append({"alpha": a, "mean_T_rank": float(np.mean([r["T_rank"] for r in rows_g]))})
    rho, _ = spearmanr([-g["alpha"] for g in grid], [g["mean_T_rank"] for g in grid])
    checks["B_monotone"] = bool(np.isfinite(rho) and rho >= B_SPEARMAN_MIN)
    report["B"] = {"alpha": 0.4, "mono_grid": grid, "mono_spearman": float(rho),
                   "mean_T_thr": float(np.mean([r["T_thr"] for r in rows_B])),
                   "mean_T_rank": float(np.mean([r["T_rank"] for r in rows_B]))}

    rows_C = run_scenario("C")
    checks["C_identity"] = True
    checks["C_both_terms_nonneg"] = (
        _frac(rows_C, "T_thr", lambda x: abs(x) > C_TERM_MIN) >= C_TERM_FRAC and
        _frac(rows_C, "T_rank", lambda x: abs(x) > C_TERM_MIN) >= C_TERM_FRAC)
    ref = mc_reference("C")
    ref_dom = "T_rank" if abs(ref["T_rank"]) >= abs(ref["T_thr"]) else "T_thr"
    agree = np.array([
        ("T_rank" if abs(r["T_rank"]) >= abs(r["T_thr"]) else "T_thr") == ref_dom
        for r in rows_C])
    checks["C_dominant_agreement"] = float(agree.mean()) >= C_AGREE_MIN
    report["C"] = {"mc_reference": {"T_thr": ref["T_thr"], "T_rank": ref["T_rank"],
                                    "dominant": ref_dom},
                   "seed_agreement": float(agree.mean()),
                   "mean_T_thr": float(np.mean([r["T_thr"] for r in rows_C])),
                   "mean_T_rank": float(np.mean([r["T_rank"] for r in rows_C]))}

    report["checks"] = checks
    report["all_pass"] = bool(all(checks.values()))
    for tag, rows in [("A", rows_A), ("B", rows_B), ("C", rows_C)]:
        (RESULTS / f"per_seed_{tag}.json").write_text(json.dumps(rows, indent=2))
    (RESULTS / "summary.json").write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps(checks, indent=2))
    print(f"ALL PASS: {report['all_pass']}")
    return report


if __name__ == "__main__":
    sys.exit(0 if evaluate()["all_pass"] else 1)