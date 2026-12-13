"""Append the final dated Amendment 6 bidirectional results entry to docs/amendments.md
without altering any earlier pre-registered text or SHA-256 hashes.
"""
import json
from pathlib import Path

AMEND_FILE = Path("docs/amendments.md")
RES_FILE = Path("results_reverse/reverse_primary.json")
MARKER = "## Results entry: Amendment 6 bidirectional evaluation"


def main():
    if not RES_FILE.exists():
        raise SystemExit("Missing results_reverse/reverse_primary.json.")
    existing = AMEND_FILE.read_text(encoding="utf-8")
    if MARKER in existing:
        raise SystemExit("Amendment 6 results entry already recorded.")

    res = json.loads(RES_FILE.read_text(encoding="utf-8"))
    verdict = res["verdict"]
    m = res["primary_mean"]
    ci_lo, ci_hi = res["primary_ci"]
    cov_mean = res["mean_coverage_mit_ds2"]
    rows = res["per_seed"]

    deltas = ", ".join(f"{r['delta_rev']:+.4f}" for r in rows)
    covs = ", ".join(f"{r['coverage_mit_ds2']:.3f}" for r in rows)
    taus = ", ".join(f"{r['tau_incart_val']:.4f}" for r in rows)
    aurc_ds2 = ", ".join(f"{r['aurc_mit_ds2']:.4f}" for r in rows)
    aurc_val = ", ".join(f"{r['aurc_incart_val']:.4f}" for r in rows)

    entry = f"""
## Results entry: Amendment 6 bidirectional evaluation (recorded 2026-12-14)

- **Evaluated at commit:** `{res['evaluated_at_commit']}` (`4946acb`, clean tree), descending from pinned commit `{res['pin']}` (`0ade332`) and Amendment 6 pre-registration commit `b219849` (all committed on `2026-12-14`, matching actual write/run date).
- **Primary endpoint (`Delta_rev = R_MIT_DS2(tau_INCART_VAL) - R_INCART_VAL(tau_INCART_VAL)`, 80% target coverage, `float64`):**
  - Across-seed mean = `{m:+.6f}`; two-sided 95% Student $t$-interval ($\\text{{df}}=4$) = `[{ci_lo:+.6f}, {ci_hi:+.6f}]`.
  - Per-seed `delta_rev`: `[{deltas}]`.
  - **Verdict (quoted verbatim from pre-registered rule):** `"{verdict}"`
- **Four recorded facts:**
  1. **Coverage band not met:** The pre-registered realized-coverage validity band `[0.70, 0.90]` was not met on any seed (per-seed MIT-BIH DS2 coverage: `[{covs}]`; across-seed mean = `{cov_mean:.4f}`). The verdict is descriptive only, with no directional claim.
  2. **Interval includes zero:** Although the point estimate (`{m:+.4f}`) is positive on 4 of 5 seeds, the across-seed 95% interval (`[{ci_lo:+.4f}, {ci_hi:+.4f}]`) includes zero.
  3. **Unmatched realized coverage:** Frozen thresholds set on `INCART_VAL` (`tau_INCART_VAL = [{taus}]`, realizing `0.800` coverage on `INCART_VAL`) yield `{cov_mean:.3f}` mean realized coverage on `MIT-BIH DS2`, so the primary contrast is not at matched coverage. Within-seed bootstrap intervals (`INCART_VAL` has 8 patient clusters) are descriptive only.
  4. **Secondary diagnostic:** The `MIT-BIH DS1` evaluation at `tau_INCART_VAL` (`mean risk = 0.0665`, `mean coverage = 0.6408`, `mean AURC = 0.0822`) is diagnostic only and is not part of the primary claim.
- **Methodological caveats:**
  - **Boundary class support:** Class S in `INCART_VAL` passes the Amendment 3 support rule at the exact boundary (`34` beats across `5` patients); per-class S estimates on `INCART_VAL` rest on very few beats.
  - **Multi-class max-softmax AURC:** Reverse AURC values (`MIT-BIH DS2`: `[{aurc_ds2}]`; `INCART_VAL`: `[{aurc_val}]`) are computed in `float64` without temperature scaling (`sm64`), subject to the recorded caveat that multi-class `max-softmax` ordering is not strictly invariant under temperature changes.
  - **No post-hoc rescue:** No coverage-matched reverse analysis is reported as a primary result; any coverage-matched comparison (`tau` selected on `MIT-BIH DS2`) would be strictly exploratory/diagnostic unless pre-registered in a separate amendment.
"""
    with open(AMEND_FILE, "a", encoding="utf-8") as f:
        f.write(entry)
    print("Appended final Amendment 6 results entry to docs/amendments.md.")


if __name__ == "__main__":
    main()