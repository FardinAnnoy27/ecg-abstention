"""Verify AURC invariance under temperature scaling using top-2 logit margin vs logsumexp."""
import json
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from ecgabs.config import SEEDS

PREDS = Path("preds")
RES = Path("results")


def aurc_from_score(score, correct):
    order = np.argsort(-score, kind="stable")
    err = (~correct).astype(np.float64)
    risk = np.cumsum(err[order]) / np.arange(1, len(err) + 1)
    return float(risk.mean())


def main():
    results = json.loads((RES / "results.json").read_text(encoding="utf-8"))
    T = {r["seed"]: r["temperature"] for r in results}
    diffs_top2 = []
    diffs_lse = []
    for s in SEEDS:
        for split in ("ds2", "incart"):
            d = np.load(PREDS / f"{split}_seed{s}.npz")
            z = d["logits"].astype(np.float64)
            y = d["y"]
            correct = z.argmax(axis=1) == y

            # 1. Top-two logit margin: strictly invariant to dividing by T > 0
            z_part = np.partition(z, -2, axis=1)
            m_raw = z_part[:, -1] - z_part[:, -2]
            m_scaled = (z_part[:, -1] / T[s]) - (z_part[:, -2] / T[s])
            diffs_top2.append(abs(aurc_from_score(m_raw, correct) - aurc_from_score(m_scaled, correct)))

            # 2. Log-max-softmax: max(z) - logsumexp(z), depends on all 4 classes when T != 1
            lse_raw = z.max(axis=1) - logsumexp(z, axis=1)
            zs = z / T[s]
            lse_scaled = zs.max(axis=1) - logsumexp(zs, axis=1)
            diffs_lse.append(abs(aurc_from_score(lse_raw, correct) - aurc_from_score(lse_scaled, correct)))

    print(f"Max |AURC_raw - AURC_scaled| (top-2 logit margin, float64) = {max(diffs_top2):.3e}")
    print(f"Max |AURC_raw - AURC_scaled| (max(z)-logsumexp(z), float64) = {max(diffs_lse):.3e}")


if __name__ == "__main__":
    main()