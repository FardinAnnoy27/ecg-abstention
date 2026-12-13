"""Verify that temperature scaling preserves ranking (order-preserving control).

For each seed, AURC on raw softmax and on temperature-scaled softmax must be equal,
because dividing logits by a positive scalar does not change the argmax or the
ordering of max-softmax confidence. Reads preds/ and results/results.json only.
"""
import json
from pathlib import Path

import numpy as np

from ecgabs.config import SEEDS
from ecgabs.metrics import softmax, aurc

PREDS = Path("preds")
RES = Path("results")


def main():
    results = json.loads((RES / "results.json").read_text(encoding="utf-8"))
    T = {r["seed"]: r["temperature"] for r in results}
    out = []
    for s in SEEDS:
        for split in ("ds2", "incart"):
            d = np.load(PREDS / f"{split}_seed{s}.npz")
            raw = aurc(softmax(d["logits"]), d["y"])
            scaled = aurc(softmax(d["logits"] / T[s]), d["y"])
            out.append({"seed": s, "split": split, "aurc_raw": raw,
                        "aurc_scaled": scaled, "abs_diff": abs(raw - scaled)})
    worst = max(r["abs_diff"] for r in out)
    print(f"Max |AURC_raw - AURC_scaled| over {len(out)} checks = {worst:.3e}")
    print("PASS (order-preserving)" if worst < 1e-12 else
          "NOT order-preserving: investigate before reporting")
    (RES / "temperature_order_check.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()