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
    diffs_64 = []
    ties_32, ties_64 = 0, 0
    for s in SEEDS:
        for split in ("ds2", "incart"):
            z32 = np.load(PREDS / f"{split}_seed{s}.npz")["logits"]
            y = np.load(PREDS / f"{split}_seed{s}.npz")["y"]
            z64 = z32.astype(np.float64)

            p32 = softmax(z32)
            p64_raw = softmax(z64)
            p64_scaled = softmax(z64 / T[s])

            ties_32 += int((p32.max(axis=1) == 1.0).sum())
            ties_64 += int((p64_raw.max(axis=1) == 1.0).sum())
            diffs_64.append(abs(aurc(p64_raw, y) - aurc(p64_scaled, y)))

    print(f"Exact p==1.0 ties: float32={ties_32}, float64={ties_64}")
    print(f"Max |AURC_raw - AURC_scaled| in float64 = {max(diffs_64):.3e}")

if __name__ == "__main__":
    main()