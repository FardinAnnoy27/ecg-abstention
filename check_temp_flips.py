"""Count exact pairwise order flips in max-softmax between T=1 and T=T_fit,
and check whether flips concentrate among beats with small top-2 logit margin.
"""
import json
from pathlib import Path
import numpy as np
from ecgabs.config import SEEDS
from ecgabs.metrics import softmax

PREDS = Path("preds")
RES = Path("results")


def count_strict_flips(s_raw, s_scaled):
    """Exact O(N log N) count of pairs (i, j) with s_raw[i] > s_raw[j] and s_scaled[i] < s_scaled[j]."""
    order = np.lexsort((s_scaled, s_raw))
    arr = s_scaled[order]

    def merge_count(a):
        n = len(a)
        if n <= 1:
            return a, 0
        mid = n // 2
        left, c_l = merge_count(a[:mid])
        right, c_r = merge_count(a[mid:])
        merged = np.empty(n, dtype=a.dtype)
        i = j = k = 0
        inv = c_l + c_r
        nl, nr = len(left), len(right)
        while i < nl and j < nr:
            if left[i] <= right[j]:
                merged[k] = left[i]
                i += 1
            else:
                merged[k] = right[j]
                inv += nl - i
                j += 1
            k += 1
        if i < nl:
            merged[k:] = left[i:]
        if j < nr:
            merged[k:] = right[j:]
        return merged, inv

    _, flips = merge_count(arr)
    total_pairs = len(arr) * (len(arr) - 1) // 2
    return int(flips), int(total_pairs)


def main():
    results = json.loads((RES / "results.json").read_text(encoding="utf-8"))
    T_map = {r["seed"]: r["temperature"] for r in results}

    print("seed | split  |   T_fit | total_flips   | flip_rate | small_margin(<1) flip_rate | large_margin(>=1) flip_rate")
    for s in SEEDS:
        T = T_map[s]
        for split in ("ds2", "incart"):
            z = np.load(PREDS / f"{split}_seed{s}.npz")["logits"].astype(np.float64)
            s_raw = softmax(z).max(axis=1)
            s_scl = softmax(z / T).max(axis=1)

            z_part = np.partition(z, -2, axis=1)
            margin = z_part[:, -1] - z_part[:, -2]

            flips, tot = count_strict_flips(s_raw, s_scl)
            m_sm = margin < 1.0
            flips_sm, tot_sm = count_strict_flips(s_raw[m_sm], s_scl[m_sm])
            flips_lg, tot_lg = count_strict_flips(s_raw[~m_sm], s_scl[~m_sm])

            print(f"{s:4d} | {split:6s} | {T:7.4f} | {flips:13d} | {flips/tot:9.6f} | "
                  f"{flips_sm/max(tot_sm,1):26.6f} | {flips_lg/max(tot_lg,1):27.6f}")


if __name__ == "__main__":
    main()