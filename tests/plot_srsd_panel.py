"""Publication-ready SRSD synthetic validation panel. Reads results/srsd_synthetic/."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RES = Path("results/srsd_synthetic")
OUT = Path("figures")


def load(tag):
    return json.loads((RES / f"per_seed_{tag}.json").read_text())


def main():
    OUT.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.4), sharey=True)
    for ax, tag, title in zip(axes, "ABC", ["A: threshold only", "B: ranking only", "C: mixed"]):
        rows = load(tag)
        thr = np.array([r["T_thr"] for r in rows])
        rank = np.array([r["T_rank"] for r in rows])
        ax.scatter(thr, rank, s=6, alpha=0.6, color="#0072B2", lw=0)
        ax.axhline(0, color="0.6", lw=0.5)
        ax.axvline(0, color="0.6", lw=0.5)
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("$T_{\\mathrm{thr}}$")
    axes[0].set_ylabel("$T_{\\mathrm{rank}}$")
    fig.tight_layout()
    fig.savefig(OUT / "fig_srsd_synthetic.pdf")
    fig.savefig(OUT / "fig_srsd_synthetic.png", dpi=300)
    print("wrote figures/fig_srsd_synthetic.{pdf,png}")


if __name__ == "__main__":
    main()