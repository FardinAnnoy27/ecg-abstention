"""Publication figures (Step 5). Reads only saved outputs; fails fast on missing inputs."""
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from .config import SEEDS, PRIMARY_COVERAGE, ECE_BINS, DS2, PACED_EXCLUDED
from .metrics import softmax, ece

SINGLE_COL_IN = 3.5
DOUBLE_COL_IN = 7.16
PNG_DPI = 300
plt.rcParams.update({
    "font.family": "serif", "font.size": 7, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.titlesize": 8, "pdf.fonttype": 42, "savefig.bbox": "tight",
})

OI = {"orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
      "blue": "#0072B2", "verm": "#D55E00", "purple": "#CC79A7", "black": "#000000"}
DS2_C, INC_C = OI["blue"], OI["verm"]
DS2_LS, INC_LS = "-", "--"
DS2_MK, INC_MK = "o", "s"

RES, PREDS, FIGS = Path("results"), Path("preds"), Path("figures")
EXPLORE_CSV = RES / "exploratory_aggregate_excl_I05_I57.csv"
EXPLORE_RECORDS = [5, 57]
CLASSES = ["N", "S", "V", "F"]
EXPECTED_DS2_F = 383
EXPECTED_213_F = 361
MIN_BIN_COUNT = 30
N_INCART_RECORDS, N_DS2_RECORDS = 75, 22

def fail(msg):
    raise SystemExit(f"FAIL-FAST: {msg}")

def require(paths):
    missing = [str(p) for p in paths if not Path(p).exists()]
    if missing:
        fail("missing inputs:\n  " + "\n  ".join(missing))

def clean_git_tree():
    try:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
    except Exception as e:
        fail(f"cannot read git state: {e}")
    if dirty:
        fail("working tree is not clean; commit before generating figures:\n" + dirty)
    return head

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def as_int(arr):
    a = np.asarray(arr)
    try:
        return a.astype(np.int64)
    except (ValueError, TypeError):
        fail(f"record IDs are not numeric: dtype={a.dtype}")

def t_interval(vals):
    v = np.asarray([x for x in vals if np.isfinite(x)], dtype=np.float64)
    n = len(v)
    if n < 2:
        return np.nan, np.nan, np.nan
    m = v.mean()
    half = stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n)
    return m, m - half, m + half

def load_npz(split, seed):
    d = np.load(PREDS / f"{split}_seed{seed}.npz")
    return {k: d[k] for k in d.files}

def rc_curve(logits, y):
    p = softmax(logits)
    conf = p.max(axis=1)
    err = (p.argmax(axis=1) != y).astype(np.float64)
    order = np.argsort(-conf, kind="stable")
    n = len(y)
    cov = np.arange(1, n + 1) / n
    risk = np.cumsum(err[order]) / np.arange(1, n + 1)
    return cov, risk

def reliability_bins(p, y, bins=ECE_BINS):
    conf = p.max(axis=1)
    corr = (p.argmax(axis=1) == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    mc = np.full(bins, np.nan)
    acc = np.full(bins, np.nan)
    cnt = np.zeros(bins)
    for b in range(bins):
        m = idx == b
        if m.any():
            mc[b], acc[b], cnt[b] = conf[m].mean(), corr[m].mean(), m.sum()
    return mc, acc, cnt

PROVENANCE = {}

def save(fig, stem, inputs, exploratory=False):
    name = stem + ("_EXPLORATORY" if exploratory else "")
    FIGS.mkdir(exist_ok=True)
    commit_hash = PROVENANCE["commit"]
    meta = {"Creator": "ecgabs make_figures.py", "Keywords": f"commit={commit_hash}"}
    fig.savefig(FIGS / f"{name}.pdf", metadata=meta)
    fig.savefig(FIGS / f"{name}.png", dpi=PNG_DPI, metadata={"Software": "ecgabs"})
    sidecar = {
        "figure": name, "commit": commit_hash,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "layout": {"single_col_in": SINGLE_COL_IN, "double_col_in": DOUBLE_COL_IN, "png_dpi": PNG_DPI},
        "exploratory": exploratory,
        "inputs": [{"path": str(p), "sha256": sha256(p)} for p in inputs],
    }
    (FIGS / f"{name}.provenance.json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    plt.close(fig)
    print(f"wrote {FIGS / name}.pdf  (+ .png, .provenance.json)")

def fig1_risk_coverage():
    grid = np.linspace(0.05, 1.0, 200)
    fig, ax = plt.subplots(figsize=(SINGLE_COL_IN, 2.6))
    for split, style, label in [("ds2", (DS2_C, DS2_LS), "DS2 (same device)"), ("incart", (INC_C, INC_LS), "INCART (cross device)")]:
        curves = []
        for s in SEEDS:
            d = load_npz(split, s)
            cov, risk = rc_curve(d["logits"], d["y"])
            r_on_grid = np.interp(grid, cov, risk)
            curves.append(r_on_grid)
            ax.plot(grid, r_on_grid, color=style[0], ls=style[1], lw=0.5, alpha=0.25)
        mean = np.mean(curves, axis=0)
        ax.plot(grid, mean, color=style[0], ls=style[1], lw=1.6, label=label)
    ax.axvline(PRIMARY_COVERAGE, color="0.5", lw=0.6, ls=":")
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Selective risk")
    ax.set_xlim(0.05, 1.0)
    ax.legend(frameon=False, loc="upper left")
    ax.text(PRIMARY_COVERAGE + 0.01, ax.get_ylim()[0] + 0.02, "80%", color="0.4")
    return fig

def fig2_decomposition():
    agg = pd.read_csv(RES / "aggregate_seed_tint.csv").set_index("key")
    per = pd.read_csv(RES / "per_seed_primary.csv")
    keys = ["total_gap", "thr_inc", "rank", "thr_ds2"]
    labels = ["Total gap", "Threshold\n(INCART)", "Ranking", "Threshold\n(DS2 control)"]
    fig, ax = plt.subplots(figsize=(SINGLE_COL_IN, 2.6))
    for i, k in enumerate(keys):
        m, lo, hi = agg.loc[k, "mean"], agg.loc[k, "ci_lo"], agg.loc[k, "ci_hi"]
        ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt="o", color="black", capsize=3, lw=1.0, ms=4)
        seeds = per.loc[per.key == k, "point"].values
        ax.scatter(np.full(len(seeds), i) + np.linspace(-0.12, 0.12, len(seeds)), seeds, s=8, facecolor="none", edgecolor=OI["blue"], lw=0.6, zorder=3)
    ax.axhline(0, color="0.5", lw=0.6)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Selective-risk contribution")
    return fig

def fig3_per_class(ds2_f_ann):
    df = pd.read_csv(RES / "per_class_accepted_by_seed.csv")
    fig, ax = plt.subplots(figsize=(DOUBLE_COL_IN, 2.8))
    for si, (split, col, mk, off) in enumerate([("ds2", DS2_C, DS2_MK, -0.12), ("incart", INC_C, INC_MK, 0.12)]):
        for ci, c in enumerate(CLASSES):
            sub = df[(df.split == split) & (df["class"] == c)]
            vals = sub.sort_values("seed").sel_risk_observed.values
            m, lo, hi = t_interval(vals)
            x = ci + off
            ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt=mk, color=col, capsize=3, ms=4, lw=1.0, label=("DS2 (same device)" if split == "ds2" else "INCART (cross device)") if ci == 0 else None)
            ax.scatter(np.full(len(vals), x) + np.linspace(-0.03, 0.03, len(vals)), vals, s=6, color=col, alpha=0.5, lw=0)
    ax.set_xticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES)
    ax.set_ylabel("Selective risk (80% coverage)")
    ax.legend(frameon=False, loc="upper left")
    ax.annotate(ds2_f_ann, xy=(3 - 0.12, 0.85), xytext=(1.4, 0.92), fontsize=6, arrowprops=dict(arrowstyle="-", lw=0.5, color="0.3"))
    return fig

def fig4_reliability():
    res = json.loads((RES / "results.json").read_text(encoding="utf-8"))
    T = {r["seed"]: r["temperature"] for r in res}
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE_COL_IN, 4.6), sharex=True, sharey=True)
    for row, (split, col) in enumerate([("ds2", DS2_C), ("incart", INC_C)]):
        lbl = "DS2" if split == "ds2" else "INCART"
        for c_i, (scaled, title) in enumerate([(False, "raw"), (True, "temperature-scaled")]):
            ax = axes[row, c_i]
            mcs, accs, eces = [], [], []
            for s in SEEDS:
                d = load_npz(split, s)
                logits = d["logits"] / T[s] if scaled else d["logits"]
                p = softmax(logits)
                mc, acc, _ = reliability_bins(p, d["y"])
                mcs.append(mc); accs.append(acc); eces.append(ece(p, d["y"]))
            cnts = [reliability_bins(softmax(load_npz(split, s)["logits"] / T[s] if scaled else load_npz(split, s)["logits"]), load_npz(split, s)["y"])[2] for s in SEEDS]
            mc_m = np.nanmean(np.array(mcs), axis=0); acc_m = np.nanmean(np.array(accs), axis=0)
            cnt_m = np.mean(np.array(cnts), axis=0)
            ok = np.isfinite(mc_m) & np.isfinite(acc_m) & np.greater_equal(cnt_m, MIN_BIN_COUNT)
            ax.plot([0, 1], [0, 1], color="0.6", lw=0.6, ls=":")
            ax.plot(mc_m[ok], acc_m[ok], "o-", color=col, ms=2.5, lw=0.9)
            ax.set_title(f"{lbl}, {title}  ECE={np.mean(eces):.3f}±{np.std(eces, ddof=1):.3f}", fontsize=7)
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            if row == 1: ax.set_xlabel("Predicted confidence")
            if c_i == 0: ax.set_ylabel("Observed accuracy")
            if row == 1 and c_i == 1: ax.text(0.03, 0.90, f"Bins with {MIN_BIN_COUNT}+ beats/seed", transform=ax.transAxes, fontsize=6, color="0.35")
    return fig

def fig5_exploratory():
    prim = pd.read_csv(RES / "aggregate_seed_tint.csv").set_index("key")
    expl = pd.read_csv(EXPLORE_CSV).set_index("key")
    keys = ["rank", "aurc_diff", "thr_inc", "cov_dev_incart"]
    labels = ["Ranking", "AURC diff", "Threshold\n(INCART)", "Coverage dev."]
    fig, ax = plt.subplots(figsize=(SINGLE_COL_IN, 2.8))
    for i, k in enumerate(keys):
        for off, src, col, mk, name in [(-0.12, prim, "black", "o", "Primary (all 75)"), (0.12, expl, OI["orange"], "D", "Exploratory (73)")]:
            m, lo, hi = src.loc[k, "mean"], src.loc[k, "ci_lo"], src.loc[k, "ci_hi"]
            ax.errorbar(i + off, m, yerr=[[m - lo], [hi - m]], fmt=mk, color=col, capsize=3, ms=4, lw=1.0, label=name if i == 0 else None)
    ax.axhline(0, color="0.5", lw=0.6)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Estimate (across-seed 95% t)")
    ax.legend(frameon=False, loc="upper right")
    ax.text(0.02, 0.02, "EXPLORATORY: I05, I57 excluded", transform=ax.transAxes, fontsize=6, color=OI["verm"])
    return fig

def main():
    PROVENANCE["commit"] = clean_git_tree()
    core = [RES / "aggregate_seed_tint.csv", RES / "per_seed_primary.csv", RES / "per_class_accepted_by_seed.csv", RES / "results.json"]
    npz = [PREDS / f"{sp}_seed{s}.npz" for sp in ("val", "ds2", "incart") for s in SEEDS]
    require(core + npz)
    expl_files = [EXPLORE_CSV]
    require(expl_files)
    d2 = load_npz("ds2", SEEDS[0])
    di = load_npz("incart", SEEDS[0])
    ds2_recs = set(as_int(d2["rec"]).tolist())
    inc_recs = set(as_int(di["rec"]).tolist())
    if ds2_recs != set(DS2) - set(PACED_EXCLUDED):
        fail(f"DS2 record set mismatch: got {sorted(ds2_recs)}")
    if len(inc_recs) != N_INCART_RECORDS:
        fail(f"INCART records: expected {N_INCART_RECORDS}, got {len(inc_recs)}")
    y2 = d2["y"]
    rec2 = as_int(d2["rec"])
    f_total = int((y2 == CLASSES.index("F")).sum())
    f_213 = int(((y2 == CLASSES.index("F")) & (rec2 == 213)).sum())
    if f_total != EXPECTED_DS2_F or f_213 != EXPECTED_213_F:
        fail(f"record-213 check failed: total F={f_total}, record 213 F={f_213}")
    ann = (f"Record 213: {f_213}/{f_total} ({100 * f_213 / f_total:.1f}%) of DS2 F beats\nsingle-record dominated; unstable")
    inputs = core + npz + expl_files
    save(fig1_risk_coverage(), "fig1_risk_coverage", inputs)
    save(fig2_decomposition(), "fig2_decomposition", inputs)
    save(fig3_per_class(ann), "fig3_per_class_risk", inputs)
    save(fig4_reliability(), "fig4_reliability", inputs)
    save(fig5_exploratory(), "fig5_exclusion_sensitivity", inputs, exploratory=True)

if __name__ == "__main__":
    main()
