from pathlib import Path

amendment3_text = """
## Amendment 3 (dated 2026-11-25 — Implementation Correction & Pre-training Specification)
- **Trigger:** Review of the build code found (a) label matching against all annotations rather than beat annotations, which is inconsistent with the validated gate; (b) an undocumented exclusion of the first 10 and last detected beats per record; (c) processed class counts not yet reconciled with reference annotation counts.
- **Changes to the build:** Labels are matched only against beat annotations, using the same `BEAT_SYMBOLS` definition as the gate. The first and last detected beat per record are excluded, because they lack a preceding or following RR interval. The local RR mean uses up to 10 preceding intervals, so beats 1–10 of each record are kept. Each exclusion is counted per record in the log.
- **Unchanged:** Detector (XQRS), tolerance (±150 ms), gate, class mapping, beat window, RR feature set, DS2 access rule.
"""

amd_path = Path("docs/amendments.md")
existing = amd_path.read_text(encoding="utf-8") if amd_path.exists() else "# Protocol Amendments\n"
if "Amendment 3 (dated 2026-11-25" not in existing:
    amd_path.write_text(existing.rstrip() + "\n" + amendment3_text, encoding="utf-8")

cfg_path = Path("src/ecgabs/config.py")
cfg_text = cfg_path.read_text(encoding="utf-8")
add_cfg = """
# --- Amendment 3 / pre-training specification (2026-11-25) ---
N_CLASSES = 4
SEEDS = [0, 1, 2, 3, 4]
EPOCHS = 15               # fixed; no early stopping
BATCH = 256
LR = 1e-3
PRIMARY_COVERAGE = 0.80
SECONDARY_COVERAGES = [0.95, 0.90, 0.85]
ECE_BINS = 15
N_BOOT = 1000
BOOT_SEED = 20261125
MIN_CLASS_BEATS = 30
MIN_CLASS_PATIENTS = 5
"""
if "N_CLASSES = 4" not in cfg_text:
    cfg_path.write_text(cfg_text.rstrip() + "\n" + add_cfg, encoding="utf-8")

files = {
    "src/ecgabs/build.py": '''"""Build beat datasets. Amendment 3 (2026-11-25):
- labels matched against beat annotations only (same definition as the gate);
- first and last detected beat of each record excluded explicitly;
- local RR mean uses up to 10 preceding intervals.
Deterministic: no randomness."""
import argparse
from pathlib import Path
from fractions import Fraction
import numpy as np
import pandas as pd
from scipy.signal import resample_poly
import wfdb

from .config import (FS_TARGET, BEAT_HALF, MATCH_TOL_S, CLASSES, DS1, DS2,
                     PACED_EXCLUDED, MITBIH_SYM_TO_CLASS, INCART_SYM_TO_CLASS,
                     BEAT_SYMBOLS)
from .records import load_record
from .detect import detect_peaks, nearest_within


def resample_signal(x, fs_in, fs_out):
    frac = Fraction(fs_out, int(round(fs_in)))
    return resample_poly(x, frac.numerator, frac.denominator)


def process_record(db, rec, sym_to_class):
    x_raw, fs, ref_samp, ref_sym, pid = load_record(db, str(rec))
    x = resample_signal(x_raw, fs, FS_TARGET).astype(np.float64)
    ref_all = np.round(np.asarray(ref_samp) * FS_TARGET / fs).astype(np.int64)

    keep = np.array([s in BEAT_SYMBOLS for s in ref_sym], dtype=bool)
    ref = ref_all[keep]
    ref_sym_b = [s for s, k in zip(ref_sym, keep) if k]

    det = detect_peaks(x, FS_TARGET)
    counts = {"detected": int(len(det)), "dropped_first_last": 0,
              "dropped_no_label": 0, "dropped_unmapped": 0,
              "dropped_edge": 0, "kept": 0}
    if len(det) < 3:
        return None, counts, pid

    tol = int(round(MATCH_TOL_S * FS_TARGET))
    j = nearest_within(det, ref, tol)
    rr_all = np.diff(det) / FS_TARGET
    counts["dropped_first_last"] = 2

    beats, rr, y = [], [], []
    for i in range(1, len(det) - 1):
        if j[i] < 0:
            counts["dropped_no_label"] += 1
            continue
        cls = sym_to_class.get(ref_sym_b[j[i]])
        if cls is None:
            counts["dropped_unmapped"] += 1
            continue
        r = int(det[i])
        if r - BEAT_HALF < 0 or r + BEAT_HALF > len(x):
            counts["dropped_edge"] += 1
            continue
        w = x[r - BEAT_HALF:r + BEAT_HALF].astype(np.float32)
        w = (w - w.mean()) / (w.std() + 1e-8)
        pre = rr_all[i - 1]
        post = rr_all[i]
        local = rr_all[max(0, i - 10):i].mean()
        beats.append(w)
        rr.append([pre, post, local, pre / (post + 1e-8),
                   pre / (local + 1e-8), post / (local + 1e-8)])
        y.append(CLASSES.index(cls))
        counts["kept"] += 1

    counts["ref_beats_in_record"] = int(len(ref))
    if not beats:
        return None, counts, pid
    return (np.stack(beats).astype(np.float32),
            np.asarray(rr, dtype=np.float32),
            np.asarray(y, dtype=np.int64)), counts, pid


def build(db, recs, sym_to_class, out_path):
    B, R, Y, REC, PAT, log = [], [], [], [], [], []
    for rec in recs:
        out, counts, pid = process_record(db, rec, sym_to_class)
        log.append({"db": db, "record": str(rec), "patient": pid, **counts})
        if out is None:
            continue
        beats, rr, y = out
        rec_id = int(rec) if db == "mitdb" else int(str(rec)[1:])
        B.append(beats); R.append(rr); Y.append(y)
        REC.append(np.full(len(y), rec_id, dtype=np.int64))
        PAT.append(np.full(len(y), pid, dtype=np.int64))
    np.savez(out_path,
             beats=np.concatenate(B), rr=np.concatenate(R),
             y=np.concatenate(Y), rec=np.concatenate(REC),
             pat=np.concatenate(PAT))
    return log


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--set", required=True, choices=["ds1", "ds2", "incart"])
    p.add_argument("--out", default="data/processed")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.set in ("ds1", "ds2"):
        recs = DS1 if args.set == "ds1" else DS2
        recs = [r for r in recs if r not in PACED_EXCLUDED]
        log = build("mitdb", recs, MITBIH_SYM_TO_CLASS, out / f"mitdb_{args.set}.npz")
    else:
        recs = wfdb.get_record_list("incartdb")
        log = build("incartdb", recs, INCART_SYM_TO_CLASS, out / "incart.npz")

    pd.DataFrame(log).to_csv(out / f"log_{args.set}.csv", index=False)
    print(f"Done: {args.set}. Records processed: {len(log)}")


if __name__ == "__main__":
    main()
''',

    "src/ecgabs/reconcile.py": '''"""Reconcile processed counts with reference-annotation counts (Amendment 3).
Reads annotation files only. Run after rebuilding and before any training."""
from pathlib import Path
import numpy as np
import wfdb
from .config import (DS1, DS2, PACED_EXCLUDED, CLASSES,
                     MITBIH_SYM_TO_CLASS, INCART_SYM_TO_CLASS)

PROC = Path("data/processed")


def reference_counts(db, recs, sym_to_class):
    c = {k: 0 for k in CLASSES}
    pn = "mitdb" if db == "mitdb" else "incartdb"
    for rec in recs:
        ann = wfdb.rdann(str(rec), "atr", pn_dir=pn)
        for s in ann.symbol:
            cls = sym_to_class.get(s)
            if cls:
                c[cls] += 1
    return c


def processed_counts(name):
    y = np.load(PROC / f"{name}.npz")["y"]
    return {k: int((y == i).sum()) for i, k in enumerate(CLASSES)}


def report(title, ref, proc):
    print(title)
    for k in CLASSES:
        d = proc[k] - ref[k]
        pct = 100.0 * d / max(ref[k], 1)
        print(f"  {k}: reference={ref[k]:7d}  processed={proc[k]:7d}  diff={d:+d} ({pct:+.2f}%)")


def main():
    for name, recs in [("mitdb_ds1", DS1), ("mitdb_ds2", DS2)]:
        recs = [r for r in recs if r not in PACED_EXCLUDED]
        report(name, reference_counts("mitdb", recs, MITBIH_SYM_TO_CLASS),
               processed_counts(name))
    inc_recs = wfdb.get_record_list("incartdb")
    report("incart", reference_counts("incartdb", inc_recs, INCART_SYM_TO_CLASS),
           processed_counts("incart"))


if __name__ == "__main__":
    main()
''',

    "src/ecgabs/model.py": '''"""Compact 1D-CNN with RR-feature branch. About 16k parameters."""
import torch
import torch.nn as nn

from .config import N_CLASSES

N_RR = 6


class ECGAbstainNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 16, 7, padding=3), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.rr = nn.Sequential(nn.Linear(N_RR, 16), nn.ReLU())
        self.head = nn.Sequential(
            nn.Linear(64 + 16, 32), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(32, N_CLASSES),
        )

    def forward(self, x, rr):
        h = self.conv(x.unsqueeze(1)).squeeze(-1)
        g = self.rr(rr)
        return self.head(torch.cat([h, g], dim=1))
''',

    "src/ecgabs/metrics.py": '''"""Selective-classification metrics. Deterministic (stable sorts)."""
import numpy as np
from sklearn.metrics import f1_score

from .config import N_CLASSES, ECE_BINS


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def threshold_for_coverage(conf, coverage):
    """tau such that about `coverage` of beats have conf >= tau."""
    return float(np.quantile(conf, 1.0 - coverage))


def risk_at(p, y, tau):
    """Selective risk and realised coverage at threshold tau."""
    conf = p.max(axis=1)
    acc = conf >= tau
    if not acc.any():
        return np.nan, 0.0
    pred = p.argmax(axis=1)
    return float(1.0 - (pred[acc] == y[acc]).mean()), float(acc.mean())


def selective_metrics(p, y, tau):
    conf = p.max(axis=1)
    pred = p.argmax(axis=1)
    acc = conf >= tau
    out = {"tau": float(tau), "coverage": float(acc.mean()),
           "selective_risk": np.nan, "selective_macro_f1": np.nan}
    if acc.any():
        out["selective_risk"] = float(1.0 - (pred[acc] == y[acc]).mean())
        out["selective_macro_f1"] = float(f1_score(
            y[acc], pred[acc], labels=list(range(N_CLASSES)),
            average="macro", zero_division=0))
    for c in range(N_CLASSES):
        m = y == c
        out[f"abstain_rate_{c}"] = float(1.0 - acc[m].mean()) if m.any() else np.nan
        mc = m & acc
        out[f"sel_risk_{c}"] = float(1.0 - (pred[mc] == c).mean()) if mc.any() else np.nan
    return out


def aurc(p, y):
    """Mean selective risk over all coverage levels (ordered by confidence)."""
    conf = p.max(axis=1)
    err = (p.argmax(axis=1) != y).astype(np.float64)
    order = np.argsort(-conf, kind="stable")
    risk = np.cumsum(err[order]) / np.arange(1, len(y) + 1)
    return float(risk.mean())


def ece(p, y, bins=ECE_BINS):
    conf = p.max(axis=1)
    correct = (p.argmax(axis=1) == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def brier(p, y):
    oh = np.eye(N_CLASSES)[y]
    return float(((p - oh) ** 2).sum(axis=1).mean())


def fit_temperature(logits, y):
    """1-D grid search for T minimising NLL. Call with VAL data only."""
    grid = np.exp(np.linspace(np.log(0.05), np.log(20.0), 400))
    best, best_nll = 1.0, np.inf
    for T in grid:
        p = softmax(logits / T)
        nll = -np.log(p[np.arange(len(y)), y] + 1e-12).mean()
        if nll < best_nll:
            best, best_nll = T, nll
    return float(best)


def decompose(r_inc_frozen, r_inc_oracle, r_ds2_oracle, r_ds2_frozen):
    """Exact telescoping decomposition of the frozen-threshold gap."""
    total = r_inc_frozen - r_ds2_frozen
    thr_inc = r_inc_frozen - r_inc_oracle
    rank = r_inc_oracle - r_ds2_oracle
    thr_ds2 = r_ds2_oracle - r_ds2_frozen
    frac = thr_inc / total if abs(total) > 1e-12 else np.nan
    return {"total_gap": total, "thr_inc": thr_inc, "rank": rank,
            "thr_ds2": thr_ds2, "frac_threshold": frac}


def holm(pvals):
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    order = np.argsort(p, kind="stable")
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def cluster_indices(groups):
    groups = np.asarray(groups)
    order = np.argsort(groups, kind="stable")
    g_sorted = groups[order]
    uniq, starts = np.unique(g_sorted, return_index=True)
    ends = np.append(starts[1:], len(g_sorted))
    return uniq, [order[s:e] for s, e in zip(starts, ends)]


def draw(clusters, rng):
    """Resample clusters with replacement; return concatenated row indices."""
    G = len(clusters)
    pick = rng.integers(0, G, size=G)
    return np.concatenate([clusters[g] for g in pick])


def boot_p_one_sided(vals):
    """Proportion of bootstrap replicates <= 0 (for 'difference > 0' claims)."""
    v = np.asarray(vals, dtype=np.float64)
    v = v[~np.isnan(v)]
    return float((v <= 0).mean()) if len(v) else np.nan
''',

    "src/ecgabs/train.py": '''"""Train one network per seed on TRAIN_RECORDS only. Saves checkpoints and
raw logits for VAL (held-out DS1 records), DS2, and INCART."""
import argparse
import random
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from .config import TRAIN_RECORDS, VAL_RECORDS, SEEDS, EPOCHS, BATCH, LR, N_CLASSES
from .model import ECGAbstainNet

PROC = Path("data/processed")
MODELS = Path("models")
PREDS = Path("preds")


def fit_rr_stats(rr_train):
    """Mean and SD of RR features. Must be called with TRAIN rows only."""
    mu = rr_train.mean(axis=0).astype(np.float32)
    sd = (rr_train.std(axis=0) + 1e-6).astype(np.float32)
    return mu, sd


def class_weights(y_train):
    counts = np.bincount(y_train, minlength=N_CLASSES).astype(np.float64)
    if (counts == 0).any():
        raise ValueError("a class has no training beats")
    return torch.tensor(len(y_train) / (N_CLASSES * counts), dtype=torch.float32)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(8)


def load(name):
    d = np.load(PROC / f"{name}.npz")
    return {k: d[k] for k in d.files}


@torch.no_grad()
def predict_logits(model, beats, rr, mu, sd):
    model.eval()
    X = torch.from_numpy(beats)
    R = torch.from_numpy(((rr - mu) / sd).astype(np.float32))
    out = [model(X[k:k + 4096], R[k:k + 4096]).numpy()
           for k in range(0, len(X), 4096)]
    return np.concatenate(out)


def train_seed(seed):
    t0 = time.time()
    set_seed(seed)
    d1 = load("mitdb_ds1")
    is_train = np.isin(d1["rec"], TRAIN_RECORDS)
    is_val = np.isin(d1["rec"], VAL_RECORDS)
    assert not (is_train & is_val).any(), "leakage: TRAIN and VAL overlap"

    X = torch.from_numpy(d1["beats"][is_train])
    rr_raw = d1["rr"][is_train]
    y_np = d1["y"][is_train]
    mu, sd = fit_rr_stats(rr_raw)
    R = torch.from_numpy(((rr_raw - mu) / sd).astype(np.float32))
    y = torch.from_numpy(y_np)

    model = ECGAbstainNet()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(y_np))
    gen = torch.Generator().manual_seed(seed)
    n = len(y)
    for _ in range(EPOCHS):
        model.train()
        perm = torch.randperm(n, generator=gen)
        for k in range(0, n, BATCH):
            idx = perm[k:k + BATCH]
            opt.zero_grad()
            loss = loss_fn(model(X[idx], R[idx]), y[idx])
            loss.backward()
            opt.step()

    MODELS.mkdir(exist_ok=True)
    torch.save({"state": model.state_dict(), "rr_mu": mu, "rr_sd": sd,
                "seed": seed, "epochs": EPOCHS, "train_records": TRAIN_RECORDS},
               MODELS / f"seed{seed}.pt")
    counts = np.bincount(y_np, minlength=N_CLASSES).tolist()
    print(f"seed {seed}: n_train={n} class_counts={counts} "
          f"time={time.time() - t0:.1f}s")
    return model, mu, sd, d1, is_val


def save_preds(seed, model, mu, sd, d1, is_val):
    PREDS.mkdir(exist_ok=True)
    d2 = load("mitdb_ds2")
    di = load("incart")
    splits = {
        "val": (d1["beats"][is_val], d1["rr"][is_val], d1["y"][is_val],
                d1["rec"][is_val], d1["pat"][is_val]),
        "ds2": (d2["beats"], d2["rr"], d2["y"], d2["rec"], d2["pat"]),
        "incart": (di["beats"], di["rr"], di["y"], di["rec"], di["pat"]),
    }
    for name, (b, r, y, rec, pat) in splits.items():
        lg = predict_logits(model, b, r, mu, sd)
        np.savez(PREDS / f"{name}_seed{seed}.npz", logits=lg, y=y, rec=rec, pat=pat)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    args = p.parse_args()
    for s in args.seeds:
        model, mu, sd, d1, is_val = train_seed(s)
        save_preds(s, model, mu, sd, d1, is_val)


if __name__ == "__main__":
    main()
''',

    "src/ecgabs/evaluate.py": '''"""Evaluation (Amendment 3). tau is calibrated on VAL only. The frozen tau is
applied to DS2 (same device) and INCART (cross device). Gap decomposition and
cluster bootstrap: INCART by patient, DS2 by record."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from .config import (SEEDS, PRIMARY_COVERAGE, SECONDARY_COVERAGES, N_BOOT,
                     BOOT_SEED, MIN_CLASS_BEATS, MIN_CLASS_PATIENTS, N_CLASSES)
from .metrics import (softmax, threshold_for_coverage, selective_metrics, aurc,
                      ece, brier, fit_temperature, risk_at, decompose, holm,
                      cluster_indices, draw, boot_p_one_sided)

PREDS = Path("preds")
RES = Path("results")
CLASS_NAMES = ["N", "S", "V", "F"]
SECONDARY = (["thr_inc", "rank", "thr_ds2", "cov_dev_incart", "aurc_diff", "f1_diff"]
             + [f"sel_risk_diff_{c}" for c in CLASS_NAMES])


def load_split(seed, split):
    d = np.load(PREDS / f"{split}_seed{seed}.npz")
    return {k: d[k] for k in d.files}


def gap_stats(p2, y2, pi, yi, tau):
    """All contrasts at the frozen tau, on (possibly resampled) arrays."""
    tau_o2 = threshold_for_coverage(p2.max(axis=1), PRIMARY_COVERAGE)
    tau_oi = threshold_for_coverage(pi.max(axis=1), PRIMARY_COVERAGE)
    r2f, _ = risk_at(p2, y2, tau)
    r2o, _ = risk_at(p2, y2, tau_o2)
    rif, cif = risk_at(pi, yi, tau)
    rio, _ = risk_at(pi, yi, tau_oi)
    out = dict(decompose(rif, rio, r2o, r2f))
    m2 = selective_metrics(p2, y2, tau)
    mi = selective_metrics(pi, yi, tau)
    out["cov_dev_incart"] = cif - PRIMARY_COVERAGE
    out["abs_cov_dev_incart"] = abs(cif - PRIMARY_COVERAGE)
    out["aurc_diff"] = aurc(pi, yi) - aurc(p2, y2)
    out["f1_diff"] = mi["selective_macro_f1"] - m2["selective_macro_f1"]
    for c in range(N_CLASSES):
        out[f"sel_risk_diff_{CLASS_NAMES[c]}"] = mi[f"sel_risk_{c}"] - m2[f"sel_risk_{c}"]
    return out


def estimability(y, groups):
    est = {}
    for c, name in enumerate(CLASS_NAMES):
        m = y == c
        est[name] = bool(m.sum() >= MIN_CLASS_BEATS and len(np.unique(groups[m])) >= MIN_CLASS_PATIENTS)
    return est


def bootstrap_draws(seed, t2, ti, tau):
    rng = np.random.default_rng(BOOT_SEED + seed)
    _, ds2_cl = cluster_indices(t2["rec"])
    _, inc_cl = cluster_indices(ti["pat"])
    p2 = softmax(t2["logits"])
    pi = softmax(ti["logits"])
    y2, yi = t2["y"], ti["y"]
    draws = []
    for _ in range(N_BOOT):
        i2 = draw(ds2_cl, rng)
        ii = draw(inc_cl, rng)
        draws.append(gap_stats(p2[i2], y2[i2], pi[ii], yi[ii], tau))
    return draws


def summarise(point, draws, est):
    rows = []
    for k, v in point.items():
        if k.startswith("sel_risk_diff_") and not est[k.rsplit("_", 1)[1]]:
            rows.append({"key": k, "point": v, "ci_lo": np.nan, "ci_hi": np.nan,
                         "p_one_sided": np.nan, "note": "not estimable (support rule)"})
            continue
        vals = np.array([d[k] for d in draws], dtype=np.float64)
        ok = ~np.isnan(vals)
        lo, hi = np.percentile(vals[ok], [2.5, 97.5]) if ok.any() else (np.nan, np.nan)
        rows.append({"key": k, "point": v, "ci_lo": lo, "ci_hi": hi,
                     "p_one_sided": boot_p_one_sided(vals), "note": ""})
    df = pd.DataFrame(rows)
    sec = df.key.isin(SECONDARY)
    p_raw = df.loc[sec, "p_one_sided"].fillna(1.0).values
    df["holm_p"] = np.nan
    df.loc[sec, "holm_p"] = holm(p_raw)
    return df


def run_seed(seed):
    v = load_split(seed, "val")
    t2 = load_split(seed, "ds2")
    ti = load_split(seed, "incart")

    T = fit_temperature(v["logits"], v["y"])
    p_val = softmax(v["logits"])
    covs = [PRIMARY_COVERAGE] + SECONDARY_COVERAGES
    taus = {c: threshold_for_coverage(p_val.max(axis=1), c) for c in covs}

    p2 = softmax(t2["logits"])
    pi = softmax(ti["logits"])
    y2, yi = t2["y"], ti["y"]

    rec = {"seed": seed, "temperature": T,
           "n_val": int(len(v["y"])), "n_ds2": int(len(y2)), "n_incart": int(len(yi)),
           "ece_ds2_raw": ece(p2, y2), "ece_incart_raw": ece(pi, yi),
           "ece_ds2_ts": ece(softmax(t2["logits"] / T), y2),
           "ece_incart_ts": ece(softmax(ti["logits"] / T), yi),
           "brier_ds2": brier(p2, y2), "brier_incart": brier(pi, yi),
           "aurc_ds2": aurc(p2, y2), "aurc_incart": aurc(pi, yi)}

    for c in covs:
        key = f"cov{int(round(c * 100))}"
        rec[f"{key}_tau"] = taus[c]
        rec[f"{key}_ds2"] = selective_metrics(p2, y2, taus[c])
        rec[f"{key}_incart"] = selective_metrics(pi, yi, taus[c])

    tau_p = taus[PRIMARY_COVERAGE]
    point = gap_stats(p2, y2, pi, yi, tau_p)
    est = {**{f"ds2_{k}": v for k, v in estimability(y2, t2["rec"]).items()},
           **estimability(yi, ti["pat"])}
    est_both = {k: est[k] and est[f"ds2_{k}"] for k in CLASS_NAMES}

    draws = bootstrap_draws(seed, t2, ti, tau_p)
    rec["primary_summary"] = summarise(point, draws, est_both).to_dict("records")
    rec["estimable"] = est_both
    return rec


def main():
    RES.mkdir(exist_ok=True)
    per_seed = [run_seed(s) for s in SEEDS]

    with open(RES / "results.json", "w") as f:
        json.dump(per_seed, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))

    rows = []
    for r in per_seed:
        for row in r["primary_summary"]:
            rows.append({"seed": r["seed"], **row})
    long = pd.DataFrame(rows)
    long.to_csv(RES / "per_seed_primary.csv", index=False)

    agg = long.groupby("key")["point"].agg(["mean", "std"]).reset_index()
    agg.to_csv(RES / "aggregate_point_estimates.csv", index=False)
    print("Per-seed primary endpoint (total_gap) and decomposition:")
    print(long[long.key.isin(["total_gap", "thr_inc", "rank", "thr_ds2", "frac_threshold",
                              "cov_dev_incart", "abs_cov_dev_incart"])]
          .to_string(index=False))
    print(f"\nWritten to {RES}/")


if __name__ == "__main__":
    main()
''',

    "tests/test_metrics.py": '''import numpy as np
from ecgabs.metrics import (softmax, threshold_for_coverage, aurc, ece, brier,
                            holm, decompose, risk_at, cluster_indices, draw)


def test_softmax_rows_sum_to_one():
    z = np.random.default_rng(0).normal(size=(10, 4))
    assert np.allclose(softmax(z).sum(axis=1), 1.0)


def test_aurc_zero_when_all_correct():
    y = np.array([0, 1, 2, 3])
    p = np.eye(4)[y] * 0.9 + 0.025
    assert aurc(p, y) == 0.0


def test_ece_zero_when_confidence_is_one_and_correct():
    y = np.array([0, 1, 2, 3])
    assert ece(np.eye(4)[y], y) == 0.0


def test_brier_zero_for_perfect_predictions():
    y = np.array([0, 1, 2, 3])
    assert brier(np.eye(4)[y], y) == 0.0


def test_threshold_gives_requested_coverage():
    conf = np.random.default_rng(1).uniform(size=10000)
    tau = threshold_for_coverage(conf, 0.80)
    assert abs((conf >= tau).mean() - 0.80) < 0.01


def test_risk_at_matches_manual_count():
    p = np.eye(4)[[0, 1, 2, 3]] * 0.9 + 0.025
    y = np.array([0, 1, 0, 3])
    r, c = risk_at(p, y, tau=0.0)
    assert np.isclose(r, 0.25) and c == 1.0


def test_holm_adjustment():
    adj = holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])


def test_decomposition_telescopes_exactly():
    d = decompose(0.3, 0.2, 0.15, 0.1)
    assert np.isclose(d["thr_inc"] + d["rank"] + d["thr_ds2"], d["total_gap"])
    assert np.isclose(d["total_gap"], 0.2)


def test_cluster_draw_returns_valid_rows():
    groups = np.array([0, 0, 1, 1, 1])
    _, clusters = cluster_indices(groups)
    idx = draw(clusters, np.random.default_rng(0))
    assert set(idx.tolist()) <= {0, 1, 2, 3, 4}
    assert len(idx) >= 2
''',

    "tests/test_train.py": '''import numpy as np
import torch
from ecgabs.model import ECGAbstainNet
from ecgabs.train import fit_rr_stats, class_weights


def test_model_output_shape():
    m = ECGAbstainNet()
    out = m(torch.zeros(3, 250), torch.zeros(3, 6))
    assert out.shape == (3, 4)


def test_rr_stats_come_from_given_array_only():
    tr = np.array([[1.0, 2, 3, 4, 5, 6], [3, 4, 5, 6, 7, 8]], dtype=np.float32)
    mu, sd = fit_rr_stats(tr)
    assert np.allclose(mu, tr.mean(axis=0))


def test_class_weights_favour_rare_class():
    y = np.array([0] * 8 + [1] * 2)
    w = class_weights(y).numpy()
    assert w[0] < w[1]
'''
}

for path, content in files.items():
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    print(f"Wrote {path} ({len(content)} bytes)")