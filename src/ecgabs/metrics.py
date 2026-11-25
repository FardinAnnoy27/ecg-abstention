"""Selective-classification metrics. Deterministic (stable sorts)."""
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
