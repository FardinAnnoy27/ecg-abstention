import numpy as np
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
