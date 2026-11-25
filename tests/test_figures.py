import numpy as np
from ecgabs.make_figures import rc_curve, as_int, t_interval, reliability_bins

def test_rc_curve_coverage_monotone_and_ends_at_one():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(200, 4))
    y = rng.integers(0, 4, size=200)
    cov, risk = rc_curve(logits, y)
    assert np.all(np.diff(cov) > 0)
    assert np.isclose(cov[-1], 1.0)
    assert np.isclose(risk[-1], (logits.argmax(1) != y).mean())

def test_as_int_accepts_ints_and_numeric_strings():
    assert as_int(np.array([5, 57])).tolist() == [5, 57]
    assert as_int(np.array(["5", "57"])).tolist() == [5, 57]

def test_t_interval_matches_known_value():
    m, lo, hi = t_interval([0.0, 1.0, 2.0, 3.0, 4.0])
    assert np.isclose(m, 2.0)
    assert np.isclose(hi - m, 2.776445 * np.sqrt(2.5) / np.sqrt(5), atol=1e-4)

def test_reliability_bins_counts_sum_to_n():
    rng = np.random.default_rng(1)
    p = rng.dirichlet(np.ones(4), size=300)
    y = rng.integers(0, 4, size=300)
    _, _, cnt = reliability_bins(p, y)
    assert cnt.sum() == 300
