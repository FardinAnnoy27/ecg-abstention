import numpy as np
from ecgabs.detect import nearest_within

def test_nearest_within_respects_tolerance():
    b = np.array([100, 200, 300])
    a = np.array([102, 150, 299])
    out = nearest_within(a, b, tol=5)
    assert out.tolist() == [0, -1, 2]
