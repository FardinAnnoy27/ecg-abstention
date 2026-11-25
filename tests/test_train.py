import numpy as np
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
    y = np.array([0]*8 + [1]*2 + [2]*4 + [3]*2)
    w = class_weights(y).numpy()
    assert w[0] < w[1]
