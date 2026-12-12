import numpy as np
import pytest
import scipy.sparse as sp

from scripts.amhf_p12.hp_r3_closure import certify, compensated


def test_cancellation_keeps_low_word_and_rejects_wrong_cuda_image():
    a = sp.csr_matrix([[1., 1., 1.], [1., 2., 1.], [1., 1., 2.]])
    t = np.array([2.**55, 1., -2.**55])
    hi, lo = compensated(a, t[:, None])
    assert hi[0, 0] + lo[0, 0] == 1.
    t = np.array([1., 2., 3.])
    d = np.full(3, 2.**20 + .25)
    data = a @ np.column_stack((t, d, t-d))
    assert np.max(certify(a, t, d, a @ t, data)) < 1e-10
    data[0, 0] += .1
    with pytest.raises(FloatingPointError, match="SpMV"):
        certify(a, t, d, a @ t, data)


def test_wrong_teacher_remains_inadmissible():
    a = sp.eye(4, format="csr")
    t = np.ones(4)
    d = t * 1.25
    with pytest.raises(FloatingPointError, match="closure"):
        certify(a, t, d, 1.000000001*t, a @ np.column_stack((t, d, t-d)))
