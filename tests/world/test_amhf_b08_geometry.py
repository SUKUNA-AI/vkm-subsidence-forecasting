"""Synthetic tests for the CPU evidence pipeline, with no bank access."""
from decimal import Decimal as D, localcontext

import numpy as np
import pytest
from scipy import sparse
from scipy.optimize import nnls

from scripts.amhf_b08_cpu.geometry import oracle, precise_dot, ratio
from scripts.amhf_b08_cpu.spectrum import band
from scripts.amhf_b08_cpu.pcg import trajectory


@pytest.mark.parametrize("scale", [1., 2.**-160, 2.**160])
@pytest.mark.parametrize("r", [[2., -1., 1.], [2., 1., 1.], [-1., -2., -1.]])
def test_oracle_faces_invariant_under_positive_rescaling(scale, r):
    r = np.array(r)
    v = np.array([[1., 0.], [0., 1.], [1., 0.]])
    ref, _ = nnls(v, r)
    u = v * np.array([scale, 1./scale])
    w, det = oracle(r, *u.T)
    assert D(det) == 2 and (w >= 0).all()
    np.testing.assert_allclose(u @ w, v @ ref, rtol=2e-15, atol=0.)


def test_axis_with_zero_or_repeated_column_and_null_ratios():
    a = np.array([1., 2., 0.])
    for b in (a, -a, 2*a, 0*a):
        w, det = oracle(3*a, a, b)
        assert not D(det) and (w >= 0).all()
        np.testing.assert_array_equal(a*w[0]+b*w[1], 3*a)
    assert ratio(1., 0.) is None


def test_compensated_products_and_tail():
    with localcontext() as ctx:
        ctx.prec = 78
        t = 2.**-45
        assert precise_dot(np.array([1.+t, -1.]), np.array([1.-t, 1.])) == -D(2)**-90
        assert precise_dot(np.array([2.**-800]), np.array([2.**-800])) == D(2)**-1600


def test_gauss_band_matches_exact_polynomial_and_energy_partition():
    a = np.geomspace(.001, 4., 25)
    r = np.arange(1., 26.)
    v = r * .125
    data = band(sparse.diags(a), v, r, 4., 8)
    np.testing.assert_allclose(data["low"], (v*v)@((1.-a/4.)**12)/(r@r), rtol=5e-14)
    np.testing.assert_allclose(sum(data[k] for k in ("low","middle","high")), 1./64., rtol=5e-14)


def test_pcg_preserves_anchor_and_reports_original_residual():
    x = np.zeros(2)
    rows = list(trajectory(sparse.diags([1., 2.]), np.array([3., 4.]), x, 5., np.array([1., 2.]), 24))
    assert [(r["k"], r["q_b"]) for r in rows] == [(0, 1.), (1, 0.)]
    np.testing.assert_array_equal(x, [0., 0.])
