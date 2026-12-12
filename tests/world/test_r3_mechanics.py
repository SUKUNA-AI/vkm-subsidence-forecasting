"""Synthetic CPU witnesses for the opt-in R3 solver."""

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy import sparse
from scipy.linalg import block_diag
from scipy.optimize import nnls

from vkm_world.representations.world0.pse_block import PackedBlockMechanics
from vkm_world.representations.world0.pse_decoder import PhysicalDecoder
from vkm_world.representations.world0.pse_features import FiberLayout
from vkm_world.representations.world0.r3_mechanics import R3Mechanics, build_r3_global
from vkm_world.representations.world0.solver_capability import classify, matrix_fingerprint


def packed(a):
    layout = FiberLayout(("A", "B", "C"), np.array([0, 2, 4, 6]), np.arange(4))
    lift = sparse.diags([1., .3, 5., 2., .7, 4.], format="csr")
    protected = sparse.csr_matrix(np.eye(6)[:, :2] @ np.diag([1., 3.]))
    decoder = PhysicalDecoder(a, matrix_fingerprint(a), layout, lift, protected)
    return PackedBlockMechanics(decoder, coarse_rank=2)


def fixture():
    matrix = sparse.diags((np.ones(5), np.arange(3., 9.), np.ones(5)), (-1, 0, 1), format="csr")
    coarse = sparse.csr_matrix([[0., 0., 1., 3., 0., 2.]]).T
    return matrix, packed(matrix), coarse


def test_device_exports_are_isolated_and_factor_the_protected_union():
    a, mechanics, coarse = fixture()
    action = build_r3_global(mechanics, classify(a), coarse)
    z, lower = action.basis, action.lower
    assert sparse.isspmatrix_csr(z)
    assert z.shape == (6, 3)
    assert not any(arr.flags.writeable for arr in (z.data, z.indices, z.indptr, lower))
    expected = sparse.hstack((mechanics.decoder.protected, coarse)).toarray()
    expected /= np.sqrt(np.diag(expected.T @ a @ expected))
    assert_allclose(z.toarray(), expected)
    assert_allclose(lower @ lower.T, expected.T @ a @ expected)
    assert_allclose(lower, np.tril(lower))
    z.data = np.zeros_like(z.data)
    assert_allclose(action.basis.toarray(), expected)


def test_refuse_dependent_non_spd_stale_and_large_unions_before_dense_gram():
    a, mechanics, coarse = fixture()
    cap = classify(a)
    for extra in (mechanics.decoder.protected, sparse.hstack([coarse, coarse])):
        with pytest.raises(ValueError, match="dependent"):
            build_r3_global(mechanics, cap, extra)
    with pytest.raises(ValueError, match="SPD"):
        build_r3_global(mechanics, classify(-a), coarse)
    with pytest.raises(ValueError, match="capability"):
        build_r3_global(mechanics, classify(2 * a), coarse)
    with pytest.raises(ValueError, match="small sparse"):
        build_r3_global(mechanics, cap, sparse.csr_matrix((6, 5998)))


def test_decomposition_matches_dense_reference_at_nonzero_stage():
    a, mechanics, coarse = fixture()
    model = R3Mechanics(mechanics, classify(a), coarse)
    rng = np.random.default_rng(312)
    b, x, delta = rng.normal(size=(3, 6))
    result = model.decompose(b, x, delta)
    z = model.basis.toarray()
    a = a.toarray()
    s = block_diag(*(np.linalg.inv(a[i:i+2, i:i+2]) for i in range(0, 6, 2)))

    def inverse(basis):
        return basis @ np.linalg.solve(basis.T @ a @ basis, basis.T)

    r = b - a @ x
    q = inverse(z)
    p = inverse(z[:, :2]) @ r
    h = np.eye(6) - q @ a
    g, local = q @ r - p, h @ s @ h.T @ r
    rays = np.column_stack((local + h @ delta, g))
    weights, _ = nnls(a @ rays, r - a @ p)
    raw, guard = p + rays.sum(axis=1), p + rays @ weights
    for actual, expected in zip((result.r, result.p, result.g, result.local, result.h_delta,
                                 result.raw, result.guard, result.weights),
                                (r, p, g, local, h @ delta, raw, guard, weights), strict=True):
        assert_allclose(actual, expected, atol=1e-13)
    for d, q_value, R_value in ((raw, result.q_raw, result.R_raw), (guard, result.q_guard, result.R_guard)):
        assert_allclose(z[:, :2].T @ (r - a @ d), 0., atol=1e-13)
        assert_allclose(q_value, np.linalg.norm(r - a @ d) / np.linalg.norm(r))
        assert_allclose(R_value, np.linalg.norm(r - a @ d) / np.linalg.norm(b))
    assert_allclose(z.T @ a @ result.local, 0., atol=1e-13)
    assert_allclose(z.T @ a @ result.h_delta, 0., atol=1e-13)


def test_automatic_sparse_compression_and_undefined_ratios():
    a, mechanics, _ = fixture()
    model = R3Mechanics(mechanics, classify(a))
    assert model.basis.shape == (6, 3)
    zero = np.zeros(6)
    result = model.decompose(zero, zero)
    assert result.q_raw is result.q_guard is result.R_raw is result.R_guard is None
    assert result.weights == (0., 0.)
    assert_allclose(result.guard, zero)
