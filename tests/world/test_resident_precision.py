from dataclasses import replace
from decimal import Decimal, localcontext
import hashlib

import numpy as np
import pytest
from scipy import sparse

from vkm_world.representations.world0.increment_precision import SplitIncrement
from vkm_world.representations.world0.resident_factor import (
    BoundFactorMatrix,
    FactorScope,
    ResidentFactorCache,
)


_SCOPE = FactorScope(*(key * 64 for key in "abcdef"), dt_s=2, event_cursor=23)
_REQUEST = dict(reservation_bytes=100, device="cpu", stream="private", backend_version="test-fp64")


class _Provider:
    def __init__(self):
        self.calls = []
        self.fail_refactor = False

    def __call__(self, matrix, request):
        self.calls.append(("build", request.width))
        return _Factor(matrix, self)


class _Factor:
    def __init__(self, matrix, provider):
        self.matrix = matrix
        self.provider = provider

    def solve(self, rhs):
        csr = sparse.csr_matrix((self.matrix.values, self.matrix.columns, self.matrix.rows))
        self.provider.calls.append(("solve", rhs.shape[1]))
        return np.linalg.solve(csr.toarray(), rhs)

    def refactor(self, matrix):
        self.provider.calls.append(("refactor", None))
        if self.provider.fail_refactor:
            raise ArithmeticError("synthetic factor failure")
        self.matrix = matrix

    def close(self):
        self.provider.calls.append(("close", None))


def test_factor_reuse_releases_old_scope_and_preserves_original_coordinates():
    a = sparse.csr_matrix([[4.0, -0.5], [1.25, 2.5]])
    scale, permutation = np.array([3., 0.125]), np.array([1, 0])
    bound = BoundFactorMatrix(a, scale=scale, permutation=permutation)
    original_bytes = b"".join(np.asarray(value, dtype).tobytes() for value, dtype in (
        (a.shape, "<i8"), (a.indptr, "<i8"), (a.indices, "<i8"), (a.data, "<f8")
    ))
    assert bound.original_sha256 == hashlib.sha256(original_bytes).hexdigest()
    with pytest.raises(ValueError, match="native step binding"):
        BoundFactorMatrix(a, expected_matrix_sha256="0" * 64)
    with pytest.raises(ValueError):
        bound.values.setflags(write=True)
    rhs = np.array([[0.5, 1.0], [-4.0, 0.25]])
    provider = _Provider()
    with ResidentFactorCache(150, provider, max_factors=2) as cache:
        original = cache.solve(bound, rhs, _SCOPE, **_REQUEST)
        again = cache.solve(bound, 3 * rhs, _SCOPE, **_REQUEST)
        np.testing.assert_allclose(a @ original.value, rhs, atol=1e-14)
        np.testing.assert_allclose(a @ again.value, 3 * rhs, atol=1e-14)
        assert original.lifecycle == "COLD_ANALYSIS_FACTOR"
        assert again.lifecycle == "FACTOR_REUSE"
        assert bound.original_sha256 != bound.numerical_sha256
        changed = cache.solve(bound, rhs, replace(_SCOPE, dt_s=3), **_REQUEST)
        assert changed.lifecycle == "COLD_ANALYSIS_FACTOR"
        assert provider.calls == [
            ("build", 2), ("solve", 2), ("solve", 2), ("close", None), ("build", 2), ("solve", 2)
        ]
    assert provider.calls[-1] == ("close", None)


def test_factor_congruence_preserves_symmetric_nonzeros_at_large_dynamic_range():
    a = sparse.csr_matrix([[1e-250, 1e-200], [1e-200, 1e250]])
    scale = np.array([1e125, 1e-125])
    bound = BoundFactorMatrix(a, scale=scale)
    result = sparse.csr_matrix((bound.values, bound.columns, bound.rows)).toarray()
    np.testing.assert_array_equal(result, result.T)
    np.testing.assert_allclose(result, [[1., 1e-200], [1e-200, 1.]], rtol=3e-16, atol=0)
    with pytest.raises(ValueError, match="nonzero FP64 range"):
        BoundFactorMatrix(a, scale=np.array([1e-200, 1e-125]))


@pytest.mark.parametrize("changed", [
    {"device": "another device"}, {"stream": "another stream"},
    {"backend_version": "new build"}, {"reservation_bytes": 125},
])
def test_factor_does_not_cross_execution_identity_or_cold_restart(changed):
    a = BoundFactorMatrix(sparse.eye(3, dtype=np.float64))
    rhs = np.ones(3)
    provider = _Provider()
    with ResidentFactorCache(150, provider) as cache:
        cache.solve(a, rhs, _SCOPE, **_REQUEST)
        solved = cache.solve(a, rhs, _SCOPE, **(_REQUEST | changed))
        assert solved.lifecycle == "COLD_ANALYSIS_FACTOR"
        solved = cache.solve(a, np.stack((rhs, rhs), axis=1), _SCOPE, **(_REQUEST | changed))
        assert solved.lifecycle == "COLD_ANALYSIS_FACTOR"
    with ResidentFactorCache(150, provider) as new_owner:
        assert new_owner.solve(a, rhs, _SCOPE, **_REQUEST).lifecycle == "COLD_ANALYSIS_FACTOR"


def test_refactor_requires_same_structure_and_discards_failed_candidate():
    provider = _Provider()
    bound = BoundFactorMatrix(sparse.eye(3, dtype=np.float64))
    changed = BoundFactorMatrix(sparse.diags([2., 4., 5.], dtype=np.float64))
    different = BoundFactorMatrix(sparse.diags([np.ones(3), np.ones(2)], [0, 1]))
    rhs = np.ones(3)
    with ResidentFactorCache(100, provider) as cache:
        cache.solve(bound, rhs, _SCOPE, **_REQUEST)
        solved = cache.solve(changed, rhs, _SCOPE, allow_refactor=True, **_REQUEST)
        assert solved.lifecycle == "NUMERIC_REFACTOR"
        np.testing.assert_allclose(solved.value, [0.5, 0.25, 0.2], atol=0)
        provider.fail_refactor = True
        with pytest.raises(ArithmeticError, match="synthetic factor failure"):
            cache.solve(bound, rhs, _SCOPE, allow_refactor=True, **_REQUEST)
        assert provider.calls[-2:] == [("refactor", None), ("close", None)]
        assert cache.solve(bound, rhs, _SCOPE, **_REQUEST).lifecycle == "COLD_ANALYSIS_FACTOR"
        assert cache.solve(different, rhs, _SCOPE, allow_refactor=True,
                           **_REQUEST).lifecycle == "COLD_ANALYSIS_FACTOR"
        altered = replace(_SCOPE, contact_sha256="0" * 64)
        assert cache.solve(different, rhs, altered, **_REQUEST).lifecycle == "COLD_ANALYSIS_FACTOR"
        cache.invalidate(altered)
        assert cache.solve(different, rhs, altered, **_REQUEST).lifecycle == "COLD_ANALYSIS_FACTOR"


def test_split_precision_sparse_work_and_exact_restart(tmp_path):
    a = np.nextafter(1., 2.)
    values = SplitIncrement(np.array([a, 1.]), np.array([0., 0.]))
    matrix = sparse.csr_matrix([[a, -(1. + 2. ** -51)]])
    exact = Decimal(2) ** -104
    mapped = values.apply_sparse(matrix)
    work_hi, work_lo = values.work(matrix.data)
    assert float(exact) == mapped.hi[0] == work_hi
    assert 0.0 == mapped.lo[0] == work_lo

    state = SplitIncrement(np.array([1e16, -1e16]), np.array([0.75, -0.25]))
    path = tmp_path / "split.npz"
    state.save(path, clock_s=20, identity="cast-and-memory")
    restored = SplitIncrement.restore(path, size=2, clock_s=20, identity="cast-and-memory")
    assert np.array_equal(restored.hi, state.hi)
    assert np.array_equal(restored.lo, state.lo)
    with pytest.raises(ValueError, match="native state clock"):
        SplitIncrement.restore(path, size=2, clock_s=19, identity="cast-and-memory")
    assert np.array_equal(state.rounded(), state.hi)
    baseline = SplitIncrement(state.hi, np.zeros(2))
    np.testing.assert_array_equal(restored.difference(baseline).rounded(), state.lo)


def test_split_ports_observation_and_memory_rhs_preserve_variation():
    base = SplitIncrement(np.array([1e16, -1e16]), np.zeros(2))
    state = SplitIncrement(base.hi, np.array([0.75, -0.5]))
    observation = sparse.csr_matrix([[1., 1.], [1., -1.]])
    direct_increment = state.difference(base).apply_sparse(observation)
    projected_increment = state.apply_sparse(observation).difference(base.apply_sparse(observation))
    np.testing.assert_array_equal(projected_increment.rounded(), [0.25, 1.25])
    np.testing.assert_array_equal(direct_increment.rounded(), projected_increment.rounded())
    np.testing.assert_array_equal(observation @ state.rounded() - observation @ base.rounded(), 0.)
    port_effort = np.array([2., 4.])
    assert direct_increment.work(port_effort) == state.difference(base).work(observation.T @ port_effort)
    stiffness = sparse.csr_matrix([[4., 1.], [1., 3.]])
    trial_memory = base.backward_euler(state, 1.)
    projected_before = base.apply_sparse(stiffness)
    rhs_difference = trial_memory.apply_sparse(stiffness).difference(projected_before)
    np.testing.assert_array_equal(rhs_difference.rounded(), [1.25, -0.375])


def test_split_sums_products_before_rounding_below_the_subnormal_floor():
    smallest = np.nextafter(0., 1.)
    first = SplitIncrement(np.full(2, smallest), np.zeros(2))
    effort = np.array([0.5, 0.5])
    assert first.work(effort) == (smallest, 0.0)
    np.testing.assert_array_equal(first.apply_sparse(sparse.csr_matrix(effort[None, :])).rounded(), [smallest])


@pytest.mark.parametrize("ratio", [0.0, 1e-30, 0.02, 4.0, 1e30])
def test_split_backward_euler_matches_independent_decimal_increment(ratio):
    memory = SplitIncrement(np.array([1e16]), np.array([0.25]))
    drive = SplitIncrement(np.array([1e16]), np.array([0.75]))
    updated = memory.backward_euler(drive, ratio)
    with localcontext() as context:
        context.prec = 100
        r = Decimal(ratio)
        actual = sum(map(Decimal, (updated.hi[0], updated.lo[0])))
        expected = Decimal("1.e16") + (Decimal("0.25") + r * Decimal("0.75")) / (1 + r)
        assert abs(actual - expected) <= Decimal("5e-17")
    if ratio == 0:
        assert updated is memory
