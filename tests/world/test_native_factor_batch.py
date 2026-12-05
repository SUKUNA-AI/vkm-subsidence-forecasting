import numpy as np
import pytest

from vkm_world.representations.world0.native_factor_batch import NativeFactorBatch


def test_native_factor_permutation_scaling_and_multiple_right_hand_sides():
    lower = np.array([[3.0, 0.0], [-1.0, 2.0]])
    permutation = [1, 0]
    scale = np.array([3.0, 0.25])
    factor = NativeFactorBatch(lower, permutation, scale)
    matrix = np.zeros_like(lower)
    scaled = scale[permutation]
    matrix[np.ix_(permutation, permutation)] = (lower @ lower.T) / np.outer(scaled, scaled)
    rhs = np.array([[1.0, 3.0, -4.0], [2.0, -5.0, 2.0]])
    expected = np.linalg.solve(matrix, rhs)
    np.testing.assert_allclose(factor.solve(rhs), expected, atol=1e-14)
    np.testing.assert_allclose(factor.solve(rhs[:, 0]), expected[:, 0], atol=1e-14)


def test_native_factor_rejects_repeated_coordinates_and_incompatible_loads():
    with pytest.raises(ValueError, match="native Cholesky"):
        NativeFactorBatch(np.eye(2), [0, 0], [1.0, 1.0])
    factor = NativeFactorBatch(np.eye(2), [0, 1], [1.0, 1.0])
    with pytest.raises(ValueError, match="RHS rows"):
        factor.solve(np.ones((3, 2)))
    with pytest.raises(ValueError, match="Finite real RHS"):
        factor.solve([1.0, float("nan")])


def test_compact_factor_shares_storage_without_mutating_factor_or_rhs():
    from concurrent.futures import ThreadPoolExecutor

    from scipy import sparse

    lower = sparse.csc_matrix([[3.0, 0.0, 0.0], [-1.0, 2.0, 0.0], [1.0, 0.5, 2.0]])
    permutation = [2, 0, 1]
    scale = [1.0, 2.0, 3.0]
    factor = NativeFactorBatch(lower, permutation, scale, compact=True)
    fast = NativeFactorBatch(lower, permutation, scale)
    rhs = np.arange(12.0).reshape(3, 4) + 1.0
    before = factor.lower.data.copy()
    supplied = rhs.copy()
    assert np.shares_memory(factor.lower.data, factor.upper.data)
    assert not np.shares_memory(factor.lower.data, lower.data)
    with ThreadPoolExecutor(max_workers=2) as pool:
        outputs = list(pool.map(factor.solve, (rhs, rhs[:, 0], rhs)))
    for result, load in zip(outputs, (rhs, rhs[:, 0], rhs), strict=True):
        np.testing.assert_allclose(result, fast.solve(load), atol=1e-14)
    np.testing.assert_array_equal(factor.lower.data, before)
    np.testing.assert_array_equal(rhs, supplied)


def test_factor_rejects_an_upper_entry_or_missing_diagonal():
    with pytest.raises(ValueError, match="native Cholesky"):
        NativeFactorBatch([[2.0, 0.5], [1.0, 2.0]], [0, 1], [1.0, 1.0])
    with pytest.raises(ValueError, match="native Cholesky"):
        NativeFactorBatch([[0.0, 0.0], [1.0, 2.0]], [0, 1], [1.0, 1.0])
