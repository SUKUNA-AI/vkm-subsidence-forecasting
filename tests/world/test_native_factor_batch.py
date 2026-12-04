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
