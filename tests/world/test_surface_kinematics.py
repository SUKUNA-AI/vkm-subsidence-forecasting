import numpy as np
import pytest

from vkm_world.observations.surface import surface_kinematics


def test_surface_kinematics_matches_piecewise_affine_field_and_weak_curvature():
    xy = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
    x, y = xy.T
    z = -1e-3 * (2*x + 3*y + np.maximum(x-y, 0.))
    displacement = np.column_stack((1e-4*(2*x+3*y), 1e-4*(-x+4*y), z))
    actual = surface_kinematics(xy, [[0, 1, 2], [0, 2, 3]], displacement)
    np.testing.assert_array_equal(actual["settlement_m"], -z)
    np.testing.assert_allclose(actual["slope_xy"], 1e-3*np.array([[3., 2.], [2., 3.]]))
    expected_strain = 1e-4*np.array([[2., 1.], [1., 4.]])
    np.testing.assert_allclose(actual["horizontal_strain"], [expected_strain, expected_strain])
    np.testing.assert_array_equal(actual["interior_edges"], [[0, 2]])
    np.testing.assert_allclose(actual["integrated_laplacian_m"], [2e-3])

    swapped = surface_kinematics(xy, [[0, 2, 3], [0, 1, 2]], displacement)
    np.testing.assert_array_equal(swapped["interior_edges"], actual["interior_edges"])
    np.testing.assert_allclose(swapped["integrated_laplacian_m"], actual["integrated_laplacian_m"])


def test_surface_kinematics_rejects_overlapping_and_degenerate_faces():
    xy = np.array([[0., 0.], [1., 0.], [1., 1.], [.5, 0.]])
    u = np.zeros((4, 3))
    with pytest.raises(ValueError, match="opposite sides"):
        surface_kinematics(xy, [[0, 1, 2], [0, 1, 2]], u)
    with pytest.raises(ValueError, match="positive signed area"):
        surface_kinematics(xy, [[0, 1, 3]], u)
