import numpy as np
import pytest

from vkm_world.observations.pl12 import (
    DEVELOPMENT_YEARS,
    STATION_IDS,
    ProfileBinding,
    development_matrix,
    profile_baselines,
    profile_increment,
    profile_increment_adjoint,
    profile_increment_covariance,
)


def test_observation_sign_frame_support_and_adjoint():
    stations = np.array([[0.2, 0.1], [0.6, 0.1], [0.1, 0.6]])
    kwargs = dict(station_ids=("a", "b", "c"), model_frame_id="F", station_frame_id="F",
                  station_xy_m=stations)
    origin = ProfileBinding.from_surface(xy_m=[[0, 0], [1, 0], [0, 1]], triangles=[[0, 1, 2]], **kwargs)
    current = ProfileBinding.from_surface(xy_m=[[0, 0], [2, 0], [0, 2]], triangles=[[0, 1, 2]], **kwargs)
    u0 = np.zeros((3, 3))
    u0[:, 2] = [8, 8, 8]
    ut = np.zeros((3, 3))
    ut[:, 2] = [12, 8, 12]
    predicted = profile_increment(current, origin, ut, u0, state_frame_id="F", unit="m")
    expected = 2 * (stations[:, 0] - stations[:, 0].mean())
    np.testing.assert_allclose(predicted, expected, atol=1e-14)
    residual = np.array([3, -1, 4])
    end_adjoint, start_adjoint = profile_increment_adjoint(current, origin, residual)
    assert residual @ predicted == pytest.approx(end_adjoint @ ut[:, 2] + start_adjoint @ u0[:, 2])
    with pytest.raises(ValueError, match="frame"):
        profile_increment(current, origin, ut, u0, state_frame_id="UNKNOWN", unit="m")
    with pytest.raises(ValueError, match="outside"):
        ProfileBinding.from_surface(xy_m=[[0, 0], [0.1, 0], [0, 0.1]], triangles=[[0, 1, 2]], **kwargs)


def test_increment_covariance_retains_rank_and_removes_common_offsets():
    centered_covariance = profile_increment_covariance(np.eye(6), 3)
    np.testing.assert_allclose(centered_covariance @ np.ones(3), 0.0, atol=1e-14)
    np.testing.assert_allclose(np.linalg.eigvalsh(centered_covariance), [0, 2, 2], atol=1e-14)
    shared = np.vstack((np.eye(3), np.eye(3)))
    np.testing.assert_allclose(profile_increment_covariance(shared @ shared.T, 3), 0.0, atol=1e-14)


def test_direct_profile_binding_validates_and_freezes_support():
    with pytest.raises(ValueError, match="frame"):
        ProfileBinding(("a", "b"), "UNKNOWN", np.eye(2))
    with pytest.raises(ValueError, match="constant"):
        ProfileBinding(("a", "b"), "F", np.ones((2, 2)))
    with pytest.raises(ValueError, match="align"):
        ProfileBinding(("a", "b", "c"), "F", np.eye(2))
    source = np.eye(2)
    binding = ProfileBinding(["a", "b"], "F", source)
    source[:] = 0
    np.testing.assert_array_equal(binding.weights, np.eye(2))
    with pytest.raises(ValueError, match="WRITEABLE"):
        binding.weights.flags.writeable = True


def test_development_only_baselines_are_invariant_to_datum_shifts():
    slope = np.arange(len(STATION_IDS), dtype=float) / 1000.0
    rows = [dict(role="DEVELOPMENT", station_id=station, epoch_year=year,
                 settlement_mm=(slope[j] * (year - 2004) + j + 10 * i) * 1000)
            for i, year in enumerate(DEVELOPMENT_YEARS) for j, station in enumerate(STATION_IDS)]
    result = profile_baselines(development_matrix(rows))
    np.testing.assert_array_equal(result["B0"], 0)
    np.testing.assert_allclose(result["B1"], np.array([3, 6])[:, None] * (slope - slope.mean()), atol=1e-14)
    with pytest.raises(ValueError, match="incomplete"):
        development_matrix(rows[:-1])
    outside = dict(rows[0], epoch_year=2007, role="EVALUATION")
    with pytest.raises(ValueError, match="non-development"):
        development_matrix(rows + [outside])
