"""Synthetic covariance, adjoint and baseline controls for observation operators."""
import numpy as np
import pytest

from vkm_world.observations.operators import (
    baseline_metrics,
    covariance_whitener,
    difference_covariance,
    gnss,
    triangle_weights,
)


FRAME = {"frame_id": "synthetic_ENU", "observation_frame_id": "synthetic_ENU"}


def test_reference_differencing_covariance_and_full_rank_whitening():
    covariance = np.array([[4., 1., 0.], [1., 3., .5], [0., .5, 2.]])
    design = np.array([[1., -1., 0.], [0., 1., -1.]])
    actual = difference_covariance(covariance, design)
    np.testing.assert_allclose(actual, design @ covariance @ design.T, rtol=0, atol=1e-15)
    whitener = covariance_whitener(actual, expected_rank=2)
    np.testing.assert_allclose(whitener @ actual @ whitener.T, np.eye(2), rtol=0, atol=2e-15)
    rng = np.random.default_rng(20261202)
    sample = rng.normal(size=2)
    whitened = whitener @ sample
    assert whitened @ whitened == pytest.approx(sample @ np.linalg.solve(actual, sample))


def test_covariance_rejects_indefinite_asymmetric_and_unresolved_rank():
    with pytest.raises(ValueError, match="positive semidefinite"):
        difference_covariance(np.diag([1., -1.]), np.eye(2))
    with pytest.raises(ValueError, match="symmetric"):
        covariance_whitener(np.array([[1., 2.], [0., 1.]]))
    with pytest.raises(ValueError, match="Full-rank"):
        covariance_whitener(np.diag([1., 0.]))
    with pytest.raises(ValueError, match="declared rank"):
        covariance_whitener(np.eye(2), expected_rank=1)


@pytest.mark.parametrize("scale", [1e-200, 1e-6, 1., 1e6, 1e200])
def test_covariance_rank_and_whitening_are_invariant_to_units(scale):
    covariance = scale * np.diag([2., 1e-12])
    whitener = covariance_whitener(covariance, expected_rank=2)
    np.testing.assert_allclose(whitener @ covariance @ whitener.T, np.eye(2), atol=2e-15)
    with pytest.raises(ValueError, match="positive semidefinite"):
        covariance_whitener(scale * np.diag([2., -1e-12]))


def test_linear_observation_adjoint_and_rigid_mode():
    nodes = np.array([[0., 0.], [2., 0.], [0., 2.]])
    weights, _ = triangle_weights(nodes, [[0, 1, 2]], [[.25, .5], [1., .25]])
    baseline = np.zeros((3, 3))
    increments = np.arange(9, dtype=float).reshape(3, 3) / 100
    field = np.stack((baseline, increments))

    def observe(vector):
        return gnss(np.stack((baseline, vector.reshape(3, 3))), weights, 1, 0,
                    model_to_enu=np.eye(3), **FRAME).ravel()

    rng = np.random.default_rng(19)
    x = rng.normal(size=9)
    y = rng.normal(size=6)
    forward = observe(x)
    adjoint = np.column_stack([observe(np.eye(9)[i]) for i in range(9)])
    assert np.vdot(y, forward) == pytest.approx(np.vdot(adjoint.T @ y, x), rel=2e-15, abs=2e-15)
    rigid = np.tile([3., -2., 7.], (3, 1))
    rigid_pair = gnss(np.stack((rigid, rigid)), weights, 1, 0,
                      model_to_enu=np.eye(3), **FRAME).ravel()
    np.testing.assert_allclose(rigid_pair, np.zeros(6), atol=2e-15)


def test_synthetic_baseline_metrics_and_increment_shape():
    observed = np.array([1., -2., 4.])
    predicted = np.array([1.5, -1., 2.])
    result = baseline_metrics(predicted, observed, unit="m",
                              predicted_increments=[.1, .2], observed_increments=[.4, -.2])
    assert result["values"]["residual_convention"] == "predicted_minus_observed"
    assert result["values"]["bias"] == pytest.approx(-1. / 6.)
    assert result["values"]["mae"] == pytest.approx(7. / 6.)
    assert result["values"]["rmse"] == pytest.approx(np.sqrt(7. / 4.))
    assert result["values"]["max_abs"] == pytest.approx(2.)
    assert result["increments"]["count"] == 2
    assert result["increments"]["bias"] == pytest.approx(.05)
    assert result["increments"]["mae"] == pytest.approx(.35)
    assert result["increments"]["rmse"] == pytest.approx(np.sqrt(.125))
    with pytest.raises(ValueError, match="physical unit"):
        baseline_metrics(predicted, observed, unit="")
    with pytest.raises(ValueError, match="increments"):
        baseline_metrics(predicted, observed, unit="m", predicted_increments=[1.])
    with pytest.raises(ValueError, match="matching finite"):
        baseline_metrics(predicted, observed, unit="m",
                         predicted_increments=[1.], observed_increments=[1., 2.])


def test_exact_epoch_discontinuity_is_not_interpolated():
    from vkm_world.observations.operators import exact_epoch_index
    with pytest.raises(ValueError, match="interpolation is not implicit"):
        exact_epoch_index([0., 1., 3.], 2.)
