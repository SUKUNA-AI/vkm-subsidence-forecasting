import numpy as np

from vkm_world.uncertainty.p03_inverse import screen_linear_observations


def test_full_rank_bounded_trf_and_held_forecast_functional():
    result = screen_linear_observations(
        [[1.0, 1.0], [1.0, -1.0]],
        [3.0, 1.0],
        np.eye(2),
        [(0.0, 3.0), (0.0, 3.0)],
        [[2.0, 0.0]],
        band=0.25,
    )
    assert result.verdict == "NOT_RULED_OUT_YET"
    assert result.rank == 2
    assert result.null_directions_scaled.shape == (2, 0)
    np.testing.assert_allclose(result.trf_fit, [2.0, 1.0])
    np.testing.assert_allclose(result.forecast_bounds, [[3.5, 4.5]])


def test_relative_datum_and_exact_observation_retain_unidentified_parameters():
    result = screen_linear_observations(
        [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 1.0]],
        [40.0, 40.0, 1.5],
        np.diag([1.0, 1.0, 0.0]),
        [(0.0, 2.0), (0.0, 2.0), (0.5, 0.5)],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        nuisance=[[1.0], [1.0], [0.0]],
        band=0.25,
    )
    assert result.verdict == "NOT_RULED_OUT_YET"
    assert result.rank == 1
    assert result.free_parameter_indices == (0, 1)
    assert result.trf_fit is None
    np.testing.assert_allclose(abs(result.null_directions_scaled), [[1.0], [0.0]])
    np.testing.assert_allclose(result.forecast_bounds, [[0.0, 2.0], [1.0, 1.0]])


def test_exact_incompatibility_rules_out_even_when_stochastic_fit_is_possible():
    result = screen_linear_observations(
        [[1.0], [1.0]], [0.5, 3.0], np.diag([1.0, 0.0]), [(0.0, 1.0)], [[1.0]], band=1.0
    )
    assert result.verdict == "RULED_OUT"
    assert result.forecast_bounds is None
    assert result.witness is None


def test_all_observations_eliminated_by_free_datum_leaves_entire_box():
    result = screen_linear_observations(
        [[1.0]], [2.0], [[0.0]], [(0.0, 3.0)], [[1.0]], nuisance=[[1.0]], band=1.0
    )
    assert result.rank == 0
    assert result.trf_fit is None
    np.testing.assert_allclose(result.forecast_bounds, [[0.0, 3.0]])
