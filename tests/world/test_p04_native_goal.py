import numpy as np
import pytest

from vkm_world.representations.world0.kernel_alignment import linear_goal_errors


def test_existing_adjoint_solver_is_checked_against_the_original_transpose():
    matrix = np.array([[5.0, 1.0], [-2.0, 4.0]])
    rhs = np.array([3.0, 7.0])
    trial = np.array([0.3, 0.4])
    goals = np.array([[1.0, -1.0], [1.0, 1.0]])
    groups = {"first": [0], "second": [1]}

    estimate = linear_goal_errors(
        matrix, rhs, trial, goals, groups,
        adjoint_solve=lambda columns: np.linalg.solve(matrix.T, columns),
    )
    np.testing.assert_allclose(estimate.signed, goals @ (np.linalg.solve(matrix, rhs) - trial))
    with pytest.raises(ValueError, match="adjoint residual"):
        linear_goal_errors(
            matrix, rhs, trial, goals, groups,
            adjoint_solve=lambda columns: np.linalg.solve(matrix, columns),
        )
    with pytest.raises(ValueError, match="different goal support"):
        linear_goal_errors(
            matrix, rhs, trial, goals, groups,
            adjoint_solve=lambda columns: columns[:, 0],
        )


def test_batched_goal_errors_match_vector_evaluations_with_one_transpose_solve():
    matrix = np.array([[5.0, 1.0], [-2.0, 4.0]])
    rhs = np.array([[3.0, 7.0, 0.0], [1.0, 3.0, 0.0]])
    approximation = np.array([[0.3, 0.4, 0.0], [0.2, 0.1, 0.0]])
    goals = np.array([[1.0, -1.0], [1.0, 1.0]])
    groups = {"first": [0], "second": [1]}
    calls = []

    def solve(columns):
        calls.append(columns.shape)
        return np.linalg.solve(matrix.T, columns)

    block = linear_goal_errors(matrix, rhs, approximation, goals, groups, adjoint_solve=solve)
    assert calls == [(2, 2)]
    np.testing.assert_allclose(block.signed, goals @ (np.linalg.solve(matrix, rhs) - approximation))
    for case in range(rhs.shape[1]):
        single = linear_goal_errors(matrix, rhs[:, case], approximation[:, case], goals, groups)
        np.testing.assert_allclose(block.conservative[:, case], single.conservative)
        for group in groups:
            np.testing.assert_allclose(
                block.component_conservative[group][:, case], single.component_conservative[group],
            )
    assert np.all(np.abs(block.signed) <= block.conservative + 1e-14)
    with pytest.raises(ValueError, match="native coordinates and columns"):
        linear_goal_errors(matrix, rhs, approximation[:, :2], goals, groups)
