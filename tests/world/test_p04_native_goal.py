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
