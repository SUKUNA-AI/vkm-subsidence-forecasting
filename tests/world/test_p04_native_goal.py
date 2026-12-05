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


def test_goal_budget_preserves_evidence_kinds_and_declines_unresolved_total():
    from vkm_world.representations.world0.kernel_alignment import (
        GoalErrorTerm, assess_goal_error_budget,
    )

    budget = assess_goal_error_budget(
        "profile:C1:2004-to-2007", ("station-1", "convergence"), [0.2, 0.1],
        [GoalErrorTerm("algebraic", "CONSERVATIVE_BOUND", [0.02, 0.01]),
         GoalErrorTerm("time", "SIGNED_ESTIMATE", [-0.06, 0.03]),
         GoalErrorTerm("precision", "OBSERVED_DISCREPANCY", [0.01, 0.01])],
    )
    assert budget.conservative_bound is None
    assert budget.meets_budget is None
    assert set(budget.unresolved) == {"space", "time", "reduction", "memory", "transfer", "precision", "observation"}
    assert budget.components[1].values[0] == -0.06
    with pytest.raises(ValueError, match="nonnegative"):
        assess_goal_error_budget("x", ("point",), [1.0], [GoalErrorTerm("time", "CONSERVATIVE_BOUND", [-1.0])])
    with pytest.raises(ValueError, match="one recognised"):
        assess_goal_error_budget("x", ("point",), [1.0], [budget.components[0], budget.components[0]])


def test_goal_front_uses_end_to_end_cost_and_cannot_promote_unguarded_actions():
    from vkm_world.representations.world0.kernel_alignment import (
        GOAL_ERROR_COMPONENTS, GoalActionProfile, GoalErrorTerm, assess_goal_error_budget, goal_action_front,
    )

    def estimate(errors, scope="interval:clock"):
        return assess_goal_error_budget(
            scope, ("s", "d"), [0.23, 0.32],
            [GoalErrorTerm(name, "CONSERVATIVE_BOUND", errors if name == "time" else [0.0, 0.0])
             for name in GOAL_ERROR_COMPONENTS],
        )

    current = estimate([0.3, 0.4])
    expensive = GoalActionProfile("smaller-dt", estimate([0.11, 0.1]), 4.0, 50, 0, True)
    cheap = GoalActionProfile("higher-rank", estimate([0.2, 0.3]), 1.0, 40, 0, True)
    dominated = GoalActionProfile("dominated", estimate([0.25, 0.35]), 2.0, 42, 0, True)
    unsafe = GoalActionProfile("unsafe", estimate([0.0, 0.0]), 0.1, 0, 0, False)
    unbounded = GoalActionProfile(
        "unknown", assess_goal_error_budget("interval:clock", ("s", "d"), [0.23, 0.32], []),
        0.1, 0, 0, True,
    )
    frontier = goal_action_front(current, [expensive, cheap, dominated, unsafe, unbounded], ram_limit=64, vram_limit=0)
    assert [option.action for option, _ in frontier] == ["smaller-dt", "higher-rank"]
    assert current.meets_budget is False
    assert all(option.budget.meets_budget for option, _ in frontier)
    assert frontier[1][1] > frontier[0][1]
    with pytest.raises(ValueError, match="same scope"):
        goal_action_front(
            current, [GoalActionProfile("different", estimate([0.1, 0.1], "different"), 1.0, 0, 0, True)],
            ram_limit=1, vram_limit=0,
        )
