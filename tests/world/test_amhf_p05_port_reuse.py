"""Controls for adopting exact native factors through bounded physical ports."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from vkm_world.representations.world0.scoped_ports import AdaptivePortRank, BorderedPortResponse, GoalAudit, PhysicalPorts
from vkm_world.representations.world0.signed_ports import SignedPortUpdate


def system(size):
    q = np.random.default_rng(411).normal(size=(size, size))
    return q.T @ q + 2 * np.eye(size)


def test_bordered_schur_batch_and_matching_factor_restriction():
    matrix = system(9)
    internal = np.array([3, 5, 6, 8])
    outside = np.setdiff1d(np.arange(9), internal)
    matrix[np.ix_(internal[:2], internal[2:])] = 0.
    matrix[np.ix_(internal[2:], internal[:2])] = 0.
    matrix += 10. * np.eye(9)
    full = csr_matrix(matrix)
    ports = PhysicalPorts(full, internal, [np.array([0, 1]), np.array([2, 3])])
    old = matrix[np.ix_(outside, outside)]
    rhs = np.random.default_rng(114).normal(size=(9, 6))
    reused = BorderedPortResponse(ports, csr_matrix(old), lambda x: np.linalg.solve(old, x), 3)
    witness = np.linalg.solve(matrix, rhs)
    np.testing.assert_allclose(reused.solve(rhs), witness, rtol=0., atol=1e-14)
    np.testing.assert_allclose(ports.restricted_factor(lambda x: np.linalg.solve(matrix, x), rhs), witness,
                               rtol=0., atol=1e-14)


def test_reject_interacting_physical_groups_and_wrong_prior():
    matrix = system(8)
    with pytest.raises(ValueError, match='share a coupling'):
        PhysicalPorts(csr_matrix(matrix), [4, 5, 6, 7], [[0, 1], [2, 3]])
    ports = PhysicalPorts(csr_matrix(matrix), [4, 5, 6, 7], [[0, 1, 2, 3]])
    with pytest.raises(ValueError, match='exact augmented exterior'):
        BorderedPortResponse(ports, csr_matrix(matrix[:4, :4] + np.eye(4)), np.asarray)


def test_signed_native_update_does_not_invert_singular_signed_form():
    matrix = system(9)
    removal = np.zeros_like(matrix)
    removal[:5, :5] = np.diag([0.1, 0., -0.5, 0., 0.3])
    current = matrix - removal
    solve_old = lambda load: np.linalg.solve(matrix, load)
    update = SignedPortUpdate(csr_matrix(matrix), csr_matrix(current), csr_matrix(removal), solve_old)
    rhs = np.random.default_rng(114).normal(size=(9, 6))
    witness = np.linalg.solve(current, rhs)
    assert update.setup['ports'] == 3
    assert update.setup['update_eigenvalue_min'] < 0 < update.setup['update_eigenvalue_max']
    np.testing.assert_allclose(update.solve(rhs), witness, atol=1e-14, rtol=0.)
    np.testing.assert_allclose(update.update_solutions(solve_old(rhs)), witness, atol=1e-14, rtol=0.)
    outside = current.copy()
    outside[8, 8] -= 0.003
    with pytest.raises(ValueError, match='outside the signed provenance'):
        SignedPortUpdate(csr_matrix(matrix), csr_matrix(outside), csr_matrix(removal), solve_old)


def test_original_residual_rejects_bad_rank_despite_unchanged_goal():
    original = np.eye(6)
    removal = np.diag([0.1, 0.2, 0.03, 0., 0., 0.])
    current = original - removal
    goal = np.eye(6)[-1:]
    oracle = np.linalg.solve(current, goal.T)
    response = SignedPortUpdate(csr_matrix(original), csr_matrix(current), csr_matrix(removal), np.copy)
    audit = GoalAudit(csr_matrix(current), csr_matrix(goal), oracle, 1e-8, 1e-10, 0., 0.)
    adaptive = AdaptivePortRank(response, audit, (0, 1, 2, 3), dwell=2)
    actual = adaptive.solve(np.ones(6))
    observed = adaptive.calls[-1]
    assert observed['rank'] == 3
    assert all(row['dual_goal_max_m'] == 0. for row in observed['trials'])
    assert any(not row['passed'] and row['relative_residual'] > 1e-10 for row in observed['trials'])
    np.testing.assert_allclose(current @ actual, np.ones(6), atol=1e-14, rtol=0.)


def test_dual_rejects_sensitive_objective_below_original_residual_limit():
    matrix = csr_matrix(np.diag([1e-8, 1.]))
    goals = csr_matrix([[1., 0.]])
    audit = GoalAudit(matrix, goals, np.array([[1e8], [0.]]), 1e-8, 1e-10, 0., 0.)
    result = audit.check(np.array([1e-8, 1.]), np.array([0.999, 1.]))
    assert result['relative_residual'] < audit.residual_tolerance
    assert result['dual_goal_max_m'] > audit.goal_tolerance
    assert not result['passed']
