"""Controls for the native fixed-step sensitivity routines."""

import numpy as np
from scipy import sparse

from vkm_world.representations.world0.native_sensitivity import (
    maxwell_alpha_change,
    shifted_correction,
    solve_adjoint,
)


def test_adjoint_refinement_checks_the_transpose_in_original_coordinates():
    matrix = sparse.csr_matrix([[7.0, -2.0], [-2.0, 3.0]])
    goals = np.array([[1.0, -2.0], [1.0, 0.0]])

    def inexact_inverse(rhs):
        return 0.997 * np.linalg.solve(matrix.toarray(), rhs)

    response, initial, defect = solve_adjoint(matrix.T, inexact_inverse, goals, tolerance=1e-8)
    assert np.all(initial > 1e-4)
    assert np.all(defect <= 1e-8)
    np.testing.assert_allclose(matrix.T @ response, goals, atol=1e-8, rtol=0.0)


def test_shifted_maxwell_balance_and_memory_match_independent_reassembly():
    stiffness = sparse.csr_matrix([[9.0, -1.0], [-1.0, 6.0]])
    memory = sparse.csr_matrix([[4.0, -0.5], [-0.5, 2.0]])
    fixed_load = np.array([3.0, -2.0])
    prior = np.array([-0.2, 0.7])
    prior_q = np.array([-0.1, 0.5])
    rate, dt = 0.015, 10.0

    def independently_assemble(time):
        alpha = 1.0 / (1.0 + rate * time)
        effective = stiffness - (1.0 - alpha) * memory
        rhs = effective @ prior - alpha * (memory @ prior_q) - fixed_load
        correction = np.linalg.solve(effective.toarray(), rhs)
        updated_u = prior - correction
        updated_q = alpha * prior_q + (1.0 - alpha) * updated_u
        return effective, updated_u, updated_q

    matrix, u0, q0 = independently_assemble(dt)
    axis = memory @ (u0 - prior_q)
    for shift in (-0.3, 0.3):
        weight = maxwell_alpha_change(rate, dt, shift)
        correction, residual = shifted_correction(
            matrix, memory, lambda rhs: np.linalg.solve(matrix.toarray(), rhs),
            weight * axis, weight, tolerance=1e-13,
        )
        _, moved_u, moved_q = independently_assemble(dt + shift)
        beta = 1.0 - 1.0 / (1.0 + rate * dt) - weight
        np.testing.assert_allclose(u0 - correction, moved_u, atol=1e-13, rtol=0.0)
        np.testing.assert_allclose(
            q0 - weight * (u0 - prior_q) - beta * correction, moved_q, atol=1e-13, rtol=0.0,
        )
        assert residual <= 1e-13
