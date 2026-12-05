"""Controls for columnwise convergence and final original-system admission."""

import numpy as np
import pytest
from scipy import sparse

torch = pytest.importorskip("torch")

from vkm_world.representations.world0.batched_native_pcg import solve, verify_original


def test_fp64_batch_checks_every_column_in_the_original_system():
    matrix = sparse.csr_matrix([[8.0, -2.0], [-2.0, 3.0]])
    scaled_matrix = torch.from_numpy(matrix.toarray())
    rhs = np.array([[0.0, 0.1, 200.0], [0.0, -0.5, 1.0]])
    result = solve(
        lambda values: scaled_matrix @ values, lambda values: values,
        torch.from_numpy(rhs), check_every=1, replace_every=8, max_iterations=16,
    )
    reference = np.linalg.solve(matrix.toarray(), rhs)
    original = verify_original(matrix, rhs, result.solution.numpy(), reference, np.eye(2))
    assert result.iterations[0] == 0
    assert result.reason == ["target", "target", "target"]
    assert original["accepted"] == [True, True, True]


def test_negative_curvature_leaves_the_trial_ineligible():
    rhs = torch.ones((2, 1), dtype=torch.float64)
    result = solve(lambda values: -values, lambda values: values, rhs, check_every=1, replace_every=2)
    assert result.reason == ["curvature_or_preconditioner_breakdown"]
    assert result.scaled_true_relative_residual == [1.0]
