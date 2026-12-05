"""Independent dense witnesses and native operator identity controls."""

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy import sparse

from vkm_world.representations.world0.global_mechanics import (
    GlobalAction,
    native_operator_digest,
)
from vkm_world.representations.world0.solver_capability import classify, fixed_jacobi


def fixture():
    rng = np.random.default_rng(10807)
    block = rng.normal(size=(9, 9))
    matrix = block.T @ block + 0.3 * np.eye(9)
    z = rng.normal(size=(9, 3))
    return rng, matrix, z


@pytest.mark.parametrize("balanced", [False, True])
def test_native_two_level_action_matches_independent_dense_proof(balanced):
    rng, matrix, z = fixture()
    csr = sparse.csr_matrix(matrix)
    action = GlobalAction(
        csr, classify(csr), sparse.csr_matrix(z),
        base=fixed_jacobi(csr), balanced=balanced,
    )
    q = z @ np.linalg.solve(z.T @ matrix @ z, z.T)
    b = np.diag(1 / np.diag(matrix))
    complement = np.eye(len(matrix)) - q @ matrix
    wanted = q + complement @ b @ complement.T if balanced else q + b
    observed = action.as_preconditioner().operator @ np.eye(len(matrix))
    assert_allclose(observed, wanted, atol=1e-12)
    assert np.linalg.eigvalsh(observed)[0] > 0
    assert_allclose(action.project(z[:, 0], operator_sha256=action.operator_sha256), z[:, 0])
    u = rng.normal(size=len(matrix))
    projected = action.project(u, operator_sha256=action.operator_sha256)
    assert_allclose(z.T @ matrix @ (u - projected), 0, atol=1e-12)


def test_coarse_only_has_no_pcg_admission_and_checks_stale_operator():
    rng, matrix, z = fixture()
    csr = sparse.csr_matrix(matrix)
    action = GlobalAction(csr, classify(csr), z)
    rhs = rng.normal(size=len(matrix))
    assert_allclose(
        action(rhs, operator_sha256=action.operator_sha256),
        z @ np.linalg.solve(z.T @ matrix @ z, z.T @ rhs),
    )
    changed = sparse.csr_matrix(matrix + 0.1 * np.eye(len(matrix)))
    with pytest.raises(ValueError, match="identity mismatch"):
        action(rhs, operator_sha256=native_operator_digest(changed))
    with pytest.raises(ValueError, match="singular"):
        action.as_preconditioner()
    with pytest.raises(ValueError, match="same operator"):
        GlobalAction(csr, classify(csr), z, base=fixed_jacobi(changed))


def test_dependent_basis_and_indefinite_operator_are_rejected():
    _, matrix, z = fixture()
    csr = sparse.csr_matrix(matrix)
    with pytest.raises(ValueError, match="dependent"):
        GlobalAction(csr, classify(csr), np.column_stack((z, z[:, 0])))
    indefinite = sparse.diags([-1.0, 2.0, 3.0], format="csr")
    with pytest.raises(ValueError, match="SPD capability"):
        GlobalAction(indefinite, classify(indefinite), np.ones((3, 1)))


def test_explicit_csr_zeros_remain_part_of_native_identity():
    matrix = sparse.csr_matrix(([1.0, 0.0, 2.0], [0, 1, 1], [0, 2, 3]), shape=(2, 2))
    clean = matrix.copy()
    clean.eliminate_zeros()
    assert native_operator_digest(matrix) != native_operator_digest(clean)
