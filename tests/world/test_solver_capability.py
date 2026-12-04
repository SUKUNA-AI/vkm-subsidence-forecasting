import numpy as np
import pytest
from scipy import sparse

from vkm_world.representations.world0.solver_capability import (
    CholeskyBinding,
    classify,
    fixed_block_jacobi,
    fixed_jacobi,
    iterative_operator,
    matrix_fingerprint,
    solve,
)


def direct(matrix):
    return lambda rhs: np.linalg.solve(matrix, rhs)


def test_positive_diagonal_indefinite_uses_minres():
    a = np.array([[1.0, 2.0], [2.0, 1.0]])
    rhs = np.array([3.0, 1.0])
    capability = classify(a)
    assert capability.method == "MINRES"
    assert capability.eigenvalues == (-1.0, 3.0)
    result = solve(a, capability, rhs, direct=direct(a))
    assert result.method == "MINRES"
    assert result.fallback is None
    np.testing.assert_allclose(result.value, direct(a)(rhs), atol=1e-12)
    with pytest.raises(ValueError, match="fixed operator-bound"):
        solve(a, capability, rhs, direct=direct(a), preconditioner=fixed_jacobi(a))


@pytest.mark.parametrize("a", [np.diag([1.0, 0.0]), np.diag([1.0, 1e-14])])
def test_singular_and_near_null_fail_closed(a):
    assert classify(a).system_class == "NEAR_NULL"
    rhs = np.array([1.0, 0.0])
    result = solve(a, classify(a), rhs, direct=lambda value: np.array([value[0], 0.0]))
    assert result.method == "AUTHORITATIVE_DIRECT"


def test_fixed_block_preconditioner_reuses_original_coordinates():
    a = np.array([[5.0, 1.0, 0.0], [1.0, 4.0, 1.0], [0.0, 1.0, 3.0]])
    rhs = np.array([1.0, 2.0, 3.0])
    binding = classify(a)
    preconditioner = fixed_block_jacobi(a, [0, 0, 1])
    result = solve(a, binding, rhs, direct=direct(a), preconditioner=preconditioner)
    assert result.method == "PCG"
    assert result.relative_residual < 1e-10
    np.testing.assert_allclose(result.value, direct(a)(rhs), atol=1e-12)
    with pytest.raises(ValueError, match="fixed operator-bound"):
        solve(a, binding, rhs, direct=direct(a), preconditioner=lambda x: x * x)


def test_nonconvergence_falls_back_to_original_rhs_and_checks_its_result():
    matrix = np.array([[5.0, 1.0, 0.0], [1.0, 4.0, 1.0], [0.0, 1.0, 3.0]])
    rhs = np.array([1.0, 2.0, 3.0])
    seen = []

    def oracle(b):
        seen.append(b.copy())
        response = direct(matrix)(b)
        b[:] = np.nan
        return response

    result = solve(matrix, classify(matrix), rhs, direct=oracle, maxiter=1)
    assert result.method == "AUTHORITATIVE_DIRECT"
    np.testing.assert_array_equal(seen, [rhs])
    np.testing.assert_array_equal(rhs, [1.0, 2.0, 3.0])
    with pytest.raises(RuntimeError, match="unchanged gate"):
        solve(matrix, classify(matrix), rhs, direct=np.zeros_like, maxiter=1)


def test_native_factor_binding_rejects_mismatched_hash_dt_and_material_asymmetry():
    a = sparse.eye(300, format="csr")

    def evidence(matrix, *, error=5e-14):
        return CholeskyBinding(matrix_fingerprint(matrix), "a" * 64, "b" * 64, "c" * 64, 17,
                               matrix.shape, 0.01, error, 1e-10)

    assert classify(a, cholesky=evidence(a), dt_s=18).method == "DIRECT"
    assert classify(a * 2, cholesky=evidence(a), dt_s=17).method == "DIRECT"
    assert classify(a, cholesky=evidence(a, error=0.1), dt_s=17).method == "DIRECT"
    nonsym = a + sparse.csr_matrix(([1e-3], ([0], [1])), shape=a.shape)
    assert classify(nonsym, cholesky=evidence(nonsym), dt_s=17).system_class == "NONSYMMETRIC"
    rounded = a + sparse.csr_matrix(([1e-17], ([0], [1])), shape=a.shape)
    assert classify(rounded).method == "DIRECT"
    cap = classify(rounded, cholesky=evidence(rounded), dt_s=17)
    assert cap.method == "PCG" and 0 < cap.symmetric_part_defect < 1e-16
    symmetric = iterative_operator(rounded, cap)
    assert (symmetric - symmetric.T).nnz == 0


def test_large_unknown_class_does_not_choose_cg():
    a = sparse.block_diag([[[1.0, 2.0], [2.0, 1.0]]] * 151, format="csr")
    assert classify(a).system_class == "SYMMETRIC_UNQUALIFIED"


def test_iterative_and_direct_routes_obey_same_acceptance_callback():
    a = np.array([[4.0, 1.0], [1.0, 4.0]])
    calls = []

    def accept(x):
        calls.append(x)
        return len(calls) == 2

    result = solve(a, classify(a), [1.0, 2.0], direct=direct(a), accept=accept)
    assert result.method == "AUTHORITATIVE_DIRECT"
    assert len(calls) == 2
    np.testing.assert_allclose(calls[0], calls[1], atol=1e-12)


def test_imaginary_inputs_cannot_be_discarded_by_the_real_contract():
    a = np.eye(2)
    with pytest.raises(ValueError, match="RHS must be real"):
        solve(a, classify(a), np.array([1.0, 3j]), direct=direct(a))
    with pytest.raises(ValueError, match="solution must be real"):
        solve(np.triu(np.ones((2, 2))), classify(np.triu(np.ones((2, 2)))), [1.0, 2.0],
              direct=lambda _: np.array([1.0, 2j]))
