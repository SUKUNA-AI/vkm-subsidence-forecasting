import numpy as np
from scipy import sparse

from scripts.amhf_p12.teacher_qualification import (
    INVALID_PHYSICS, NUMERICALLY_UNRESOLVED, STRICT_TEACHER, STRICT_THRESHOLD, TeacherQualifier,
)
from vkm_world.representations.world0.native_factor_batch import NativeFactorBatch


def _qualifier(matrix, **options):
    factor = NativeFactorBatch(sparse.csc_matrix(np.linalg.cholesky(matrix)), np.arange(len(matrix)),
                               np.ones(len(matrix)))
    return TeacherQualifier(sparse.csr_matrix(matrix), factor, **options)


def test_refinement_uses_original_coordinates_for_ill_scaled_batch():
    matrix = np.array([[8., .5], [.5, 2.]])
    scale = np.diag([1e-3, 1e3])
    matrix = scale @ matrix @ scale
    rhs = np.array([[1e-16, 1e-17], [-1e-7, 8e2]])
    qualifier = _qualifier(matrix)
    solution, receipts = qualifier.qualify(rhs, np.zeros_like(rhs), physics_valid=True)
    np.testing.assert_allclose((matrix @ solution.T).T, rhs, atol=1e-27, rtol=2e-7)
    for index, certificate in enumerate(receipts):
        original = np.linalg.norm(matrix @ solution[index] - rhs[index]) / np.linalg.norm(rhs[index])
        np.testing.assert_allclose(certificate.original_relative_residual, original, atol=2e-12)
        assert certificate.status == STRICT_TEACHER
        assert certificate.initial_original_relative_residual == 1.
        assert certificate.scaled_relative_residual < STRICT_THRESHOLD
        assert certificate.componentwise_backward_error < STRICT_THRESHOLD
        assert certificate.normwise_backward_error < STRICT_THRESHOLD
        assert certificate.response_amplification > 0.
        assert certificate.cancellation_amplification > 0.
        assert certificate.scaled_response_rayleigh > 0.
        assert certificate.refinement_iterations > 0


def test_strict_gate_rejects_exact_threshold_and_accepts_neighbor():
    qualifier = _qualifier(np.eye(2), max_iterations=0)
    rhs = np.array([[0., 1.], [0., 1.]])
    initial = np.array([[-STRICT_THRESHOLD, 1.], [-np.nextafter(STRICT_THRESHOLD, 0.), 1.]])
    _, receipts = qualifier.qualify(rhs, initial, physics_valid=True)
    assert [entry.status for entry in receipts] == [NUMERICALLY_UNRESOLVED, STRICT_TEACHER]
    assert receipts[0].original_relative_residual == STRICT_THRESHOLD


def test_missing_physics_and_undefined_denominators_are_explicit():
    qualifier = _qualifier(np.eye(2))
    rhs = np.array([[1., 0.], [1., 0.], [0., 0.], [np.nan, 0.], [np.nextafter(0., 1.), 0.]])
    _, receipts = qualifier.qualify(rhs, physics_valid=[None, False, True, True, True])
    assert [entry.status for entry in receipts] == [
        NUMERICALLY_UNRESOLVED, INVALID_PHYSICS, NUMERICALLY_UNRESOLVED,
        NUMERICALLY_UNRESOLVED, STRICT_TEACHER,
    ]
    assert [entry.stop_reason for entry in receipts[:4]] == [
        "PHYSICAL_EVIDENCE_MISSING", "PHYSICAL_CONTRACT_FAILED",
        "ZERO_RHS_RELATIVE_UNDEFINED", "NONFINITE_RHS",
    ]
    assert receipts[2].rhs_norm == 0.
    assert receipts[2].original_relative_residual is None
    assert receipts[4].componentwise_backward_error == 0.


def test_stagnation_bounds_steps_and_never_promotes_compensated_result():
    class FixedPoint:
        @staticmethod
        def solve(rhs):
            return np.zeros_like(rhs)

    qualifier = TeacherQualifier(sparse.eye(2, format="csr"), FixedPoint(), max_iterations=8,
                                 stagnation_iterations=2)
    _, (certificate,) = qualifier.qualify(np.array([[0., 1.]]), physics_valid=True)
    assert certificate.status == NUMERICALLY_UNRESOLVED
    assert certificate.original_relative_residual == 1.
    assert certificate.stop_reason == "STAGNATION_ORIGINAL_FP64"
    assert certificate.refinement_iterations == 2
    assert certificate.compensated_rows == 2
    assert certificate.compensated_rows_relative_residual == 1.

def test_v3_exception_axis_preserves_parent_and_proposal_indices():
    from scripts.amhf_p12.recover_v3_teachers import _candidates

    row = {"matrix": {"matrix_digest": "source-A"}, "parent_tasks": 5, "spectral_tasks": 1}
    strict = {"matrix_digest": "source-A", "total_parents": 5, "strict_parent_indices": [0, 1, 4]}
    base = {"kind": "local_nodal", "source_space": "physical_nodal", "original_rhs_relative": 1e-8,
            "variant": 1, "physical_axis": 0, "nominal_force_l2_N": 1e3}
    proof = {"predictor_rows": [None], "force_rows": [dict(base, accepted=value)
                                                     for value in (True, False, True, True)]}
    selected = _candidates(row, proof, strict)
    assert [(entry["v3_parent_index"], entry["proposal_index"]) for entry in selected] == [
        (None, 1), (2, 2), (3, 3),
    ]
