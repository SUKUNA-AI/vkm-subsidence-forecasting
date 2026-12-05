import numpy as np
import pytest
from scipy import linalg, sparse
from scipy.sparse.linalg import spsolve

from vkm_world.representations.world0.energy_reduction import (
    EnergyMetric, RankEvidence, select_energy_rank, weighted_pod,
)
from vkm_world.representations.world0.physical_influence import (
    directional_influence, fixed_step_influence, signed_cancellation,
)
from vkm_world.representations.world0.physical_ports import PackedPhysicalPorts, PortBoundary, PortField, PortIncidence
from vkm_world.representations.world0.physical_schur import (
    BoundPhysicalSchur, SchurIdentity, operator_digest, port_work_ledger,
)


@pytest.mark.parametrize("method", ("SVD", "RRQR", "RAND_SVD"))
def test_weighted_basis_keeps_protected_span_raw_source_and_exact_work_dual(method):
    metric = EnergyMetric.from_diagonal(np.array([1., 5., 13., .2]))
    X = np.array([[1., 2., 3., 1.], [-1., 1., 2., 2.], [1., 1., 2., 0.], [2., .1, -3., 4.]])
    P = np.column_stack((X[:, 0], 1e-10*X[:, 0]))
    basis = weighted_pod(X, metric, P, max_rank=3, weights=[1., 2., 0.5, 0.], method=method, seed=121)
    raw = X[:, 2].copy()
    force = X[:, 1]
    assert basis.protected_rank == 1
    np.testing.assert_allclose(basis.reconstruct(basis.project(X[:, 0], 1), 1), X[:, 0], atol=1e-13)
    for rank in (1, 2, 3):
        q = basis.project(raw, rank)
        recovered = basis.reconstruct(q, rank)
        assert np.isclose(force @ recovered, basis.pullback(force, rank) @ q)
        audit = basis.audit(raw, force, np.eye(4)[:2], rank)
        assert audit.work_defect <= audit.work_bound + 1e-14
    np.testing.assert_array_equal(raw, X[:, 2])
    with pytest.raises(ValueError, match="drop protected"):
        basis.project(raw, 0)


def test_weighted_basis_rejects_singular_metric_or_insufficient_protected_rank():
    with pytest.raises(ValueError, match="singular"):
        EnergyMetric.from_dense([[1., 0.], [0., 0.]])
    metric = EnergyMetric.from_diagonal([1., 1.])
    with pytest.raises(ValueError, match="cannot preserve"):
        weighted_pod(np.eye(2), metric, np.eye(2), max_rank=1)


def test_adaptive_rank_requires_original_gates_economy_and_full_fallback():
    full = RankEvidence(5, 0., 0., 0., 0., 1., 2.)
    early = RankEvidence(2, 0., .1, 0., 0., 0., .1)
    good = RankEvidence(3, 0., 0., 0., 0., 3., .2)
    limits = dict(original_residual=1e-6, energy_error=1e-6, work_defect=1e-6, goal_error=1e-6)
    d = select_energy_rank([early, good], protected_rank=2, full_evidence=full, tolerances=limits, remaining_steps=10)
    assert d.action == "RETAIN" and d.rank == 3
    d = select_energy_rank([early, good], protected_rank=2, full_evidence=full, tolerances=limits, remaining_steps=1)
    assert d.action == "FULL_ORDER" and d.rank == 5
    assert select_energy_rank([good], protected_rank=2, full_evidence=None, tolerances=limits,
                              remaining_steps=10).action == "HOLD"


def test_exact_sparse_schur_includes_history_source_and_opaque_remainder():
    A = sparse.csr_matrix([[8., 1., 2., 0., 0.], [1., 5., 0., 0., 0.], [2., 0., 6., 1., 3.],
                          [0., 0., 1., 5., 0.], [0., 0., 3., 0., 8.]])
    key = SchurIdentity(operator_digest(A), "owner", 8., "scaling", "law", "connected", "P1", "diagonal")
    S = BoundPhysicalSchur(A, [1, 3], [[0], [1]], key)
    force = np.array([3., 2., -2., 1., 0.])
    history = np.array([0., 2., 0., -3., 1.])
    src = S.affine_source(force, history)
    y = spsolve(S.explicit(), src.exterior)
    np.testing.assert_allclose(S.apply(y), src.exterior, rtol=2e-15, atol=1e-15)
    np.testing.assert_allclose(S.apply(y, factored=True), src.exterior, rtol=2e-15, atol=1e-15)
    reconstructed = S.recover(y, src)
    np.testing.assert_allclose(A @ reconstructed, force+history, atol=1e-14)
    np.testing.assert_allclose(S.residual(reconstructed, force, history), np.zeros(5), atol=1e-14)
    wrong = S.affine_source(force, np.zeros(5))
    assert np.linalg.norm(src.exterior-wrong.exterior)>0.
    changed = SchurIdentity(operator_digest(A), "owner", 4., "scaling", "law", "connected", "P1", "diagonal")
    other = BoundPhysicalSchur(A, [1, 3], [[0], [1]], changed)
    with pytest.raises(ValueError, match="different Schur factor"):
        other.recover(y, src)


def test_work_ledger_cancels_tied_sides_and_unknown_is_an_explicit_record():
    metadata = [
        PortIncidence("shared", owner, "support", "basis", "axis", side, ("ux",), PortBoundary.TIED)
        for owner, side in (("a", 1), ("b", -1))]
    metadata.append(PortIncidence("opaque", "root", "remaining", "basis", "axis", 1, ("ux",), PortBoundary.OPAQUE))
    ports = PackedPhysicalPorts(np.eye(3), [0, 1, 2, 3], metadata, carrier_id="carrier")
    work = port_work_ledger(ports, PortField.available([4.,4.,5.], "m"), PortField([2.,-2.,0.], [True,True,False], "N"),
                            start_s=0, end_s=2, method="BE endpoint", source_ref="declared-contract")
    assert [row.work_J for row in work] == [8., -8., None]
    assert work[2].opaque_remainder and work[2].available_rows == 0


def test_influence_and_derivative_agree_with_nonsymmetric_forward_ref_and_centered_difference():
    A = np.array([[3., .5], [-.3, 2.1]])
    B = np.array([[1., .2], [-.1, 2.]])
    J = np.array([[.2, 1.5], [2.4, -4.]])
    S = fixed_step_influence(A, B, J, lambda b: linalg.solve(A,b), lambda b:linalg.solve(A.T,b))
    np.testing.assert_allclose(S.direct, S.adjoint, atol=1e-15)
    dx = np.array([[.5, 2.], [.2, 3.]])
    db = np.array([.1, .2])
    dJ = -J / 3.
    state = linalg.solve(A, B[:, 0])
    adjoint = linalg.solve(A.T, J.T)
    expected = directional_influence(state, adjoint, dx, db, dJ)
    h = 1e-5
    f = lambda e: (J+e*dJ) @ linalg.solve(A+e*dx, B[:,0]+e*db)
    np.testing.assert_allclose(expected, (f(h)-f(-h))/(2*h), rtol=1e-8)
    cancel = signed_cancellation([[1., -2., 3.], [-1., 2., -2.999]], floor=1e-9)
    assert not cancel.resolved[:2].any() and np.isnan(cancel.ratio[:2]).all()
    assert cancel.ratio[-1] > 5900


def test_owned_energy_preserves_source_signs_contact_unknown_and_duplicate_guard():
    from vkm_world.representations.world0.physical_schur import KernelEnergyTerms, audit_owned_energy

    tag = PortIncidence("shared", "kernel", "support", "basis", "axis", 1, ("ux",), PortBoundary.OPAQUE)
    ports = PackedPhysicalPorts(np.eye(1), [0, 1], [tag], carrier_id="carrier")
    work = port_work_ledger(ports, PortField.available([2.], "m"), PortField.available([3.], "N"),
                            start_s=0, end_s=2, method="declared BE endpoint", source_ref="actual-force")
    args = dict(parent_state_id="parent", child_state_id="trial", native_guard_ref="frozen-be-rule",
                start_s=0, end_s=2)
    terms = KernelEnergyTerms(8., 4., 2., 1., 1., 1., 1., 0.)
    audit = audit_owned_energy("kernel", work, terms, **args)
    assert audit.port_work_J == 6. and audit.residual_J == 0.
    assert audit.sum_abs_terms_J == 24. and audit.sum_roundoff_scale_J>0.
    unknown = audit_owned_energy("kernel", work, KernelEnergyTerms(), **args)
    assert unknown.residual_J is None
    with pytest.raises(ValueError, match="twice"):
        audit_owned_energy("kernel", work+work, terms, **args)
