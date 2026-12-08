from __future__ import annotations

import numpy as np
from pytest import approx, raises
from scipy import sparse

from scripts.amhf_p12.hp_krylov import (
    DirectionalCoverage,
    KrylovStart,
    diagonal_smoother_start,
    krylov_directions,
)


def test_matrix_free_generalized_projection_and_original_closure():
    matrix = sparse.diags([1., 3., 25., 49., 400., 121.], format="csr")
    metric = np.array([4., 1., 5., 7., 8., 1.])
    start = KrylovStart(np.ones(6), "physical_rhs", "p1")
    rows, report = krylov_directions(matrix, [start], seed=16, basis_size=6,
                                    modes_per_band=2, preconditioner_diagonal=metric)
    assert report["projected_eigenvalues"] == approx([.25, 3., 5., 7., 50., 121.])
    assert report["start_rank"] == 1
    assert report["orthogonality_max"] < 1e-13
    assert report["projected_symmetry_rel"] < 1e-13
    for row in rows:
        np.testing.assert_array_equal(matrix @ row.prescribed_motion, row.rhs)
        if row.metadata["band"] != "mixed_extremes":
            assert row.metadata["ritz_full_space_resolved"] is True
            np.testing.assert_allclose(row.rhs, row.metadata["ritz_value"] * metric * row.prescribed_motion,
                                       atol=1e-12)
    replay, replay_report = krylov_directions(matrix, [start], seed=16, basis_size=6,
                                             modes_per_band=2, preconditioner_diagonal=metric)
    assert [row.metadata for row in replay] == [row.metadata for row in rows]
    assert replay_report == report


def test_partial_modes_are_not_labelled_as_resolved_and_breakdown_is_recorded():
    matrix = sparse.diags([1., 2., 4., 8., 16., 32.], format="csr")
    metric = np.ones(6)
    rhs = np.ones(6)
    partial, report = krylov_directions(matrix, [KrylovStart(rhs, "physical_rhs", "p1")],
                                       seed=11, basis_size=3, preconditioner_diagonal=metric)
    assert report["size"] == 3
    assert all(not row.metadata["ritz_full_space_resolved"] for row in partial)
    only = np.array([0., 0., 7e-177, 0., 0., 0.])
    repeated = [KrylovStart(only, "physical_rhs", "p2"), KrylovStart(-only, "pcg_residual", "s1")]
    rows, report = krylov_directions(matrix, repeated, seed=3, basis_size=5,
                                    preconditioner_diagonal=metric)
    assert report["breakdown"] and report["size"] == report["start_rank"] == 1
    assert len(rows) == 1 and rows[0].metadata["ritz_value"] == approx(4.)


def test_invalid_metric_and_incompatible_operator_are_rejected():
    matrix = sparse.csr_matrix([[2., 1.], [0., 1.]])
    starts = [KrylovStart(np.ones(2), "physical_rhs", "p1")]
    with raises(ValueError, match="positive diagonal"):
        krylov_directions(matrix, starts, seed=7, preconditioner_diagonal=np.array([1., -1.]))
    with raises(ValueError, match="symmetry"):
        krylov_directions(matrix, starts, seed=7, preconditioner_diagonal=np.ones(2))
    with raises(ValueError, match="FP64"):
        krylov_directions(matrix.astype(np.float32), starts, seed=7)


def test_smoother_start_is_independently_read_back():
    matrix = sparse.csr_matrix([[4., 1.], [1., 2.]])
    rhs = np.array([1., 2.])
    residual = diagonal_smoother_start(matrix, KrylovStart(rhs, "physical_rhs", "p1"))
    direction = rhs / matrix.diagonal()
    assert direction @ residual.rhs == approx(0., abs=1e-15)
    assert residual.source_id == "p1"
    assert residual.kind == "diagonal_smoother_residual"
    small_rhs = KrylovStart(1e-200 * rhs, "physical_rhs", "small-p1")
    small = diagonal_smoother_start(matrix, small_rhs)
    np.testing.assert_allclose(small.rhs / 1e-200, residual.rhs, rtol=1e-13)


def test_bounded_covariance_blind_to_scale_and_sensitive_to_direction():
    coverage = DirectionalCoverage(10, seed=7, width=128)
    direction = np.eye(10)[0]
    scale = np.ones(10)
    coverage.add(direction, scale, response=direction)
    coverage.add(-7. * direction, scale, response=direction)
    other = np.eye(10)[1]
    assert coverage.novelty(direction, scale)["load"] == approx(0.)
    assert coverage.novelty(other, scale)["load"] == approx(1.)
    assert coverage.report()["load"]["effective_rank"] == approx(1.)
    coverage.add(other, scale, response=direction)
    out = coverage.report()
    assert out["load"]["effective_rank"] > 1.8
    assert out["response"]["effective_rank"] == approx(1.)
    assert sum(out["load"]["principal_energy_fraction"]) == approx(1.)




def test_inverse_krylov_uses_only_original_readback_qualified_steps():
    diagonal = np.array([.01, .1, 1., 10., 100., 1000.])
    matrix = sparse.diags(diagonal, format="csr")
    metric = np.ones(6)
    starts = [KrylovStart(np.ones(6), "physical_rhs", "p1")]
    accepted, proof = krylov_directions(matrix, starts, seed=7, basis_size=5,
                                        preconditioner_diagonal=metric,
                                        solve_original=lambda rhs: rhs / diagonal, inverse_steps=3)
    assert all(row["admitted"] for row in proof["inverse_readback"])
    assert accepted[0].metadata["ritz_value"] == approx(diagonal[0], abs=1e-6)
    rejected, proof = krylov_directions(matrix, starts, seed=7, basis_size=5,
                                        preconditioner_diagonal=metric,
                                        solve_original=lambda rhs: rhs, inverse_steps=3)
    assert all(not row["admitted"] and not row["expanded_basis"] for row in proof["inverse_readback"])
    plain, _ = krylov_directions(matrix, starts, seed=7, basis_size=5, preconditioner_diagonal=metric)
    for remaining, baseline in zip(rejected, plain, strict=True):
        np.testing.assert_array_equal(remaining.rhs, baseline.rhs)
