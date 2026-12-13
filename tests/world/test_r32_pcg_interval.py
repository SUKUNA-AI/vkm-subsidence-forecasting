"""R3.2 uses standard PCG with immutable SPD inputs and full native acceptance."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.linalg import cg as scipy_cg

from vkm_world.representations.world0 import r3_mechanics, r32_pcg
from vkm_world.representations.world0.forecast_runtime import (
    ForecastIdentity, ForecastMode, ForecastRuntime, StepRequest, TrialRejected,
)
from vkm_world.representations.world0.physical_forecast_operator import PhysicalPhase
from vkm_world.representations.world0.pse_block import PackedBlockMechanics
from vkm_world.representations.world0.pse_decoder import PhysicalDecoder
from vkm_world.representations.world0.pse_features import FiberLayout
from vkm_world.representations.world0.r3_physical_interval import build_r3_interval
from vkm_world.representations.world0.solver_capability import CholeskyBinding, classify, matrix_fingerprint


def tangent(diagonal):
    return sparse.diags((-np.ones(7), np.asarray(diagonal), -np.ones(7)),
                        (-1, 0, 1), format="csr")


def test_same_fixed_spd_matrix_and_preconditioner_reach_real_scipy_cg(monkeypatch):
    a = tangent(np.arange(3., 11.))
    cap = classify(a)
    pcg = r32_pcg.R32PCG(a, cap)
    context = SimpleNamespace(operator_sha256=cap.matrix_sha256)
    b = np.arange(1., 9.)
    expected = np.linalg.solve(a.toarray(), b)
    seeds = [np.zeros(8), .95 * expected]
    np.testing.assert_array_equal(a.toarray(), a.toarray().T)
    np.linalg.cholesky(a.toarray())
    calls = []

    def spy(matrix, rhs, **kwargs):
        calls.append((matrix, kwargs["M"], kwargs["x0"].copy()))
        return scipy_cg(matrix, rhs, **kwargs)

    monkeypatch.setattr(r32_pcg, "cg", spy)
    records = []
    for seed in seeds:
        original = seed.copy()
        result = pcg(b, seed, context, runs=records)
        np.testing.assert_allclose(result, expected, rtol=2e-12, atol=1e-14)
        np.testing.assert_array_equal(seed, original)
    assert len(calls) == 2 and calls[0][0] is calls[1][0] and calls[0][1] is calls[1][1]
    matrix, inverse, _ = calls[0]
    assert not matrix.data.flags.writeable
    unit = np.eye(8)
    np.testing.assert_allclose(np.column_stack([inverse @ column for column in unit.T]), np.diag(1. / a.diagonal()), rtol=0., atol=0.)
    assert all(0 < r["iterations"] <= 8 and r["status"] == 0 and r["converged"] for r in records)
    assert records[1]["seed_relative_residual"] < records[0]["seed_relative_residual"]
    assert not np.array_equal(calls[0][2], calls[1][2])


def test_pcg_rejects_nonspd_mismatched_tangent_and_mismatched_context():
    indefinite = tangent(np.arange(-1., 7.))
    with pytest.raises(ValueError, match="qualified SPD"):
        r32_pcg.R32PCG(indefinite, classify(indefinite))
    a = tangent(np.arange(3., 11.))
    cap = classify(a)
    with pytest.raises(ValueError, match="not bound to this exact operator"):
        r32_pcg.R32PCG(a + sparse.eye(8), cap)
    pcg = r32_pcg.R32PCG(a, cap)
    with pytest.raises(ValueError, match="context"):
        pcg(np.ones(8), np.zeros(8), SimpleNamespace(operator_sha256="b" * 64), runs=[])


def qualify_roundoff(matrix):
    digest = matrix_fingerprint(matrix)
    witness = CholeskyBinding(digest, "1" * 64, "2" * 64, "3" * 64, 4,
                              matrix.shape, 1e-4, 0., 1e-12)
    return classify(matrix, cholesky=witness, dt_s=4)


def test_pcg_accepts_certified_roundoff_and_uses_immutable_symmetric_part(monkeypatch):
    symmetric = tangent(np.arange(3., 11.))
    original = symmetric.tolil()
    original[0, 1] = -1. + 2.**-48
    original[1, 0] = -1. - 2.**-48
    original = original.tocsr()
    cap = qualify_roundoff(original)
    assert 0 < cap.symmetric_part_defect <= 32 * np.finfo(float).eps
    assert (original - original.T).nnz and matrix_fingerprint(symmetric) != cap.matrix_sha256
    context = SimpleNamespace(operator_sha256=cap.matrix_sha256)

    def verify_symmetric(matrix, rhs, **kwargs):
        assert not (matrix - matrix.T).nnz and not matrix.data.flags.writeable
        np.testing.assert_array_equal(matrix.toarray(), symmetric.toarray())
        np.testing.assert_array_equal(kwargs["M"] @ np.ones(8), 1. / symmetric.diagonal())
        return scipy_cg(matrix, rhs, **kwargs)

    monkeypatch.setattr(r32_pcg, "cg", verify_symmetric)
    pcg = r32_pcg.R32PCG(original, cap)
    rhs = np.arange(1., 9.)
    records = []
    actual = pcg(rhs, np.zeros(8), context, runs=records)
    np.testing.assert_allclose(original @ actual, rhs, rtol=2e-12, atol=1e-14)
    assert matrix_fingerprint(original) == cap.matrix_sha256
    assert records[0]["operator_sha256"] == cap.matrix_sha256
    assert records[0]["symmetric_part_defect"] == cap.symmetric_part_defect
    with pytest.raises(ValueError, match="requires the qualified symmetric"):
        r32_pcg.R32PCG(original, replace(cap, symmetric_part_defect=0.))
    with pytest.raises(ValueError, match="symmetry defect exceeds roundoff"):
        r32_pcg.R32PCG(original, replace(cap, symmetric_part_defect=64 * np.finfo(float).eps))


def roundoff_system():
    cross = 1. - 2.**-14
    skew = 2.**-49
    original = sparse.csr_matrix([[1., cross + skew], [cross - skew, 1.]])
    rhs = np.array([1., -1.])
    return original, qualify_roundoff(original), rhs, rhs * 2.**14


def test_scipy_success_on_symmetric_part_triggers_one_true_residual_correction():
    original, cap, rhs, seed = roundoff_system()
    work = (original + original.T) * .5
    np.testing.assert_array_equal(work @ seed, rhs)
    assert cap.system_class == "SPD" and cap.symmetric_part_defect > 0
    assert np.linalg.norm(original @ seed - rhs) / np.linalg.norm(rhs) > 2e-12

    records = []
    context = SimpleNamespace(operator_sha256=cap.matrix_sha256)
    actual = r32_pcg.R32PCG(original, cap)(rhs, seed, context, runs=records)
    evidence, = records
    initial, correction = evidence["series"]
    assert evidence["status"] == 0 and evidence["converged"]
    assert evidence["outcome"] == "converged" and evidence["failure_reason"] is None
    assert initial["outcome"] == "true_residual_limit" and correction["outcome"] == "converged"
    assert initial["status"] == 0 and initial["iterations"] == 0
    assert initial["true_relative_residual"] == evidence["seed_relative_residual"] > 2e-12
    assert correction["phase"] == "true_residual_correction" and correction["iterations"] > 0
    assert correction["status"] == 0 and correction["rtol"] == 0. < correction["atol"]
    assert evidence["iterations"] == initial["iterations"] + correction["iterations"]
    assert evidence["relative_residual"] == correction["true_relative_residual"] <= 2e-12
    np.testing.assert_allclose(original @ actual, rhs, rtol=2e-12, atol=0.)

def test_exception_during_correction_can_never_inherit_success(monkeypatch):
    original, cap, rhs, seed = roundoff_system()

    def fail_correction(matrix, load, **kwargs):
        if kwargs["x0"] is None:
            count = kwargs["callback"]

            def fail(value):
                count(value)
                raise RuntimeError("controlled failure after starting correction")

            kwargs["callback"] = fail
        return scipy_cg(matrix, load, **kwargs)

    monkeypatch.setattr(r32_pcg, "cg", fail_correction)
    records = []
    context = SimpleNamespace(operator_sha256=cap.matrix_sha256)
    with pytest.raises(RuntimeError, match="controlled failure"):
        r32_pcg.R32PCG(original, cap)(rhs, seed, context, runs=records)
    evidence, = records
    initial, correction = evidence["series"]
    assert initial["status"] == 0 and initial["outcome"] == "true_residual_limit"
    assert correction["status"] is None and correction["outcome"] == "exception"
    assert correction["iterations"] == 1 and correction["error_type"] == "RuntimeError"
    assert evidence["error"] == correction["error"]
    assert evidence["status"] is None and evidence["relative_residual"] is None
    assert evidence["outcome"] == evidence["failure_reason"] == "exception"
    assert not evidence["converged"] and evidence["iterations"] == 1


def interval(mode, make_path, *, maxiter=32, broken_fallback=False, reject_pair=False):
    a = {dt: tangent(np.linspace(3. + dt / 10., 9., 8)) for dt in (2, 4)}
    cap = {dt: classify(matrix) for dt, matrix in a.items()}
    columns = sparse.eye(8, format="csr")
    protected = columns[:, :1]
    layout = FiberLayout(("A", "B", "C", "D"), np.arange(0, 9, 2), np.arange(5))
    identity = ForecastIdentity("r32", "fixture", "1" * 64, "2" * 64, "3" * 64)
    mechanics_calls, schur_calls, proposal_calls, phase_results = [], [], [], {}
    force = np.arange(1., 9.)

    def mechanics(dt):
        mechanics_calls.append(dt)
        decoder = PhysicalDecoder(a[dt], cap[dt].matrix_sha256, layout, columns, protected)
        blocks = PackedBlockMechanics(decoder, coarse_rank=1)
        return r3_mechanics.R3Mechanics(blocks, cap[dt], columns[:, 1:2])

    def classic(b, ctx):
        schur_calls.append(ctx.phase)
        if broken_fallback:
            return np.zeros_like(b)
        return np.linalg.solve(a[ctx.dt_s].toarray(), b)

    def propose(r, ctx):
        proposal_calls.append(ctx.phase)
        if mode == "rejected_neural":
            return np.zeros_like(r)
        # A useful complement with a small transverse component, so that the
        # accepted learned seed still needs genuine Krylov iterations.
        direction = np.linalg.solve(a[ctx.dt_s].toarray(), r)
        direction[-1] += .02
        return direction

    def load(ctx):
        return force + ctx.parent_fields["Q"] * .05

    def finish(ctx, rhs, solution):
        assert not solution.flags.writeable and not rhs.flags.writeable
        np.testing.assert_allclose(a[ctx.dt_s] @ solution, rhs, atol=1e-10)
        values = {**ctx.parent_fields, "U": ctx.parent_fields["U"] + solution,
                  "Q": .25 * ctx.parent_fields["Q"] + .75 * solution}
        phase_results[ctx.phase] = ctx.parent_fields["Q"], values["Q"]
        return PhysicalPhase(values, {"checked": True}, {})

    op = build_r3_interval(
        contract=r3_mechanics.R32_CONTRACT, identity=identity, event_cursor=7, cohorts=(),
        operator_digest=lambda dt: cap[dt].matrix_sha256, mechanics=mechanics,
        load=load, finish=finish, stage=lambda b, ctx: np.zeros_like(b),
        propose=propose if mode in ("neural", "rejected_neural") else None, classic=classic,
        goals=lambda *_: (0.01, 0.02),
        adjudicate=lambda *_: ("FAIL" if reject_pair else "PASS", {}),
        pcg_capability=cap.__getitem__, pcg_options={"maxiter": maxiter},
        schur_system=lambda dt: (a[dt], protected), schur_only=mode == "schur",
    )
    root = make_path / mode
    root.mkdir()
    runtime = ForecastRuntime(root, trajectory_id=identity.trajectory_id)
    parent = runtime.initialize(dict(U=np.zeros(8), Q=np.zeros(8), D=np.ones(8)),
                                identity=identity, clock_s=0, event_cursor=7,
                                source_sha256="4" * 64, budget={"time": 0.})
    route = ForecastMode.REFERENCE if mode == "schur" else ForecastMode.HYBRID
    run = lambda: runtime.advance(parent, StepRequest(4), route, op)
    return run, runtime, parent, mechanics_calls, schur_calls, proposal_calls, phase_results


@pytest.mark.parametrize("mode,selected,learned", [
    ("neural", "WARM_ITERATIVE", True),
    ("classical", "R32_CLASSICAL_ITERATIVE", False),
    ("rejected_neural", "R32_CLASSICAL_ITERATIVE", False),
    ("schur", "REFERENCE_DIRECT_NATIVE", False),
])
def test_three_routes_commit_same_causal_physics(mode, selected, learned, tmp_path):
    run, runtime, parent, mechanics, schur, proposals, fields = interval(mode, tmp_path)
    final = run()
    cold = runtime.current()
    assert cold.manifest_sha256 == final.manifest_sha256
    assert cold.parent_generation == parent.generation and cold.budget["time"] == .01
    assert final.admission["actual_route"] == selected and final.admission["learned_accepted"] is learned
    rows = final.admission["original_guards"]["physical_phase_receipts"]
    assert [row["phase"] for row in rows] == ["FULL", "HALF1", "HALF2"]
    np.testing.assert_array_equal(fields["HALF2"][0], fields["HALF1"][1])
    np.testing.assert_array_equal(cold.fields["Q"], fields["HALF2"][1])
    assert mechanics == ([] if mode == "schur" else [4, 2])
    assert schur == (["FULL", "HALF1", "HALF2"] if mode == "schur" else [])
    assert len(proposals) == (3 if mode in ("neural", "rejected_neural") else 0)
    for row in rows:
        work = row["work"]
        assert row["route"] == work["r3_final"]["route"] == selected
        assert work["r3_final"]["assessment"]["passed"]
        assert work["r3_final"]["energy"]["against_anchor"]
        if mode == "schur":
            assert work["r32_pcg"] == []
        else:
            pcg, = work["r32_pcg"]
            assert pcg["converged"] and pcg["iterations"] > 0
            assert pcg["relative_residual"] <= 2e-12
    if mode != "schur":
        schur_run, *_ = interval("schur", tmp_path)
        schur_end = schur_run()
        for name in ("U", "Q"):
            np.testing.assert_allclose(cold.fields[name], schur_end.fields[name], rtol=2e-11, atol=1e-13)


@pytest.mark.parametrize("mode,attempts", [("classical", 1), ("neural", 2)])
def test_real_pcg_iteration_exhaustion_uses_checked_schur(tmp_path, mode, attempts):
    run, _, _, _, schur, _, _ = interval(mode, tmp_path, maxiter=1)
    final = run()
    assert schur == ["FULL", "HALF1", "HALF2"]
    assert final.admission["actual_route"] == "R3_CLASSICAL_FALLBACK"
    assert final.admission["learned_accepted"] is False
    for row in final.admission["original_guards"]["physical_phase_receipts"]:
        pcg = row["work"]["r32_pcg"]
        assert len(pcg) == attempts
        assert all(r["iterations"] == r["status"] == 1 and not r["converged"] for r in pcg)
        assert all(r["outcome"] == "not_converged" and r["failure_reason"] == "iteration_limit" for r in pcg)
        assert all(r["series"][0]["outcome"] == "iteration_limit" and "error_type" not in r for r in pcg)


@pytest.mark.parametrize("mode,broken_fallback,reject_pair", [
    ("classical", True, False), ("schur", True, False), ("neural", False, True),
])
def test_no_commit_for_invalid_schur_or_failed_original_physical_gate(tmp_path, mode, broken_fallback, reject_pair):
    run, runtime, parent, _, _, _, fields = interval(
        mode, tmp_path, maxiter=1, broken_fallback=broken_fallback, reject_pair=reject_pair)
    with pytest.raises(TrialRejected):
        run()
    assert runtime.current().manifest_sha256 == parent.manifest_sha256
    assert list(fields) == (list(("FULL", "HALF1", "HALF2")) if reject_pair else [])
