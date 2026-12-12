"""Synthetic CPU witnesses for the opt-in R3 solver."""

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy import sparse
from scipy.linalg import block_diag
from scipy.optimize import nnls

from vkm_world.representations.world0.pse_block import PackedBlockMechanics
from vkm_world.representations.world0.pse_decoder import PhysicalDecoder
from vkm_world.representations.world0.pse_features import FiberLayout
from vkm_world.representations.world0.forecast_runtime import (
    ForecastIdentity, ForecastMode, ForecastRuntime, StepRequest, TrialRejected, run_forecast,
)
from vkm_world.representations.world0.physical_forecast_operator import (
    PhysicalForecastOperator, PhysicalPhase, TimedOperator,
)
from vkm_world.representations.world0.r3_mechanics import (
    R3_CONTRACT, R3ForecastAction, R3Mechanics, R3Substep, build_r3_global, energy_certificate,
)
from vkm_world.representations.world0.solver_capability import classify, matrix_fingerprint
from vkm_world.representations.world0.step_context import StepContext


def packed(a):
    layout = FiberLayout(("A", "B", "C"), np.array([0, 2, 4, 6]), np.arange(4))
    lift = sparse.diags([1., .3, 5., 2., .7, 4.], format="csr")
    protected = sparse.csr_matrix(np.eye(6)[:, :2] @ np.diag([1., 3.]))
    decoder = PhysicalDecoder(a, matrix_fingerprint(a), layout, lift, protected)
    return PackedBlockMechanics(decoder, coarse_rank=2)


def fixture():
    matrix = sparse.diags((np.ones(5), np.arange(3., 9.), np.ones(5)), (-1, 0, 1), format="csr")
    coarse = sparse.csr_matrix([[0., 0., 1., 3., 0., 2.]]).T
    return matrix, packed(matrix), coarse


def test_device_exports_are_isolated_and_factor_the_protected_union():
    a, mechanics, coarse = fixture()
    action = build_r3_global(mechanics, classify(a), coarse)
    z, lower = action.basis, action.lower
    assert sparse.isspmatrix_csr(z)
    assert z.shape == (6, 3)
    assert not any(arr.flags.writeable for arr in (z.data, z.indices, z.indptr, lower))
    expected = sparse.hstack((mechanics.decoder.protected, coarse)).toarray()
    expected /= np.sqrt(np.diag(expected.T @ a @ expected))
    assert_allclose(z.toarray(), expected)
    assert_allclose(lower @ lower.T, expected.T @ a @ expected)
    assert_allclose(lower, np.tril(lower))
    z.data = np.zeros_like(z.data)
    assert_allclose(action.basis.toarray(), expected)


def test_refuse_dependent_non_spd_stale_and_large_unions_before_dense_gram():
    a, mechanics, coarse = fixture()
    cap = classify(a)
    for extra in (mechanics.decoder.protected, sparse.hstack([coarse, coarse])):
        with pytest.raises(ValueError, match="dependent"):
            build_r3_global(mechanics, cap, extra)
    with pytest.raises(ValueError, match="SPD"):
        build_r3_global(mechanics, classify(-a), coarse)
    with pytest.raises(ValueError, match="capability"):
        build_r3_global(mechanics, classify(2 * a), coarse)
    with pytest.raises(ValueError, match="small sparse"):
        build_r3_global(mechanics, cap, sparse.csr_matrix((6, 5998)))


def test_decomposition_matches_dense_reference_at_nonzero_stage():
    a, mechanics, coarse = fixture()
    model = R3Mechanics(mechanics, classify(a), coarse)
    rng = np.random.default_rng(312)
    b, x, delta = rng.normal(size=(3, 6))
    result = model.decompose(b, x, delta)
    z = model.basis.toarray()
    a = a.toarray()
    s = block_diag(*(np.linalg.inv(a[i:i+2, i:i+2]) for i in range(0, 6, 2)))

    def inverse(basis):
        return basis @ np.linalg.solve(basis.T @ a @ basis, basis.T)

    r = b - a @ x
    q = inverse(z)
    p = inverse(z[:, :2]) @ r
    h = np.eye(6) - q @ a
    g, local = q @ r - p, h @ s @ h.T @ r
    rays = np.column_stack((local + h @ delta, g))
    weights, _ = nnls(a @ rays, r - a @ p)
    raw, guard = p + rays.sum(axis=1), p + rays @ weights
    for actual, expected in zip((result.r, result.p, result.g, result.local, result.h_delta,
                                 result.raw, result.guard, result.weights),
                                (r, p, g, local, h @ delta, raw, guard, weights), strict=True):
        assert_allclose(actual, expected, atol=1e-13)
    for d, q_value, R_value in ((raw, result.q_raw, result.R_raw), (guard, result.q_guard, result.R_guard)):
        assert_allclose(z[:, :2].T @ (r - a @ d), 0., atol=1e-13)
        assert_allclose(q_value, np.linalg.norm(r - a @ d) / np.linalg.norm(r))
        assert_allclose(R_value, np.linalg.norm(r - a @ d) / np.linalg.norm(b))
    assert_allclose(z.T @ a @ result.local, 0., atol=1e-13)
    assert_allclose(z.T @ a @ result.h_delta, 0., atol=1e-13)


def test_automatic_sparse_compression_and_undefined_ratios():
    a, mechanics, _ = fixture()
    model = R3Mechanics(mechanics, classify(a))
    assert model.basis.shape == (6, 3)
    zero = np.zeros(6)
    result = model.decompose(zero, zero)
    assert result.q_raw is result.q_guard is result.R_raw is result.R_guard is None
    assert result.weights == (0., 0.)
    assert_allclose(result.guard, zero)


def test_energy_needs_resolved_improvement_over_zero_and_anchor():
    a = sparse.diags([1., 100.], format="csr")
    r, zero = np.ones(2), np.zeros(2)
    anchor = np.array([.8, 0.])
    d = np.array([.1, .01])
    assert np.linalg.norm(r - a @ d) < np.linalg.norm(r - a @ anchor)
    report = energy_certificate(a, r, d, anchor)
    assert report.against_zero and not report.against_anchor
    assert report.value == pytest.approx(-.2)
    assert not energy_certificate(a, r, 3 * r, zero).against_zero
    assert not energy_certificate(a, r, np.array([np.nextafter(2., 0.), 0.]), zero).against_zero
    exact = np.array([1., .01])
    assert not energy_certificate(a, r, exact, np.nextafter(exact, 0.)).against_anchor
    assert energy_certificate(a, r, exact, anchor).against_anchor


def problem():
    a, mechanics, coarse = fixture()
    model = R3Mechanics(mechanics, classify(a), coarse)
    b = np.array([1., 3., -4., 6., 1., -2.])
    fields = dict(U=np.arange(6.) * .02, Q=np.zeros(6), D=np.ones(6))
    context = StepContext("FULL", 0, 4, "a" * 64, model.operator_sha256, 1, fields)

    def solve(rhs):
        return np.linalg.solve(a.toarray(), rhs)

    def proposal(r, ctx):
        # Manufactured native correction, no future physical state.
        return solve(r) - model.decompose(r, np.zeros_like(r)).raw

    return model, b, context, solve, proposal


def action_for(model, propose, classic, **options):
    return R3ForecastAction(model, contract=R3_CONTRACT, stage=lambda b, ctx: ctx.parent_fields["U"],
                            propose=propose, classic=classic, **options)


def test_pinned_action_preserves_original_reference_limits_and_input():
    model, b, context, solve, proposal = problem()
    with pytest.raises(ValueError, match="contract"):
        R3ForecastAction(model, contract="R2", stage=None, propose=proposal, classic=solve)
    with pytest.raises(ValueError, match="independent"):
        action_for(model, proposal, solve, guard_options=dict(energy_relative_tolerance=1e-6))
    action = action_for(model, proposal, lambda _: pytest.fail("unexpected classical fallback"),
                        reference=solve, guard_options=dict(energy_relative_tolerance=1e-6,
                        goal_absolute_tolerance=1e-4, goal_rows=np.eye(6)[:1]))
    wrong = StepContext("HALF1", 0, 2, "a" * 64, "b" * 64, 1, context.parent_fields)
    with pytest.raises(ValueError, match="operator"):
        action(b, wrong)
    prior = b.copy()
    result = action(b, context)
    assert_allclose(result, solve(b), atol=1e-14)
    assert_allclose(b, prior)
    row, = action.witnesses
    assert row["learned_linear"] and row["selected"]["route"] == "SCALED_COMPLEMENT"
    assert row["selected"]["assessment"]["relative_energy_error"] < 1e-12
    assert row["selected"]["energy"]["against_anchor"]


@pytest.mark.parametrize("valid", [True, False])
def test_actual_iterative_result_gets_new_energy_and_numerical_check(valid):
    model, b, context, solve, proposal = problem()
    calls = []

    def iterate(rhs, seed):
        calls.append(seed.copy())
        seed[:] = solve(rhs) if valid else -solve(rhs)
        return seed

    def perturbed(r, ctx):
        return proposal(r, ctx) + np.array([0., 0., 0., 0., 0., 1e-5])

    action = action_for(model, perturbed, solve, iterate=iterate)
    assert_allclose(action(b, context), solve(b))
    row, = action.witnesses
    assert len(calls) == 1
    assert row["learned_linear"] is valid
    trial = row["attempts"][1]
    assert trial["route"] == "WARM_ITERATIVE"
    assert trial["energy"]["against_zero"] is valid
    assert trial["assessment"]["passed"] is valid
    assert row["selected"]["route"] == ("WARM_ITERATIVE" if valid else "R3_CLASSICAL_FALLBACK")


@pytest.mark.parametrize("delta", [None, np.zeros(6), np.full(6, np.nan)])
def test_missing_invalid_or_identical_delta_never_claims_learning(delta):
    model, b, context, solve, _ = problem()
    action = action_for(model, None if delta is None else lambda r, ctx: delta, solve)
    assert_allclose(action(b, context), solve(b))
    row, = action.witnesses
    assert not row["learned_linear"]
    assert row["selected"]["route"] == "R3_CLASSICAL_FALLBACK"


def test_rejected_pair_rolls_back_memory_then_replays_and_cold_reopens(tmp_path):
    model, b, context, solve, proposal = problem()
    identity = ForecastIdentity("R3", "manufactured", "1" * 64, context.recipe_sha256, "3" * 64)
    runtime = ForecastRuntime(tmp_path / "accepted", trajectory_id=identity.trajectory_id)
    runtime.root.mkdir()
    parent = runtime.initialize(dict(context.parent_fields), identity=identity, clock_s=0, event_cursor=1,
                                source_sha256="4" * 64, budget={"time": 0.})
    actions = {dt: action_for(model, proposal, solve) for dt in (2, 4)}
    seen = []

    def load(ctx, timed):
        seen.append((ctx.phase, ctx.parent_fields["Q"].copy()))
        return b + ctx.parent_fields["Q"]

    def finish(ctx, timed, y):
        q = (ctx.parent_fields["Q"] + timed.dt_s * y) / (1 + timed.dt_s)
        return PhysicalPhase({**ctx.parent_fields, "Q": q, "U": y}, {"finite": True}, {})

    def operator(verdict):
        return PhysicalForecastOperator(
            identity=identity, event_cursor=1, cohorts=("A",),
            factors=lambda dt: TimedOperator(dt, model.operator_sha256, actions[dt]),
            substep=R3Substep(load, finish),
            goals=lambda full, fine: (np.linalg.norm(full["Q"] - fine["Q"]), 0.),
            adjudicate=lambda gates, error, budget: (verdict, {"pairs": len(gates)}))

    request = StepRequest(4)
    with pytest.raises(TrialRejected, match="physical criteria"):
        runtime.advance(parent, request, ForecastMode.HYBRID, operator("REJECT"))
    assert runtime.current().generation == parent.generation
    assert_allclose(runtime.current().fields["Q"], 0.)
    assert runtime.current().budget["time"] == 0.
    final = runtime.advance(parent, request, ForecastMode.HYBRID, operator("PASS"))
    assert [phase for phase, _ in seen] == ["FULL", "HALF1", "HALF2"] * 2
    for (_, before), (_, after) in zip(seen[:3], seen[3:], strict=True):
        assert_allclose(before, after)
    q1 = 2 * solve(b) / 3.
    assert_allclose(seen[-1][1], q1)
    expected = solve(b + q1)
    cold = ForecastRuntime(runtime.root, trajectory_id=identity.trajectory_id).current()
    assert cold.generation == final.generation and cold.admission["learned_accepted"]
    assert_allclose(cold.fields["U"], expected)
    assert_allclose(cold.fields["Q"], (q1 + 2 * expected) / 3.)
    phases = cold.admission["original_guards"]["physical_phase_receipts"]
    assert all(row["work"]["r3_final"]["energy"]["against_anchor"] for row in phases)
    assert [state.generation for state in runtime.accepted_states()] == [parent.generation, final.generation]


def test_warm_solution_can_pass_numerics_and_still_lose_to_anchor_energy():
    model, b, context, solve, proposal = problem()
    anchor_error = .01 * np.eye(6)[5]
    warm_error = .012 * np.eye(6)[3]
    assert np.linalg.norm(model.matrix @ warm_error) < np.linalg.norm(model.matrix @ anchor_error)
    action = action_for(
        model, lambda r, ctx: proposal(r, ctx) + 1e-5 * np.eye(6)[5], solve,
        anchor=lambda r, ctx: solve(r) + anchor_error, reference=solve,
        iterate=lambda rhs, seed: solve(rhs) + warm_error,
        guard_options=dict(relative_tolerance=.1, protected_tolerance=1e-10,
                           goal_absolute_tolerance=1e-10, goal_rows=np.eye(6)[5:]))
    assert_allclose(action(b, context), solve(b))
    row, = action.witnesses
    warm = row["attempts"][1]
    assert warm["route"] == "WARM_ITERATIVE"
    assert warm["assessment"]["passed"]
    assert warm["energy"]["against_zero"] and not warm["energy"]["against_anchor"]
    assert not row["learned_linear"]
    assert row["selected"]["route"] == "R3_CLASSICAL_FALLBACK"


def test_invalid_classical_fallback_rejects_instead_of_returning_last_trial():
    model, b, context, solve, _ = problem()
    action = action_for(model, None, lambda rhs: -solve(rhs))
    with pytest.raises(TrialRejected, match="final energy"):
        action(b, context)
    assert action.witnesses[-1]["selected"] is None


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_pre_veto_nnls_has_no_artificial_load_floor(scale):
    model, b, context, _, _ = problem()
    x = context.parent_fields["U"]
    standard = model.decompose(b, x)
    result = model.decompose(scale * b, scale * x)
    assert_allclose(result.weights, standard.weights, atol=1e-13)
    assert_allclose(result.guard / scale, standard.guard, atol=1e-13)
    assert_allclose(result.q_guard, standard.q_guard)
    assert_allclose(result.R_guard, standard.R_guard)


def test_forecast_retries_original_parent_after_failed_second_half(tmp_path):
    model, b, context, solve, proposal = problem()
    identity = ForecastIdentity("R3", "retry", "1" * 64, context.recipe_sha256, "3" * 64)
    runtime = ForecastRuntime(tmp_path / "accepted", trajectory_id=identity.trajectory_id)
    runtime.root.mkdir()
    parent = runtime.initialize(dict(context.parent_fields), identity=identity, clock_s=0, event_cursor=1,
                                source_sha256="4" * 64, budget={"time": 0.})
    action = action_for(model, proposal, solve)
    seen = []

    def finish(ctx, timed, solution):
        assert not solution.flags.writeable
        if ctx.phase == "HALF2":
            assert_allclose(ctx.parent_fields["Q"], 10.)
            raise TrialRejected("synthetic constitutive veto")
        return PhysicalPhase({**ctx.parent_fields, "Q": np.full(6, 10.), "U": solution}, {}, {})

    def reference(ctx, timed, mode):
        seen.append((mode, ctx.phase, ctx.parent_fields["Q"][0]))
        return PhysicalPhase({**ctx.parent_fields, "Q": ctx.parent_fields["Q"] + 1., "U": solve(b)}, {}, {})

    executor = PhysicalForecastOperator(
        identity=identity, event_cursor=1, cohorts=("A",),
        factors=lambda dt: TimedOperator(dt, model.operator_sha256, action),
        substep=R3Substep(lambda ctx, timed: b, finish, reference),
        goals=lambda *_: (0., 0.), adjudicate=lambda *_: ("PASS", {}))
    run = run_forecast(runtime, executor, target_s=4, step_s=4, mode=ForecastMode.HYBRID,
                       next_event=lambda _: None)
    assert run.stop_reason is None
    assert run.attempts[0]["parent"] == run.attempts[1]["parent"] == parent.generation
    assert "constitutive veto" in run.attempts[0]["hold"]
    assert seen == [(ForecastMode.REFERENCE, "FULL", 0.), (ForecastMode.REFERENCE, "HALF1", 0.),
                    (ForecastMode.REFERENCE, "HALF2", 1.)]
    assert len(action.witnesses) == 3
    assert not run.frontier.admission["learned_accepted"]
    assert_allclose(run.frontier.fields["Q"], 2.)
