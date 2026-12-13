"""R3.2 ray selection and seed admission on small FP64 SPD systems."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy import sparse

from vkm_world.representations.world0.forecast_learning import measure_seed_gain
from vkm_world.representations.world0.forecast_runtime import TrialRejected
from vkm_world.representations.world0.pse_block import PackedBlockMechanics
from vkm_world.representations.world0.pse_decoder import PhysicalDecoder
from vkm_world.representations.world0.pse_features import FiberLayout
from vkm_world.representations.world0.r3_mechanics import (
    R32_CONTRACT, R3ForecastAction, R3Mechanics, energy_certificate,
)
from vkm_world.representations.world0.r32_ray import select_ray
from vkm_world.representations.world0.solver_capability import classify, matrix_fingerprint
from vkm_world.representations.world0.step_context import StepContext


@pytest.mark.parametrize("scale", [1., 1e-200, 1e200])
def test_direction_selects_free_recovered_or_rejected_ray(scale):
    a = sparse.diags([1., 10., 1.], format="csr")
    x = np.zeros(3)
    anchor = np.array([0., 0., 2.])
    b = np.array([-.9, 1., 2.])
    rc = b - a @ anchor

    good = select_ray(a, b, x, b, anchor, rc, rc / a.diagonal() * scale)
    assert good.policy == "free" and good.free_energy_ok
    assert good.alpha == good.alpha_r
    assert_allclose(good.alpha * scale, 1.)
    assert_allclose(good.guard, b / a.diagonal())

    h = np.array([1., 1., 0.])
    rescued = select_ray(a, b, x, b, anchor, rc, h * scale)
    assert rescued.policy == "energy" and not rescued.free_energy_ok
    assert rescued.fraction == 1.
    assert_allclose(rescued.alpha * scale, (rc @ h) / (h @ (a @ h)))
    assert rescued.alpha < rescued.alpha_r
    assert_allclose(rescued.guard, anchor + rescued.alpha * scale * h)
    for result in (good, rescued):
        energy = energy_certificate(a, b, (x + result.guard) - x, anchor)
        assert energy.against_zero and energy.against_anchor
        assert measure_seed_gain(a, b, x + anchor, x + result.guard, min_gain=1e-8)["accepted"]

    h[0] = 2.
    rejected = select_ray(a, b, x, b, anchor, rc, h * scale)
    assert rejected.alpha_r > 0. and rejected.work < 0.
    assert rejected.policy == "fallback" and rejected.reason == "FREE_ENERGY_REJECTED"
    assert rejected.gain["accepted"] and rejected.alpha_energy is None
    assert rejected.alpha == 0.
    assert_array_equal(rejected.guard, anchor)


def test_energy_backoff_checks_the_actual_rounded_motion():
    a = sparse.diags([.125, 1.], format="csr")
    x = np.array([2.**52, 0.])
    b = a @ x + [-15., -47.]
    r = b - a @ x
    anchor = np.zeros(2)
    h = np.array([50., -18.])
    ray = select_ray(a, b, x, r, anchor, r, h)
    cap = min(ray.alpha_r, (r @ h) / (h @ (a @ h)))
    assert energy_certificate(a, r, cap * h, anchor).against_anchor
    assert not energy_certificate(a, r, (x + cap * h) - x, anchor).against_anchor
    assert ray.policy == "energy" and ray.fraction == .5
    assert ray.alpha == .5 * cap
    actual = (x + ray.guard) - x
    assert actual[0] == 4. and actual[0] != ray.guard[0]
    assert energy_certificate(a, r, actual, anchor).against_anchor
    assert measure_seed_gain(a, b, x, x + ray.guard, min_gain=1e-8)["accepted"]


def test_gain_veto_alone_does_not_enable_energy_search():
    a = sparse.eye(2, format="csr")
    b = np.ones(2)
    x = np.zeros(2)
    result = select_ray(a, b, x, b, x, b, np.array([1., 0.]), min_gain=.5)
    assert result.alpha_r == 1. and result.free_energy_ok
    assert result.alpha_energy is None
    assert result.alpha == 0. and result.policy == "fallback"
    assert result.reason == "NO_RESOLVED_RESIDUAL_GAIN"


def test_candidate_rounded_away_is_classical():
    a = sparse.csr_matrix([[4., 1.], [1., 4.]])
    x = np.full(2, 2.**52)
    b = a @ x + [4., 0.]
    r = b - a @ x
    anchor = np.array([1., 0.])
    rc = r - a @ anchor
    result = select_ray(a, b, x, r, anchor, rc, np.array([0., -1.]))
    assert result.alpha_r > 0. and result.alpha == 0.
    assert result.policy == "fallback" and result.reason == "UNCHANGED_SEED"
    assert_array_equal(result.guard, anchor)


@pytest.fixture
def forecast():
    a = 4. * np.eye(6)
    a[3, 4] = a[4, 3] = 1.
    matrix = sparse.csr_matrix(a)
    layout = FiberLayout(("A", "B", "C"), np.array([0, 2, 4, 6]), np.arange(4))
    eye = sparse.eye(6, format="csr")
    decoder = PhysicalDecoder(matrix, matrix_fingerprint(matrix), layout, eye, eye[:, :1])
    blocks = PackedBlockMechanics(decoder, coarse_rank=2)
    mechanics = R3Mechanics(blocks, classify(matrix), eye[:, 1:2])
    b = np.array([1., 2., 0., 4., 0., 0.])
    x = np.zeros_like(b)
    context = StepContext("FULL", 0, 4, "a"*64, mechanics.operator_sha256, 1,
                          dict(U=x, Q=x, D=np.ones(6)))
    base = x + mechanics.decompose31(b, x).anchor

    def solve(rhs):
        return np.linalg.solve(a, rhs)

    def action(propose, iterate, classic=solve):
        return R3ForecastAction(mechanics, contract=R32_CONTRACT,
                                stage=lambda rhs, ctx: ctx.parent_fields["U"],
                                propose=propose, classic=classic, iterate=iterate)

    return b, context, base, solve, action


@pytest.mark.parametrize("has_proposal", [False, True])
def test_iteration_uses_admitted_seed_and_same_context(forecast, has_proposal):
    b, context, base, solve, action = forecast
    calls = []

    def iterate(rhs, seed, ctx):
        assert ctx is context
        assert_array_equal(rhs, b)
        calls.append(seed)
        return solve(rhs)

    hook = action(lambda rc, ctx: solve(rc), iterate) if has_proposal else action(None, iterate)
    assert_allclose(hook(b, context), solve(b))
    seed, = calls
    assert_allclose(seed, solve(b) if has_proposal else base)
    row, = hook.witnesses
    assert row["learned_linear"] is has_proposal
    assert row["selected"]["route"] == ("WARM_ITERATIVE" if has_proposal else "R32_CLASSICAL_ITERATIVE")


def test_energy_refusal_never_calls_warm_solver(forecast):
    b, context, base, solve, action = forecast
    calls = []

    def uphill(rc, ctx):
        image = a @ rc
        slope = .5 * ((rc @ image) / (rc @ rc) + (image @ image) / (rc @ image))
        return image - slope * rc

    def iterate(rhs, seed, ctx):
        calls.append(seed)
        return solve(rhs)

    hook = action(uphill, iterate)
    a = hook.mechanics.matrix
    x = context.parent_fields["U"]
    r = b - a @ x
    anchor = base - x
    rc = r - a @ anchor
    h = hook.mechanics.project_fine(uphill(rc, context))
    image = a @ h
    alpha_r = (rc @ image) / (image @ image)
    assert alpha_r > 0. and rc @ h < 0.
    unadmitted = x + (anchor + alpha_r * h)
    assert measure_seed_gain(a, b, base, unadmitted, min_gain=1e-8)["accepted"]
    veto = energy_certificate(a, r, unadmitted - x, anchor)
    assert veto.against_zero and not veto.against_anchor

    assert_allclose(hook(b, context), solve(b))
    seed, = calls
    assert_array_equal(seed, base)
    row, = hook.witnesses
    assert_allclose(row["proposal"]["alpha_r"], alpha_r)
    assert row["proposal"]["reason"] == "FREE_ENERGY_REJECTED"
    assert row["seed_gain"]["accepted"]
    assert row["selected"]["route"] == "R32_CLASSICAL_ITERATIVE"
    assert not row["learned_linear"]


def test_rejected_warm_final_tries_classical_iteration_then_independent_reserve(forecast):
    b, context, base, solve, action = forecast
    calls = []

    def fail_or_lose_gain(rhs, seed, ctx):
        calls.append(seed)
        if np.array_equal(seed, base):
            raise TrialRejected("fixture classical iteration failure")
        return base

    hook = action(lambda rc, ctx: solve(rc), fail_or_lose_gain)
    assert_allclose(hook(b, context), solve(b))
    warm, cold = calls
    assert_allclose(warm, solve(b))
    assert_array_equal(cold, base)
    row, = hook.witnesses
    first, failure, anchor, reserve = row["attempts"]
    assert first["route"] == "WARM_ITERATIVE" and not first["gain"]["accepted"]
    assert failure["route"] == "R32_CLASSICAL_ITERATIVE" and "failure" in failure["error"]
    assert not anchor["assessment"]["passed"]
    assert reserve["route"] == "R3_CLASSICAL_FALLBACK" and row["selected"] == reserve
    assert not row["learned_linear"]

    bad = action(None, fail_or_lose_gain, classic=lambda rhs: -solve(rhs))
    with pytest.raises(TrialRejected, match="final energy"):
        bad(b, context)
    assert bad.witnesses[-1]["selected"] is None


@pytest.mark.parametrize("stage", ["proposal", "iterate", "final_gain", "ray"])
def test_program_or_arithmetic_errors_never_enable_reserve(forecast, monkeypatch, stage):
    from vkm_world.representations.world0 import r3_mechanics, r32_ray

    b, context, _, solve, action = forecast
    calls = []

    def propose(rc, ctx):
        if stage == "proposal":
            raise ValueError("proposal defect")
        return solve(rc)

    def iterate(rhs, seed, ctx):
        calls.append("iterate")
        if stage == "iterate":
            raise RuntimeError("solver defect")
        return solve(rhs)

    def fatal_gain(*args, **kwargs):
        return dict(accepted=False, reason="UNRESOLVED_ARITHMETIC")

    if stage == "final_gain":
        monkeypatch.setattr(r3_mechanics, "measure_seed_gain", fatal_gain)
    if stage == "ray":
        monkeypatch.setattr(r32_ray, "measure_seed_gain", fatal_gain)
    hook = action(propose, iterate, classic=lambda rhs: pytest.fail("unexpected reserve"))
    with pytest.raises((ArithmeticError, ValueError, RuntimeError), match="defect|UNRESOLVED_ARITHMETIC"):
        hook(b, context)
    assert calls == (["iterate"] if stage in ("iterate", "final_gain") else [])
    assert hook.witnesses[-1]["selected"] is None


def test_nonzero_stage_and_anchor_enter_the_warm_seed_once(forecast):
    b, context, _, solve, action = forecast
    x = np.array([-.25, .75, .125, -.25, 0., .5])
    observed = []

    def propose(rc, ctx):
        observed.append(rc.copy())
        return solve(rc)

    def iterate(rhs, seed, ctx):
        observed.append(seed.copy())
        return solve(rhs)

    hook = action(propose, iterate)
    hook.stage = lambda rhs, ctx: x.copy()
    a = hook.mechanics.matrix
    r = b - a @ x
    c = hook.mechanics.decompose31(b, x).anchor
    rc = r - a @ ((x + c) - x)
    assert np.any(c) and np.any(rc)
    assert_allclose(hook(b, context), solve(b))
    seen_rc, seed = observed
    assert_array_equal(seen_rc, rc)
    assert_allclose(seed, solve(b), atol=1e-14)
    assert hook.witnesses[-1]["selected"]["route"] == "WARM_ITERATIVE"


@pytest.mark.parametrize("reason", [
    "status=-1, true residual=2.000e-01",
    "status=0, true residual=nan",
    "status=1, true residual=inf",
])
def test_pcg_breakdown_and_nonfinite_residual_are_not_exhaustion(forecast, reason):
    b, context, _, _, action = forecast

    def broken(rhs, seed, ctx):
        raise ValueError(f"R3.2 PCG did not converge: {reason}")

    hook = action(None, broken, classic=lambda rhs: pytest.fail("unexpected reserve"))
    with pytest.raises(ValueError, match="PCG did not converge"):
        hook(b, context)
    assert hook.witnesses[-1]["selected"] is None
