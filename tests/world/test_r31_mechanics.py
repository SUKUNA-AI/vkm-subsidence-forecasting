"""CPU R3.1 contracts on a small SPD system, without bank data or training."""

from contextlib import nullcontext
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy import sparse
import torch

from scripts.amhf_p12 import hp_r3_forecast as forecast
from scripts.amhf_p12.hp_r2_initialization import tensor_digest
from vkm_world.representations.world0.forecast_runtime import (
    ForecastIdentity, ForecastMode, ForecastRuntime, StepRequest, TrialRejected,
)
from vkm_world.representations.world0.physical_forecast_operator import PhysicalPhase
from vkm_world.representations.world0.pse_block import PackedBlockMechanics
from vkm_world.representations.world0.pse_decoder import PhysicalDecoder
from vkm_world.representations.world0.pse_features import FiberLayout
from vkm_world.representations.world0.r3_mechanics import (
    R3_CONTRACT, R31_CONTRACT, R3ForecastAction, R3Mechanics, energy_certificate,
)
from vkm_world.representations.world0.solver_capability import classify, matrix_fingerprint
from vkm_world.representations.world0.step_context import StepContext


@pytest.fixture
def problem():
    # The only coupling crosses a local block boundary. Unit vectors zero
    # and one span the protected and additional coarse spaces respectively.
    a = 4. * np.eye(6)
    a[3, 4] = a[4, 3] = 1.
    matrix = sparse.csr_matrix(a)
    layout = FiberLayout(("A", "B", "C"), np.array([0, 2, 4, 6]), np.arange(4))
    eye = sparse.eye(6, format="csr")
    decoder = PhysicalDecoder(matrix, matrix_fingerprint(matrix), layout, eye, eye[:, :1])
    blocks = PackedBlockMechanics(decoder, coarse_rank=2)
    capability = classify(matrix)
    model = R3Mechanics(blocks, capability, eye[:, 1:2])
    return SimpleNamespace(model=model, blocks=blocks, capability=capability, a=a,
                           solve=lambda rhs: np.linalg.solve(a, rhs),
                           b=np.array([1., 2., 0., 4., 0., 0.]))


def context(problem, x):
    return StepContext("FULL", 0, 4, "a"*64, problem.model.operator_sha256, 1,
                       dict(U=x, Q=np.zeros(6), D=np.ones(6)))


def action(problem, propose, **options):
    return R3ForecastAction(problem.model, contract=R31_CONTRACT, stage=lambda b, ctx: ctx.parent_fields["U"],
                            propose=propose, classic=options.pop("classic", problem.solve), **options)


def test_reference_with_fixed_spmv_and_stage_normalizations(problem):
    m, b, a = problem.model, problem.b, problem.a
    x = np.arange(6.) / 13.
    # Deliberately distinguish the supplied SpMV from a fresh CSR evaluation.
    r = np.array([2., 1., 3., -2., 5., .2])
    prior = r.copy()
    delta = problem.solve(r) + np.array([4., -8., -1., 0., -1., 0.])
    stage = m.decompose31(b, x, delta, residual=r)
    classic = m.decompose(r, np.zeros(6))
    anchor = (x + classic.guard) - x
    remaining = r - a @ anchor
    h = delta.copy()
    h[:2] = 0.
    image = a @ h
    alpha = max(0., (remaining @ image) / (image @ image))
    assert alpha > 0.
    assert_array_equal(stage.r, prior)
    assert_array_equal(r, prior)
    assert_array_equal(stage.anchor, anchor)
    assert_allclose(stage.remaining, remaining, atol=1e-15)
    assert_allclose(stage.h_delta, h, atol=1e-15)
    assert_allclose(stage.alpha, alpha)
    assert_allclose(stage.raw, anchor + h)
    assert_allclose(stage.guard, anchor + alpha*h)
    for d, q, R in ((stage.raw, stage.q_raw, stage.R_raw), (stage.guard, stage.q_guard, stage.R_guard)):
        error = np.linalg.norm(r - a @ d)
        assert_allclose(q, error / np.linalg.norm(r))
        assert_allclose(R, error / np.linalg.norm(b))
    assert not np.array_equal(stage.anchor, m.decompose31(b, x, delta).anchor)
    for invalid in (np.zeros(5), np.full(6, np.nan)):
        with pytest.raises(ValueError, match="residual"):
            m.decompose31(b, x, residual=invalid)


@pytest.mark.parametrize("scale", [1., 1e-200, 1e200])
def test_one_ray_has_no_epsilon_or_image_norm_floor(problem, scale):
    m, b, x = problem.model, problem.b, np.zeros(6)
    cold = m.decompose31(b, x)
    assert cold.alpha == 0.
    assert_array_equal(cold.raw, cold.anchor)
    assert_array_equal(cold.guard, cold.anchor)
    delta = problem.solve(cold.remaining) * scale
    ray = m.decompose31(b, x, delta)
    assert_allclose(ray.alpha * scale, 1., atol=1e-15)
    assert_allclose(ray.guard, problem.solve(b), atol=1e-15)
    opposite = m.decompose31(b, x, -delta)
    assert opposite.alpha == 0.
    assert_array_equal(opposite.guard, cold.anchor)
    empty = m.decompose31(x, x)
    assert empty.q_guard is empty.R_guard is empty.q_raw is empty.R_raw is None


def test_anchor_and_final_gain_use_representable_increments(problem):
    m = problem.model
    x = np.array([0., 0., 0., 2.**52, 2.**52, 0.])
    b = m.matrix @ x + 4.*np.eye(6)[3]
    stage = m.decompose31(b, x, -np.eye(6)[4])
    assert not np.array_equal(stage.anchor, m.decompose(b, x).guard)
    assert_array_equal(stage.anchor, np.eye(6)[3])
    assert_array_equal(stage.remaining, -np.eye(6)[4])
    assert stage.alpha > 0. and stage.q_guard < .25
    assert_array_equal(x + stage.guard, x + stage.anchor)
    hook = action(problem, lambda rc, ctx: -np.eye(6)[4])
    assert_array_equal(hook(b, context(problem, x)), x + stage.anchor)
    row, = hook.witnesses
    assert not row["learned_linear"]
    assert row["selected"]["route"] == "R3_CLASSICAL_ANCHOR"
    assert row["seed_gain"]["reason"] == "UNCHANGED_SEED"


def test_rejected_classical_energy_resets_anchor_before_proposal(problem, monkeypatch):
    from dataclasses import replace

    m, b, x = problem.model, problem.b, np.zeros(6)
    bad = replace(m.decompose(b, x), guard=-b)
    assert not energy_certificate(m.matrix, b, bad.guard, x).against_zero
    monkeypatch.setattr(m, "_decompose", lambda *_: bad)
    cold = m.decompose31(b, x)
    assert_array_equal(cold.anchor, x)
    assert_array_equal(cold.remaining, b)
    seen = []
    hook = action(problem, lambda rc, ctx: seen.append(rc) or x)
    assert_allclose(hook(b, context(problem, x)), problem.solve(b))
    assert_array_equal(seen[0], b)
    with pytest.raises(ValueError, match="classical anchor"):
        action(problem, None, anchor=lambda *_: b)


@pytest.mark.parametrize("delta", [None, np.zeros(6), np.eye(6)[0], np.full(6, np.nan)])
def test_inactive_or_invalid_proposal_uses_validated_reserve(problem, delta):
    hook = action(problem, None if delta is None else lambda rc, ctx: delta)
    assert_allclose(hook(problem.b, context(problem, np.zeros(6))), problem.solve(problem.b))
    row, = hook.witnesses
    assert not row["learned_linear"] and row["selected"]["route"] == "R3_CLASSICAL_FALLBACK"
    if delta is not None and np.isfinite(delta).all():
        assert row["proposal"]["alpha"] == 0.
    bad = action(problem, None, classic=lambda b: -problem.solve(b))
    with pytest.raises(TrialRejected, match="final energy"):
        bad(problem.b, context(problem, np.zeros(6)))


def test_residual_reduction_cannot_override_anchor_energy(problem):
    a, b = problem.a, problem.b

    def misaligned(rc, ctx):
        # A non-eigenvector permits positive correlation with A h but negative
        # correlation with h. Residual improves while energy grows.
        image = a @ rc
        slope = .5 * ((rc @ image)/(rc @ rc) + (image @ image)/(rc @ image))
        h = image - slope * rc
        assert rc @ h < 0. < rc @ (a @ h)
        return h

    hook = action(problem, misaligned, guard_options=dict(relative_tolerance=1.))
    hook(b, context(problem, np.zeros(6)))
    row, = hook.witnesses
    assert row["seed_gain"]["accepted"]
    assert row["attempts"][0]["assessment"]["passed"]
    assert not row["attempts"][0]["energy"]["against_anchor"]
    assert row["selected"]["route"] == "R3_CLASSICAL_ANCHOR"


def test_iterative_output_must_keep_minimum_gain(problem):
    b = problem.b
    base = problem.model.decompose31(b, np.zeros(6)).anchor
    hook = action(problem, lambda rc, ctx: problem.solve(rc) + .1*np.eye(6)[2],
                  iterate=lambda rhs, seed: base + .1 * (problem.solve(rhs) - base),
                  min_gain=.2, reference=problem.solve,
                  guard_options=dict(relative_tolerance=1., goal_absolute_tolerance=1e-10,
                                     goal_rows=np.eye(6)[2:3]))
    assert_array_equal(hook(b, context(problem, np.zeros(6))), base)
    row, = hook.witnesses
    seed, warm, selected = row["attempts"]
    assert seed["gain"]["accepted"] and not seed["assessment"]["passed"]
    assert warm["assessment"]["passed"] and warm["energy"]["against_anchor"]
    assert not warm["gain"]["accepted"]
    assert selected["route"] == "R3_CLASSICAL_ANCHOR"


@pytest.mark.parametrize("schema", ["amhf.r3.solver/1", "amhf.r31.solver/1"])
def test_forecast_packs_the_bound_residual_and_commits_only_the_fine_state(
        problem, schema, tmp_path, monkeypatch):
    # Synthetic checkpoint and pack spy. Use the actual restore, stage, timed
    # substep, numerical admission, physical operator and generation store.
    is31 = schema == "amhf.r31.solver/1"
    m = problem.model
    identity = ForecastIdentity("interval", "test", "1"*64, "2"*64, "3"*64)
    runtime = ForecastRuntime(tmp_path / "accepted", trajectory_id=identity.trajectory_id)
    runtime.root.mkdir()
    fields = dict(U=np.arange(6.) / 8., Q=np.zeros(6), D=np.ones(6))
    parent = runtime.initialize(fields, identity=identity, clock_s=0, event_cursor=1,
                                source_sha256="4"*64, budget={"time": 0.})
    seen, fallback = [], []
    expected = {}

    class Carrier:
        blocks = problem.blocks

        def stage_frame(self, ctx, *, time_step_s):
            assert time_step_s == ctx.dt_s
            return ctx.phase

        def pack_device(self, stages, residual):
            phase, = stages
            assert residual.dtype == torch.float64 and residual.shape == (1, 6)
            seen.append((phase, residual.numpy()[0].copy()))
            return phase, residual

    class Model(torch.nn.Module):
        signature = {"test": "r31"}
        schema = SimpleNamespace(manifest=lambda: {"dofs": 6})

        def __init__(self):
            super().__init__()
            self.register_buffer("scale", torch.ones(1, dtype=torch.float64))

        def r3_addition(self, carrier, packed, **options):
            phase, residual = packed
            assert not self.training and not torch.is_grad_enabled()
            if phase == "HALF1" or not is31:
                return torch.zeros_like(residual)
            return self.scale * torch.from_numpy(problem.solve(residual.numpy()[0]))[None, :]

    model = Model()
    run = dict(schema=schema, route=dict(graph="fixed"), model_hash=tensor_digest(model.state_dict()))
    session = SimpleNamespace(identity=run, optimizer=SimpleNamespace(state={}), model=model,
                              device=torch.device("cpu"))
    checkpoint = tmp_path / "fixture.pt"
    torch.save(dict(signature=model.signature, schema=model.schema.manifest(), model=model.state_dict(),
                    run_config=dict(identity=run), cursor=dict(completed_steps=1)), checkpoint)
    pin = sha256(checkpoint.read_bytes()).hexdigest()
    monkeypatch.setattr(forecast, "production_gradient_route", lambda model: nullcontext())
    monkeypatch.setattr(forecast, "partition_unity_basis", lambda blocks: sparse.eye(6, format="csr")[:, 1:2])
    batches = {dt: SimpleNamespace(
        family=SimpleNamespace(dt_s=dt, capability=problem.capability), r3_enabled=True, r3_verifier=object(),
        workset=lambda model: (Carrier(), None, SimpleNamespace(lift_action=None), None, None, None))
        for dt in (2, 4)}

    def load(ctx):
        b = problem.b + ctx.parent_fields["Q"]
        x = ctx.parent_fields["U"]
        r = b - m.matrix @ x
        anchor = (x + m.decompose(b, x).guard) - x
        assert energy_certificate(m.matrix, r, anchor, np.zeros(6)).against_zero
        expected[ctx.phase] = r - m.matrix @ anchor if is31 else r
        return b

    def finish(ctx, rhs, solution):
        assert_allclose(solution, problem.solve(rhs), atol=1e-14)
        return PhysicalPhase({**ctx.parent_fields, "U": solution, "Q": ctx.parent_fields["Q"] + solution},
                             {"checked": True}, {})

    with forecast.forecast_interval(
            session, checkpoint=checkpoint, checkpoint_sha256=pin, batches_by_duration=batches,
            physical_frame=lambda ctx, domain: ctx, operator_digest=lambda dt: m.operator_sha256,
            identity=identity, event_cursor=1, cohorts=(), load=load, finish=finish,
            stage=lambda b, ctx: ctx.parent_fields["U"],
            classic=lambda b, ctx: fallback.append(ctx.phase) or problem.solve(b),
            goals=lambda *_: (0., 0.), adjudicate=lambda *_: ("PASS", {})) as (operator, timings):
        final = runtime.advance(parent, StepRequest(4), ForecastMode.HYBRID, operator)
        assert [row["phase"] for row in timings] == ["FULL", "HALF1", "HALF2"]

    assert [phase for phase, _ in seen] == ["FULL", "HALF1", "HALF2"]
    for phase, packed in seen:
        assert_array_equal(packed, expected[phase])
    assert fallback == (["HALF1"] if is31 else ["FULL", "HALF1", "HALF2"])
    assert final.admission["learned_accepted"] is is31
    receipts = final.admission["original_guards"]["physical_phase_receipts"]
    assert [s["learned_accepted"] for s in receipts] == [is31, False, is31]
    for s in receipts:
        assert s["work"]["r3_contract"] == (R31_CONTRACT if is31 else R3_CONTRACT)
        assert ("r31_seed_gain" in s["work"]) is is31
    if is31:
        assert receipts[1]["work"]["r31_proposal"]["alpha"] == 0.
    q1 = problem.solve(problem.b)
    restored = ForecastRuntime(runtime.root, trajectory_id=identity.trajectory_id).current()
    assert_allclose(restored.fields["Q"], q1 + problem.solve(problem.b + q1), atol=1e-14)
    assert_array_equal(parent.fields["Q"], np.zeros(6))
