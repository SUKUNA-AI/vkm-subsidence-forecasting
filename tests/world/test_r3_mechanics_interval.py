"""Small callback and phase-binding checks. No external forecast data."""

import numpy as np
import pytest
from scipy import sparse

from vkm_world.representations.world0.forecast_runtime import (
    ForecastIdentity, ForecastMode, TrialRejected,
)
from vkm_world.representations.world0.physical_forecast_operator import PhysicalPhase
from vkm_world.representations.world0.pse_block import PackedBlockMechanics
from vkm_world.representations.world0.pse_decoder import PhysicalDecoder, ResidentPrecisionError
from vkm_world.representations.world0.pse_features import FiberLayout
from vkm_world.representations.world0.r3_mechanics import R3_CONTRACT, R3Mechanics
from vkm_world.representations.world0.r3_physical_interval import build_r3_interval
from vkm_world.representations.world0.solver_capability import classify, matrix_fingerprint
from vkm_world.representations.world0.step_context import StepContext


def binding():
    a = sparse.diags((np.ones(3), np.arange(3., 7.), np.ones(3)), (-1, 0, 1), format="csr")
    layout = FiberLayout(("A", "B"), np.array([0, 2, 4]), np.arange(3))
    columns = sparse.eye(4, format="csr")
    decoder = PhysicalDecoder(a, matrix_fingerprint(a), layout, columns, columns[:, :1])
    blocks = PackedBlockMechanics(decoder, coarse_rank=1)
    model = R3Mechanics(blocks, classify(a), columns[:, 1:2])
    return model, lambda b: np.linalg.solve(a.toarray(), b)


def test_replaceable_callbacks_follow_current_parent_and_reuse_only_half_factors():
    model, direct = binding()
    identity = ForecastIdentity("interval", "test", "1" * 64, "2" * 64, "3" * 64)
    calls, builds = [], []
    force = np.arange(1., 5.)

    def propose(r, ctx):
        calls.append(("proposal", ctx.phase))
        if ctx.phase == "HALF1":
            raise ResidentPrecisionError("controlled rejection")
        return direct(r) - model.decompose(r, np.zeros(4)).raw

    def classic(b, ctx):
        calls.append(("classic", ctx.phase))
        return direct(b)

    def finish(ctx, rhs, solution):
        assert not solution.flags.writeable and not rhs.flags.writeable
        np.testing.assert_array_equal(rhs, force + ctx.parent_fields["Q"])
        np.testing.assert_allclose(solution, direct(rhs), atol=1e-14)
        return PhysicalPhase({**ctx.parent_fields, "Q": solution}, {"checked": True}, {})

    def prepare(dt):
        builds.append(dt)
        return model

    operator = build_r3_interval(
        contract=R3_CONTRACT, identity=identity, event_cursor=7, cohorts=(),
        operator_digest=lambda dt: model.operator_sha256, mechanics=prepare,
        load=lambda ctx: force + ctx.parent_fields["Q"], finish=finish,
        stage=lambda b, ctx: np.zeros_like(b), propose=propose, classic=classic,
        reference=lambda b, ctx: direct(b), guard_options={"energy_relative_tolerance": 1e-6},
        goals=lambda *_: (0., 0.), adjudicate=lambda *_: ("PASS", {}),
    )
    fields = dict(U=np.zeros(4), Q=np.zeros(4), D=np.ones(4))
    timed = operator.factors(2)
    assert not builds

    def context(name, start, parent):
        return StepContext(name, start, start + 2, identity.recipe_sha256, timed.digest, 7, parent)

    first = context("HALF1", 0, fields)
    with pytest.raises(TrialRejected):
        operator.substep(first, timed, ForecastMode.REFERENCE)
    half = operator.substep(first, timed, ForecastMode.HYBRID)
    assert not half.learned_accepted and half.route == "R3_CLASSICAL_FALLBACK"
    assert half.work["r3_proposal_error"] == "controlled rejection"
    fine = operator.substep(context("HALF2", 2, half.fields), timed, ForecastMode.HYBRID)
    assert fine.learned_accepted and fine.route == "SCALED_COMPLEMENT"
    assert fine.work["r3_final"]["energy"]["against_anchor"]
    assert builds == [2]
    assert calls == [("proposal", "HALF1"), ("classic", "HALF1"), ("proposal", "HALF2")]
    np.testing.assert_allclose(fine.fields["Q"], direct(force + direct(force)))
    np.testing.assert_array_equal(fields["Q"], np.zeros(4))


def test_reference_does_not_prepare_hybrid_and_stale_mechanics_fail_before_load():
    model, _ = binding()
    identity = ForecastIdentity("interval", "test", "1" * 64, "2" * 64, "3" * 64)
    fields = dict(U=np.zeros(4), Q=np.zeros(4), D=np.ones(4))
    builds = []
    options = dict(
        identity=identity, event_cursor=1, cohorts=(), operator_digest=lambda dt: "4" * 64,
        mechanics=lambda dt: builds.append(dt) or model, load=lambda *_: pytest.fail("stale load"),
        finish=None, stage=None, propose=None, classic=None, goals=None, adjudicate=None,
        reference_substep=lambda ctx: PhysicalPhase(dict(ctx.parent_fields), {}, {}),
    )
    with pytest.raises(ValueError, match="contract"):
        build_r3_interval(contract="old", **options)
    operator = build_r3_interval(contract=R3_CONTRACT, **options)
    timed = operator.factors(4)
    context = StepContext("FULL", 0, 4, identity.recipe_sha256, timed.digest, 1, fields)
    reference = operator.substep(context, timed, ForecastMode.REFERENCE)
    assert not reference.learned_accepted and not builds
    with pytest.raises(ValueError, match="changed operator"):
        operator.substep(context, timed, ForecastMode.HYBRID)
    assert builds == [4]
