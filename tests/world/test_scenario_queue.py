"""Only manufactured branches and curves. No forecast data or numerical campaigns."""
from dataclasses import replace
from pathlib import Path
import runpy

import numpy as np
import pytest

from vkm_world.representations.world0.forecast_runtime import (
    ForecastIdentity, ForecastMode, ForecastRuntime, NativeTrial, native_pair,
)
from vkm_world.uncertainty.scenario_queue import Estimate, Request, ResearchPolicy, plan, run_reference


SCRIPTS = Path(__file__).resolve().parents[2] / "scripts" / "amhf_scenario"
POLICY = ResearchPolicy(10., 2., .25, 17)  # Test fixture only.


def job(i):
    identity = ForecastIdentity("shared-label", "synthetic", "a"*64, f"{i:064x}", "b"*64)
    return Request(identity, f"{i+20:064x}", 4, 8, "PRE", i / 100)


def test_no_model_never_discards_or_invents():
    jobs = [job(0), job(1)]
    queue = plan(jobs, budget=0)
    assert queue.over_budget == 2 and not queue.deferred and not queue.additional
    assert {e.request for e in queue.required} == set(jobs)
    assert all(e.reason == "DIRECT" and e.upper_mm is None and e.estimate is None for e in queue.required)
    with pytest.raises(ValueError):
        plan([jobs[0], replace(jobs[0], target_s=10)])
    with pytest.raises(ValueError):
        plan(jobs, estimates={replace(jobs[0], side="POST"): Estimate(1., 1., True)}, policy=POLICY)


def test_mandatory_controls_and_priorities_do_not_depend_on_file_order():
    jobs = [job(i) for i in range(10)]
    scores = [Estimate(9., 1., True), Estimate(1., 2., True), Estimate(1., .1, False),
              Estimate(0., .1, None), Estimate(np.nan, 0., True), Estimate(2., -1., True)]
    scores.extend(Estimate(float(i), .5, True) for i in range(3))
    estimates = dict(zip(jobs, scores))
    q = plan(jobs, budget=1, estimates=estimates, policy=POLICY)
    assert q == plan(reversed(jobs), budget=1, estimates=estimates, policy=POLICY)
    assert q.over_budget == 7 and len(q.deferred) == 2 and not q.additional
    reasons = {e.request: e.reason for e in q.required}
    assert [reasons[j] for j in jobs[:6]] == [
        "CRITICAL", "UNCERTAIN", "OUTSIDE_OR_UNKNOWN", "OUTSIDE_OR_UNKNOWN", "UNUSABLE", "UNUSABLE"]
    assert reasons[jobs[-1]] == "DIRECT" and list(reasons.values()).count("CONTROL") == 1
    assert {e.request for e in q.required + q.deferred} == set(jobs)
    assert q.deferred[0].upper_mm > q.deferred[1].upper_mm
    more = plan(jobs, budget=9, estimates=estimates, policy=POLICY)
    assert more.required == q.required and more.additional == q.deferred[:1]


@pytest.mark.parametrize("changes", [dict(target_s=7), dict(origin_s=-2), dict(side="other"),
                                     dict(weight=-1), dict(weight=np.nan), dict(parent_manifest_sha256="")])
def test_bad_request(changes):
    with pytest.raises(ValueError):
        replace(job(1), **changes)


def test_reference_requires_bound_parent_and_uses_native_guards(tmp_path):
    identity = job(1).identity
    runtime = ForecastRuntime(tmp_path, trajectory_id=identity.trajectory_id)
    parent = runtime.initialize(dict(U=np.ones(1), Q=np.zeros(1), D=np.ones(1)), identity=identity,
                                clock_s=4, event_cursor=0, source_sha256="3"*64, budget={"time": 0.})
    request = Request.from_state(parent, target_s=8, side="PRE")
    queue = runpy.run_path(str(SCRIPTS / "plan_native.py"))["preview"]([tmp_path], 8, "PRE")
    assert queue["source_index"] == {request.parent_manifest_sha256: 0}
    assert runtime.current().generation == parent.generation

    def execute(state, step, mode):
        assert mode == ForecastMode.REFERENCE

        def update(context):
            return {**context.parent_fields, "Q": context.parent_fields["Q"] + context.dt_s}, {}

        _, fine, _, phases = native_pair(state.fields, begin_s=state.clock_s, end_s=step.end_s,
                                        recipe_sha256=identity.recipe_sha256, cursor=0,
                                        cohort_tags=("example",), operator_digest=lambda dt: f"{dt:064x}",
                                        substep=update)
        return NativeTrial(identity, 0, fine, state.budget, {"status": "PASS"}, "AUTHORITATIVE_DIRECT", phases)

    options = dict(step_s=4, next_event=lambda state: (8, "event"))
    with pytest.raises(ValueError, match="Native parent"):
        run_reference(replace(request, identity=job(2).identity), runtime, execute, **options)
    assert runtime.current().generation == parent.generation
    result = run_reference(request, runtime, execute, **options)
    assert result.stop_reason is None and result.frontier.clock_s == 8
    assert result.frontier.event_cursor == 0 and result.frontier.fields["Q"][0] == 4.
    assert parent.fields["Q"][0] == 0
    with pytest.raises(ValueError, match="Native parent"):
        run_reference(request, runtime, execute, **options)


def test_surface_sign_reference_width_and_corruption():
    audit = runpy.run_path(str(SCRIPTS / "audit_norton.py"))
    x = np.arange(3, dtype=float)
    c = dict(x_m=x, profiles_mm={"1": [0., 20., 0.]}, half_model=False, case_id="check")
    m = dict(s_max_mm=20., tilt_max_mm_per_m=20., w10mm_m=1.)
    data = {"origin": np.zeros(3), 1: np.array([.01, -.01, .01])}
    ref = {1: np.full(3, .01)}
    assert audit["verify_profile"](c, x, data, ref, 1, m) == pytest.approx(m)
    assert audit["width"](x, np.ones(3), False) is None
    with pytest.raises(ValueError):
        audit["verify_profile"](c, x, data, None, 1, m)
    with pytest.raises(ValueError):
        audit["keyed"]([c, c])
