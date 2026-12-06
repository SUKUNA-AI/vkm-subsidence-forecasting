from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from vkm_world.representations.world0.forecast_runtime import (
    ForecastIdentity, ForecastMode, ForecastRuntime, NativeTrial, StepRequest, Transition,
    native_pair, run_forecast,
)


IDENTITY = ForecastIdentity("manufactured", "test-world", "a" * 64, "b" * 64, "c" * 64)
ORIGIN = {"U": np.array([3., 4.]), "Q": np.array([1., 2.]), "D": np.ones(2),
          "cohort": np.array([9.]), "ep": np.zeros((1, 3))}


def _origin(root):
    root.mkdir()
    runtime = ForecastRuntime(root, trajectory_id=IDENTITY.trajectory_id)
    state = runtime.initialize(ORIGIN, identity=IDENTITY, clock_s=20, event_cursor=3,
                               source_sha256="d" * 64, budget={"time": 0.})
    return runtime, state


def manufacture(parent, request, mode):
    if request.transition == Transition.EVENT:
        fields = {**parent.fields, "cohort": np.append(parent.fields["cohort"], 0.)}
        return NativeTrial(parent.identity, parent.event_cursor + 1, fields, parent.budget,
                           {"status": "PASS", "event_layout_changes": {
                               "cohort": {"before": [1], "after": [2]}}}, "EVENT_ADMISSION")

    def apply(context):
        memory = context.parent_fields["Q"]
        displacement = context.parent_fields["U"]
        return {**context.parent_fields,
                "Q": memory + context.dt_s / (100. + context.dt_s) * (displacement - memory),
                "U": displacement + .01 * context.dt_s}, {"physical_memory_updated": True}

    _, fine, _, phases = native_pair(parent.fields, begin_s=parent.clock_s, end_s=request.end_s,
                                     recipe_sha256=parent.identity.recipe_sha256,
                                     cursor=parent.event_cursor, cohort_tags=("example",),
                                     operator_digest=lambda dt: f"{dt:064x}", substep=apply)
    return NativeTrial(parent.identity, parent.event_cursor, fine,
                       {"time": parent.budget["time"] + 1e-8}, {"status": "PASS"},
                       "AUTHORITATIVE_DIRECT", phases)


def test_full_atomic_parent_and_restart(tmp_path):
    runtime, parent = _origin(tmp_path / "state")
    endpoint = runtime.advance(parent, StepRequest(26), ForecastMode.REFERENCE, manufacture)
    assert endpoint.parent_generation == parent.generation
    assert endpoint.admission["phases"][2]["parent_field_sha256"] == (
        endpoint.admission["phases"][1]["result_field_sha256"])
    assert not np.array_equal(endpoint.fields["Q"], parent.fields["Q"])
    assert np.array_equal(parent.fields["Q"], ORIGIN["Q"])
    with pytest.raises(ValueError):
        parent.fields["Q"].setflags(write=True)
    cold = ForecastRuntime(runtime.root, trajectory_id="manufactured").current()
    assert cold.manifest_sha256 == endpoint.manifest_sha256
    assert cold.budget == {"time": 1e-8}
    for key in ORIGIN:
        np.testing.assert_array_equal(endpoint.fields[key], cold.fields[key])
    with pytest.raises(ValueError, match="different trajectory"):
        ForecastRuntime(runtime.root, trajectory_id="other").current()


def test_schedule_capped_and_failure_falls_back_to_actual_parent(tmp_path):
    runtime, parent = _origin(tmp_path / "state")
    observed = []
    started = []

    def execute(state, request, mode):
        started.append((state.generation, mode))
        value = manufacture(state, request, mode)
        if mode == ForecastMode.HYBRID:
            return replace(value, physical_accept=False)
        if request.end_s == 34:
            return replace(value, guards={"status": "HOLD"})
        return value

    run = run_forecast(runtime, execute, target_s=34, step_s=6, mode=ForecastMode.HYBRID,
                       next_event=lambda state: (24, "E4") if state.event_cursor == 3 else None,
                       observer=lambda state: observed.append((state.clock_s, state.event_cursor)))
    assert observed == [(20, 3), (24, 3), (24, 4), (30, 4)]
    assert run.frontier.clock_s == 30 and run.stop_reason
    assert run.attempts[0]["parent"] == run.attempts[1]["parent"] == parent.generation
    assert started[0] == (parent.generation, ForecastMode.HYBRID)
    assert started[1] == (parent.generation, ForecastMode.REFERENCE)
    assert np.array_equal(run.frontier.fields["cohort"], [9., 0.])
    assert runtime.current().generation == run.frontier.generation


@pytest.mark.parametrize("defect", ["wrong_world", "disp_only", "stale_half", "fake_learned",
                                   "lost_budget", "wrong_operator", "no_guard", "wrong_parent",
                                   "incomplete_half", "wrong_context", "wrong_dt"])
def test_bad_proposals_never_move_current(tmp_path, defect):
    runtime, parent = _origin(tmp_path / "state")

    def evaluate(state, request, mode):
        trial = manufacture(state, request, mode)
        if defect == "wrong_world":
            return replace(trial, identity=replace(state.identity, world_id="different"))
        if defect == "disp_only":
            return replace(trial, fields={"U": trial.fields["U"]})
        if defect == "stale_half":
            trial.phases[2]["parent_field_sha256"] = trial.phases[0]["parent_field_sha256"]
        if defect == "fake_learned":
            return replace(trial, learned_accepted=True, actual_route="FULL_EXACT_FALLBACK")
        if defect == "lost_budget":
            return replace(trial, budget={"other": 1e-8})
        if defect == "wrong_operator":
            trial.phases[2]["operator_sha256"] = "missing"
        if defect == "incomplete_half":
            trial.phases[1]["result_field_sha256"] = trial.phases[2]["parent_field_sha256"] = {"U": "bad"}
        if defect == "wrong_context":
            trial.phases[1]["parent_sha256"] = "e" * 64
        if defect == "wrong_dt":
            trial.phases[0]["dt_s"] = 2
        if defect == "no_guard":
            return replace(trial, guards={})
        return trial

    submitted = replace(parent, fields={**parent.fields, "Q": np.ones(2)}) if defect == "wrong_parent" else parent
    with pytest.raises((ValueError, RuntimeError)):
        runtime.advance(submitted, StepRequest(24), ForecastMode.HYBRID, evaluate)
    assert runtime.current().generation == parent.generation


def test_original_event_boundary_and_declared_memory_transfer(tmp_path):
    runtime, parent = _origin(tmp_path / "state")
    with pytest.raises(ValueError, match="event"):
        runtime.advance(parent, StepRequest(26), ForecastMode.REFERENCE, manufacture, calendar_boundary_s=24)
    with pytest.raises(ValueError, match="Diagnostic"):
        runtime.advance(parent, StepRequest(24), ForecastMode.DIAGNOSTIC, manufacture)

    def transfer(state, *_):
        fields = {**state.fields, **{key: np.append(state.fields[key], value)
                                    for key, value in (("U", 0.), ("Q", 0.), ("D", 1.))}}
        return NativeTrial(replace(state.identity, representation_sha256="f" * 64), state.event_cursor,
                           fields, state.budget,
                           {"status": "PASS", "memory_transfer": "PASS"}, "QUALIFIED_TRANSFER")

    moved = runtime.advance(parent, StepRequest(20, Transition.TRANSFER), ForecastMode.REFERENCE, transfer)
    assert moved.clock_s == parent.clock_s and moved.event_cursor == parent.event_cursor
    np.testing.assert_array_equal(moved.fields["Q"][:-1], parent.fields["Q"])
    assert moved.fields["U"].size == 3


@pytest.mark.parametrize("side,cursor", [("PRE", 3), ("POST", 4)])
def test_target_at_event_has_exact_declared_side(tmp_path, side, cursor):
    runtime, _ = _origin(tmp_path / "state")
    run = run_forecast(runtime, manufacture, target_s=24, step_s=6, mode=ForecastMode.REFERENCE,
                       target_event_side=side,
                       next_event=lambda state: (24, "E4") if state.event_cursor == 3 else None)
    assert run.stop_reason is None and run.target_event_side == side
    assert run.frontier.clock_s == 24 and run.frontier.event_cursor == cursor


def test_caller_cannot_supply_a_mutable_backing(tmp_path):
    runtime, parent = _origin(tmp_path / "state")
    backing = np.array(parent.fields["Q"])
    view = backing.view()
    view.setflags(write=False)

    def execute(state, request, mode):
        backing[:] = 90.
        np.testing.assert_array_equal(state.fields["Q"], ORIGIN["Q"])
        return manufacture(state, request, mode)

    runtime.advance(replace(parent, fields={**parent.fields, "Q": view}), StepRequest(24),
                    ForecastMode.REFERENCE, execute)


@pytest.mark.parametrize("bad_cursor,drop_cohort", [(True, False), (False, True)])
def test_event_rejects_undeclared_layout_and_noninteger_cursor(tmp_path, bad_cursor, drop_cohort):
    runtime, parent = _origin(tmp_path / "state")

    def execute(state, request, mode):
        trial = manufacture(state, request, mode)
        if bad_cursor:
            return replace(trial, event_cursor=True)
        fields = {key: value for key, value in trial.fields.items() if key != "cohort"}
        return replace(trial, fields=fields)

    with pytest.raises(ValueError):
        runtime.advance(parent, StepRequest(20, Transition.EVENT, "E4"), ForecastMode.REFERENCE,
                        execute, calendar_boundary_s=20)
    assert runtime.current().generation == parent.generation


def test_admissible_time_retry_never_inherits_rejected_half_step(tmp_path):
    runtime, parent = _origin(tmp_path / "state")

    def execute(state, request, mode):
        trial = manufacture(state, request, mode)
        if request.end_s - state.clock_s > 4:
            return replace(trial, guards={"status": "HOLD", "reason": "time estimator"})
        return trial

    def qualify_retry(state, request, reason):
        assert state.generation == parent.generation
        assert request.end_s == 28 and reason == "time estimator"
        return 4

    run = run_forecast(runtime, execute, target_s=28, step_s=8, mode=ForecastMode.REFERENCE,
                       next_event=lambda _: None, smaller_step=qualify_retry)
    assert [attempt.get("hold") for attempt in run.attempts] == ["time estimator", None, None]
    assert [step.clock_s for step in run.accepted_steps] == [24, 28]
    assert run.frontier.budget["time"] == 2e-8


@pytest.mark.parametrize("fault", ["before_pointer_replace", "after_pointer_replace"])
def test_fresh_process_recovers_native_generation_at_visibility_boundary(tmp_path, fault):
    runtime, parent = _origin(tmp_path / "state")
    test_file = Path(__file__).resolve()
    python_source = str(test_file.parents[2] / "src")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join((python_source, os.environ.get("PYTHONPATH", "")))}
    cmd = (
        "import os,runpy,sys;"
        "s=runpy.run_path(sys.argv[1]);"
        "r=s['ForecastRuntime'](sys.argv[2],trajectory_id='manufactured');"
        "r.advance(r.current(),s['StepRequest'](24),s['ForecastMode'].REFERENCE,s['manufacture'],"
        "on_phase=lambda name:os._exit(73) if name==sys.argv[3] else None)"
    )
    worker = subprocess.run([sys.executable, "-c", cmd, str(test_file), str(runtime.root), fault],
                            env=env, timeout=30)
    assert worker.returncode == 73
    check = (
        "import sys;from vkm_world.representations.world0.forecast_runtime import ForecastRuntime;"
        "s=ForecastRuntime(sys.argv[1],trajectory_id='manufactured').current();"
        "assert s.clock_s==int(sys.argv[2]);print(s.generation)"
    )
    expected_clock = 20 if fault == "before_pointer_replace" else 24
    reader = subprocess.run([sys.executable, "-c", check, str(runtime.root), str(expected_clock)],
                            env=env, check=True, capture_output=True, text=True, timeout=30)
    restored = runtime.current()
    assert reader.stdout.strip() == restored.generation
    assert (restored.generation == parent.generation) == (expected_clock == 20)
    next_state = runtime.advance(restored, StepRequest(expected_clock + 4), ForecastMode.REFERENCE, manufacture)
    assert next_state.parent_generation == restored.generation
