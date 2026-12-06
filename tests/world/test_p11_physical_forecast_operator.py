import numpy as np
import pytest

from vkm_world.representations.world0.forecast_runtime import (
    ForecastIdentity, ForecastMode, ForecastRuntime, StepRequest, Transition, TrialRejected,
)
from vkm_world.representations.world0.physical_forecast_operator import (
    PhysicalForecastOperator, PhysicalPhase, TimedOperator, choose_certified_representation, retained_port_work,
)


def test_native_operator_uses_current_half_memory_and_rejects_unqualified_event(tmp_path):
    identity = ForecastIdentity("P11", "manufactured", "1" * 64, "2" * 64, "3" * 64)
    store = ForecastRuntime(tmp_path / "accepted", trajectory_id=identity.trajectory_id)
    store.root.mkdir()
    native = {"U": np.array([3.]), "Q": np.array([0.]), "D": np.ones(1)}
    origin = store.initialize(native, identity=identity, clock_s=0, event_cursor=7,
                              source_sha256="4" * 64, budget={"time": 0.})
    seen = []

    def phase(context, timed, mode):
        assert context.dt_s == timed.dt_s and context.operator_sha256 == timed.digest
        seen.append((context.phase, context.parent_fields["Q"][0]))
        memory = (context.parent_fields["Q"] + timed.dt_s * context.parent_fields["U"]) / (1. + timed.dt_s)
        return PhysicalPhase({**context.parent_fields, "Q": memory}, {"gate": 1.}, {"sign": -1.})

    def admissible(summaries, error, budget):
        assert len(summaries) == 3 and budget["time"] == error[0] == 0.
        return "PASS", {}

    operator = PhysicalForecastOperator(identity=identity, event_cursor=7, cohorts=("A",),
        factors=lambda duration: TimedOperator(duration, str(duration) * 64, None),
        substep=phase, goals=lambda *_: (0., 0.), adjudicate=admissible)
    endpoint = store.advance(origin, StepRequest(2), ForecastMode.REFERENCE, operator)
    assert seen == [("FULL", 0.), ("HALF1", 0.), ("HALF2", 1.5)]
    np.testing.assert_array_equal(endpoint.fields["Q"], [2.25])

    with pytest.raises(TrialRejected, match="No admitted native EVENT"):
        store.advance(endpoint, StepRequest(2, Transition.EVENT, "A8"), ForecastMode.REFERENCE,
                      operator, calendar_boundary_s=2)
    assert store.current().generation == endpoint.generation


def test_qualified_adaptation_preserves_the_original_limit():
    measured = dict(residual=.05, strain=1.02, energy=.8, goal=.9)
    fine = dict(residual=.05, strain=.75, energy=.8, goal=.45)
    assert choose_certified_representation("L1", measured, [("L2", "PASS", fine, 2.)]) == "L2"
    assert choose_certified_representation("L1", measured, [("L2", "HOLD", fine, 2.)]) is None
    assert choose_certified_representation("L1", fine, [("L2", "PASS", fine, 2.)]) == "L1"


def test_unchanged_work_gate_distinguishes_cancellation_and_wrong_port():
    old = np.array([-300.])
    delta = np.array([1.e-14])
    new = old + delta
    mass = np.array([1.e8])
    force_work = -float((mass * 9.80665 @ delta))
    assert old[0] == new[0] and abs(force_work) > 1e-7
    repaired = retained_port_work(old, new, delta, mass, 9.80665, force_work)
    assert repaired["scenario_deposition_input_J"] == 0.
    assert repaired["glued_port_virtual_work_relative"] < 1e-15
    assert retained_port_work(old, new, -delta, mass, 9.80665, force_work)[
        "glued_port_virtual_work_relative"] > 1e-7
    with pytest.raises(ValueError, match="incompatible"):
        retained_port_work(old, new, 1.e5 * delta, mass, 9.80665, force_work)
