"""Use the adopted physical transition as a parameterized native forecast operator."""

from dataclasses import dataclass
from math import fsum, isfinite
import re
from typing import Callable

import numpy as np

from .forecast_runtime import ForecastMode, NativeTrial, Transition, TrialRejected, native_pair
from .step_context import StepContext


@dataclass(frozen=True)
class TimedOperator:
    """Prepared native operator on its exact discretization and duration."""

    dt_s: int
    digest: str
    factors: object

    def __post_init__(self):
        if type(self.dt_s) is not int or self.dt_s <= 0 or not re.fullmatch(r"[a-f0-9]{64}", self.digest):
            raise ValueError("A timed factor requires a positive duration and exact operator digest")


@dataclass(frozen=True)
class PhysicalPhase:
    fields: dict
    guards: dict
    work: dict
    route: str = "REFERENCE_DIRECT_NATIVE"
    learned_accepted: bool = False


class PhysicalForecastOperator:
    """Assemble native pairs on current state while keeping original adjudication."""

    def __init__(
        self, *, identity, event_cursor, cohorts, factors: Callable[[int], TimedOperator],
        substep: Callable[[StepContext, TimedOperator, ForecastMode], PhysicalPhase],
        goals, adjudicate, events=None, transfers=None,
    ):
        self.identity = identity
        self.event_cursor = event_cursor
        self.cohorts = tuple(cohorts)
        self.factors = factors
        self.substep = substep
        self.goals = goals
        self.adjudicate = adjudicate
        self.adapters = {Transition.EVENT: events, Transition.TRANSFER: transfers}

    def __call__(self, parent, request, mode):
        if parent.identity != self.identity or parent.event_cursor != self.event_cursor:
            raise TrialRejected("The physical operator is not bound to the current world, recipe and cursor")
        if request.transition is not Transition.INTERVAL:
            adapter = self.adapters.get(request.transition)
            if adapter is None:
                raise TrialRejected(f"No admitted native {request.transition} adapter on this representation")
            return adapter(parent, request, mode)

        duration = request.end_s - parent.clock_s
        if duration <= 0 or duration % 2:
            raise ValueError("A native paired step requires an even positive physical duration")
        prepared = {dt: self.factors(dt) for dt in (duration, duration // 2)}
        if any(factor.dt_s != dt for dt, factor in prepared.items()):
            raise ValueError("A factor is bound to another physical time interval")
        receipts = []

        def substep(context):
            trial = self.substep(context, prepared[context.dt_s], mode)
            receipts.append(dict(phase=context.phase, summary=trial.guards, work=trial.work,
                                 route=trial.route, learned_accepted=trial.learned_accepted))
            return trial.fields, trial.guards

        full, fine, summaries, phases = native_pair(
            parent.fields, begin_s=parent.clock_s, end_s=request.end_s,
            recipe_sha256=parent.identity.recipe_sha256, cursor=parent.event_cursor,
            cohort_tags=self.cohorts, operator_digest=lambda dt: prepared[dt].digest, substep=substep,
        )
        error = np.asarray(self.goals(full, fine), dtype=np.float64)
        if error.shape != (2,) or not np.isfinite(error).all() or np.any(error < 0.):
            raise ValueError("The original paired goals must supply both finite absolute discrepancies")
        tally = {**parent.budget, "time": parent.budget["time"] + float(error[0])}
        decision, details = self.adjudicate(summaries, error, tally)
        if decision != "PASS":
            raise TrialRejected(f"Original cumulative physical criteria: {details}")

        chosen = [item for item in receipts[1:] if item["learned_accepted"]]
        if chosen and mode is not ForecastMode.HYBRID:
            raise ValueError("The reference route cannot claim learned acceptance")
        route = next((name for name in ("WARM_ITERATIVE", "SCALED_COMPLEMENT", "RAW_ACCEPTED")
                      if any(row["route"] == name for row in chosen)), None)
        if chosen and route is None:
            raise ValueError("The accepted hybrid contribution must use an existing admitted correction route")
        return NativeTrial(
            parent.identity, parent.event_cursor, fine, tally,
            {"status": "PASS", "original_details": details, "goal_error_m": error.tolist(),
             "physical_phase_receipts": receipts},
            route or receipts[-1]["route"], phases, learned_accepted=bool(chosen),
        )


def choose_certified_representation(current, diagnostics, alternatives):
    """Rank qualified local representation changes by goal, then work efficiency.

    The caller supplies measured violation ratios against the unchanged physical
    criteria and a list of transfers accepted by the owning physical adapter.
    """
    metrics = ("residual", "strain", "energy", "goal")
    keys = set(metrics)
    if set(diagnostics) != keys or any(not isfinite(value) or value < 0. for value in diagnostics.values()):
        raise ValueError("Adaptation indicators must be dimensionless nonnegative measured ratios")
    active = {key: value for key, value in diagnostics.items() if value > 1.}
    if not active:
        return current
    choices = []
    for candidate, transfer, predicted_ratios, wall_s in alternatives:
        if set(predicted_ratios) != keys or any(not isfinite(r) or r < 0. for r in predicted_ratios.values()):
            raise ValueError("Candidate adaptation indicators must use the same physical criteria")
        if (candidate == current or transfer != "PASS" or not isfinite(wall_s) or wall_s <= 0.
                or any(r > 1. for r in predicted_ratios.values())):
            continue
        gain = sum(value - predicted_ratios[key] for key, value in active.items())
        choices.append((predicted_ratios["goal"], -gain / wall_s, candidate))
    return min(choices)[2] if choices else None


def retained_port_work(prior_elevation, final_elevation, increment, mass, gravity, force_work):
    """Evaluate the same fixed-mass work invariant without subtracting large elevations."""
    before, after, delta, mass = map(
        lambda value: np.asarray(value, dtype=np.float64),
        (prior_elevation, final_elevation, increment, mass),
    )
    if (before.ndim != 1 or not before.shape == after.shape == delta.shape == mass.shape or
            not all(np.isfinite(value).all() for value in (before, after, delta, mass)) or
            np.any(mass <= 0.) or not isfinite(gravity) or gravity <= 0. or not isfinite(force_work)):
        raise ValueError("Invalid fixed-mass signed floor work inputs")
    endpoint_difference = after - before
    ordering_tolerance = 4. * np.spacing(np.maximum(1., np.maximum(np.abs(before), np.abs(after))))
    if np.any(np.abs(delta - endpoint_difference) > ordering_tolerance):
        raise ValueError("The increment trace is incompatible with absolute floor elevations")
    independent = -fsum(gravity * mass * delta)
    relative = abs(independent - force_work) / max(1., abs(independent), abs(force_work))
    return dict(fill_stored_energy_change_J=-independent, scenario_deposition_input_J=0.,
                floor_work_on_rock_J=force_work, glued_port_virtual_work_relative=relative,
                floor_energy_residual_J=independent-force_work,
                reference_elevation="same signed floor trace applied to authoritative displacement increment")
