"""Use the qualified resident factor provider in the shared B23 executor."""

from dataclasses import asdict
from pathlib import Path
from time import perf_counter
import copy

import numpy as np

from vkm_world.representations.world0.correction_contract import assess_correction
from vkm_world.representations.world0.event_state_io import array_digest, signature
from vkm_world.representations.world0.resident_factor import BoundFactorMatrix, FactorScope


class ResidentB23Plan:
    """Prepare native linear candidates and a same-parent whole-step audit."""

    def __init__(self, *, adopted, bound, goal_rows, output, matrix_sha256, scales,
                 cache, reservation_bytes, backend_version, law_sha256, stop_requested):
        if set(matrix_sha256) != set(scales):
            raise ValueError("The archived scale is required for every qualified native tangent")
        self.adopted = adopted
        self.bound = bound
        self.goal_rows = goal_rows
        self.output = Path(output)
        self.cache = cache
        self.reservation_bytes = reservation_bytes
        self.backend_version = backend_version
        self.law_sha256 = law_sha256
        self.stop_requested = stop_requested
        self.constraints_sha256 = array_digest(bound.model["free"])
        self.cohort_bindings = {row["tag"]: signature(row["binding"]) for row in bound.cohorts}
        self.factors = {dt: bound.factor(dt) for dt in matrix_sha256}
        self.operators = {
            dt: BoundFactorMatrix(self.factors[dt]["A"], expected_matrix_sha256=digest, scale=scales[dt])
            for dt, digest in matrix_sha256.items()
        }

    def __call__(self, parent, request):
        from native_hook import LinearCandidate, advance_bound
        from run_native_forecast import SolverPlan
        from run_scoped_r0 import audit_step

        if self.stop_requested() or self.bound.recipe_sha256 != parent.identity.recipe_sha256:
            raise ValueError("Resident B23 authorization or exact recipe changed")
        duration = request.end_s - parent.clock_s
        intervals = (duration, duration // 2)
        if duration % 2 or any(dt not in self.operators for dt in intervals):
            raise ValueError("The resident plan requires both exact time-step tangents")

        authority = copy.copy(self.bound)
        authority.tally = dict(parent.budget)
        output = self.output / f"reference_{parent.clock_s}_{request.end_s}"
        authority_at = perf_counter()
        reference_state, reference_step, _ = advance_bound(
            self.adopted, authority, parent.fields, parent.clock_s, request.end_s, output, {})
        authority_s = perf_counter() - authority_at
        actions = tuple(_ResidentAction(self, parent, dt) for dt in intervals)
        candidates = {
            action.dt: LinearCandidate("P10_CUDSS_RESIDENT_FP64",
                                       self.operators[action.dt].original_sha256, context_action=action)
            for action in actions
        }

        def verify_complete(fields, step):
            started = perf_counter()
            passed, metrics = audit_step(self.bound.model, self.goal_rows, reference_state,
                                         fields, reference_step, step)
            actions[-1].witnesses.append(dict(
                phase="COMPLETE", passed=bool(passed), metrics=metrics, authority_reference_s=authority_s,
                whole_step_check_s=perf_counter() - started))
            if not passed:
                self.cache.invalidate()
            return passed

        return SolverPlan(candidates, verify_complete, "RESIDENT_DIRECT", phase_actions=actions)


class _ResidentAction:
    def __init__(self, plan, parent, dt):
        self.plan = plan
        self.parent = parent
        self.dt = dt
        self.witnesses = []

    def __call__(self, rhs, context):
        from integrate_causal import split_native_rhs
        from run_scoped_r0 import RECORDED_STATIC

        plan = self.plan
        matrix = plan.operators[self.dt]
        if (plan.stop_requested() or context.dt_s != self.dt
                or context.operator_sha256 != matrix.original_sha256
                or context.event_cursor != self.parent.event_cursor
                or context.recipe_sha256 != self.parent.identity.recipe_sha256
                or len(context.parent_fields) != len(self.parent.fields)):
            raise ValueError("The current native substep differs from its resident scope")
        contact_state = {key: value for key, value in context.field_sha256.items()
                         if key.endswith(RECORDED_STATIC) or key in ("active_global", "active_cut_fractions")}
        scope = FactorScope(
            self.parent.identity.representation_sha256, plan.constraints_sha256, plan.law_sha256,
            signature(dict(installed=plan.cohort_bindings, tags=context.cohort_tags, states=contact_state)),
            self.parent.identity.calendar_sha256, context.recipe_sha256, context.dt_s, context.event_cursor,
        )
        witness = dict(context=context.provenance(), factor_scope=asdict(scope))
        self.witnesses.append(witness)
        cpu = plan.factors[self.dt]
        started = perf_counter()
        rebuilt, _, _ = split_native_rhs(plan.bound, cpu, context)
        deviation = float(np.linalg.norm(rhs - rebuilt) / max(1., np.linalg.norm(rhs)))
        witness.update(rhs_rebuild_error=deviation, rhs_rebuild_s=perf_counter() - started)
        if not np.isfinite(deviation) or deviation > 5e-14:
            raise ArithmeticError("Current candidate RHS differs from the original hereditary law")
        try:
            result = plan.cache.solve(matrix, rhs, scope, reservation_bytes=plan.reservation_bytes,
                                      device="cuda:0", stream="private", backend_version=plan.backend_version)
            started = perf_counter()
            reference = cpu["solve"](rhs)
            witness["authority_solve_s"] = perf_counter() - started
            assessment = assess_correction(
                cpu["A"], rhs, result.value, reference=reference, goal_rows=plan.goal_rows,
                relative_tolerance=1e-10, energy_relative_tolerance=1e-6, goal_absolute_tolerance=1e-8)
            witness.update(assessment=asdict(assessment), lifecycle=result.lifecycle, setup_s=result.setup_s,
                           solve_s=result.solve_s, native_phases=dict(result.backend_metrics))
            if not assessment.passed:
                raise ArithmeticError("Original native numerical acceptance failed")
        except (ArithmeticError, RuntimeError, ValueError) as error:
            witness["rejection"] = str(error)
            plan.cache.invalidate(scope)
            raise
        return result.value
