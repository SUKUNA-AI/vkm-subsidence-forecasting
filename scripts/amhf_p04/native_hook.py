"""Use a digest-bound linear solver candidate inside the adopted B23 native step."""

import copy
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from native_binding import DT_S, bind_origin, matrix_digest, parser
from vkm_world.representations.world0.step_context import StepContext


LINEAR_RTOL = 1.0e-10
PROTECTED_GOAL_TOLERANCE_M = 1.0e-8


@dataclass(frozen=True)
class LinearCandidate:
    """The action receives only a private RHS vector, with no mutable state."""

    name: str
    expected_matrix_digest: str
    action: Callable[[np.ndarray], np.ndarray] | None = None
    context_action: Callable[[np.ndarray, StepContext], np.ndarray] | None = field(default=None, kw_only=True)

    def __post_init__(self):
        if (self.action is None) == (self.context_action is None):
            raise ValueError("declare exactly one linear candidate action")


class FactorOverrideRejected(RuntimeError):
    """Retry with the complete original factor after an alternate route failed."""


def guarded_solver(matrix, digest, dt_s, authority, candidate, calls, *, complete_override=False, context=None):
    """Reject malformed or inaccurate candidates and reuse the original factor."""
    context_evidence = {} if context is None else dict(step_context=context.provenance())

    def solve(rhs):
        begin = time.monotonic()
        reason = "NO_CANDIDATE"
        relative = None
        measured = dict(candidate_s=0.0, residual_check_s=0.0, authority_s=0.0)
        if candidate is not None:
            if candidate.expected_matrix_digest != digest:
                reason = "WRONG_OPERATOR_IDENTITY"
            elif candidate.context_action is not None and context is None:
                reason = "MISSING_STEP_CONTEXT"
            elif context is not None and (context.operator_sha256 != digest or context.dt_s != dt_s):
                reason = "WRONG_STEP_CONTEXT"
            else:
                try:
                    proposed_at = time.monotonic()
                    try:
                        if candidate.context_action is None:
                            proposal = candidate.action(rhs.copy())
                        else:
                            proposal = candidate.context_action(rhs.copy(), context)
                    finally:
                        measured["candidate_s"] = time.monotonic() - proposed_at
                    if not isinstance(proposal, np.ndarray) or proposal.shape != rhs.shape:
                        reason = "WRONG_SHAPE"
                    elif proposal.dtype != np.float64:
                        reason = "WRONG_DTYPE"
                    elif not np.isfinite(proposal).all():
                        reason = "NONFINITE"
                    else:
                        residual_started = time.monotonic()
                        relative = float(np.linalg.norm(matrix @ proposal - rhs)
                                         / max(1., np.linalg.norm(rhs)))
                        measured["residual_check_s"] = time.monotonic() - residual_started
                        if np.isfinite(relative) and relative <= LINEAR_RTOL:
                            result = proposal.copy()
                            calls.append(dict(dt_s=dt_s, kind="CANDIDATE_ACCEPTED",
                                              solver=candidate.name, relative_residual=relative,
                                              elapsed_s=time.monotonic()-begin, factor_fallback=False,
                                              timing_s=measured, **context_evidence))
                            return result
                        reason = "RESIDUAL_LIMIT"
                except (ArithmeticError, MemoryError, RuntimeError, TypeError, ValueError):
                    reason = "CANDIDATE_ERROR"
        rejected = dict(dt_s=dt_s, kind=reason,
                        solver=candidate.name if candidate is not None else "adopted_Cholesky",
                        relative_residual=relative if relative is None or np.isfinite(relative) else None,
                        **context_evidence)
        if complete_override:
            calls.append({**rejected, "elapsed_s": time.monotonic()-begin,
                          "factor_fallback": False, "complete_override_rejected": True, "timing_s": measured})
            raise FactorOverrideRejected(f"Complete alternate factor failed its trial: {reason}")
        authority_started = time.monotonic()
        result = authority(rhs)
        measured["authority_s"] = time.monotonic() - authority_started
        calls.append({**rejected, "elapsed_s": time.monotonic()-begin,
                      "factor_fallback": candidate is not None, "timing_s": measured})
        return result

    return solve


def trial_bound(bound, candidates, calls, factor_overrides=None, *, read_context=False):
    """Shadow only factor.solve on a fresh instance of the production adapter."""
    clone = copy.copy(bound)
    clone.tally = dict(bound.tally)
    factor_cache = {}
    solver_cache = {}
    overrides = factor_overrides or {}
    needs_context = read_context or any(candidate.context_action is not None for candidate in candidates.values())

    def prepare(dt):
        if dt not in factor_cache:
            overridden = dt in overrides
            if overridden:
                try:
                    factor = overrides[dt]()
                except (ArithmeticError, KeyError, MemoryError, OSError, RuntimeError, TypeError, ValueError) as error:
                    raise FactorOverrideRejected(f"Complete alternate setup failed: {error}") from error
            else:
                factor = bound.factor(dt)
            candidate = candidates.get(dt)
            digest = matrix_digest(factor["A"]) if candidate is not None or needs_context else None
            factor_cache[dt] = factor, digest, candidate, overridden
        return factor_cache[dt]

    def wrapped(dt, context=None):
        factor, digest, candidate, overridden = prepare(dt)
        return {**factor, "solve": guarded_solver(factor["A"], digest, dt, factor["solve"], candidate, calls,
                                                  complete_override=overridden, context=context)}

    def for_dt(dt):
        if dt not in solver_cache:
            solver_cache[dt] = wrapped(dt)
        return solver_cache[dt]

    def for_substep(phase, left, right, recipe, cursor, parent, cohorts):
        dt = right - left
        _, digest, _, _ = prepare(dt)
        context = StepContext(phase, left, right, recipe, digest, cursor, parent, cohorts)
        return {**wrapped(dt, context), "step_operator_sha256": digest}, context

    if needs_context:
        if not hasattr(clone, "paired_with_context"):
            raise ValueError("native adapter cannot bind current substep context")
        clone.prepare_context_factor = for_substep
    clone.factor = for_dt
    return clone


def advance_bound(adopted, bound, fields, begin, end, output, candidates, accept=None, *,
                  factor_overrides=None, read_context=False):
    """Commit accuracy tally only for a guarded trial; retry with native factor if rejected."""
    if candidates and accept is None:
        raise ValueError("A native candidate needs an explicit complete-step admission rule")
    if set(factor_overrides or {}) - set(candidates):
        raise ValueError("A complete factor override needs a jointly admitted candidate")
    bound_started = time.monotonic()
    initial = bound.engine.fields_sha(fields)
    original_tally = dict(bound.tally)
    calendar = adopted.pin(bound.store / "checkpoint.json")
    output.mkdir(parents=True, exist_ok=False)
    calls = []
    step_timing = {}

    def try_step(tag, chosen, overrides=None):
        timing = dict(snapshot_and_setup_s=0.0, adopted_step_s=0.0, extra_candidate_admission_s=0.0)
        step_timing[tag] = timing
        setup_started = time.monotonic()
        path = output / tag
        path.mkdir()
        clone = trial_bound(bound, chosen, calls, factor_overrides=overrides, read_context=read_context)
        snapshot = {name: array.copy() for name, array in fields.items()}
        timing["snapshot_and_setup_s"] = time.monotonic() - setup_started
        started = time.monotonic()
        try:
            result, record = clone.step(snapshot, begin, end, path)
        finally:
            # This includes the original solve, physical memory and step guards.
            timing["adopted_step_s"] = time.monotonic() - started
        return result, record, clone.tally

    try:
        result, step, tally = try_step("trial", candidates, factor_overrides)
        if accept is not None:
            admission_started = time.monotonic()
            try:
                accepted = accept(result, step)
            finally:
                step_timing["trial"]["extra_candidate_admission_s"] = time.monotonic() - admission_started
            if not accepted:
                raise ValueError("Additional comparison rejected the full candidate physical step")
        route = "TRIAL_PASSED"
    except (ArithmeticError, AssertionError, RuntimeError, ValueError) as error:
        if not factor_overrides and not any(row["kind"] == "CANDIDATE_ACCEPTED" for row in calls):
            raise
        bound.remaining()
        adopted.require(original_tally == bound.tally and initial == bound.engine.fields_sha(fields),
                        "Candidate attempt changed accepted physical input or budget")
        adopted.put(output / "REJECTED_TRIAL.json",
                    dict(status="REJECTED", reason=str(error), prior_clock_s=begin,
                         starting_tally=original_tally, prior_state_sha256=initial,
                         calls=list(calls)))
        result, step, tally = try_step("authoritative_retry", {})
        route = "FALLBACK_AFTER_PHYSICAL_REJECTION"
    adopted.require(initial == bound.engine.fields_sha(fields) and original_tally == bound.tally
                    and calendar == adopted.pin(bound.store / "checkpoint.json"),
                    "Detached native step changed accepted prior state, budget or calendar")
    bound.tally = dict(tally)
    return result, step, dict(
        route=route, linear_calls=calls, prior_fields_unchanged=True, calendar_write=False,
        timing=dict(end_to_end_s=time.monotonic()-bound_started, attempts=step_timing,
                    inner_solve_time_is_subset_of_adopted_step=True),
    )


def compare_states(model, reference, value):
    if reference.keys() != value.keys():
        raise ValueError("Native candidate changed state field layout")
    for key in reference:
        if reference[key].shape != value[key].shape or reference[key].dtype != value[key].dtype:
            raise ValueError(f"Native candidate changed shape or dtype for {key}")
    delta_U = (value["U"] - reference["U"]) / model["D"]
    delta_Q = (value["Q"] - reference["Q"]) / model["D"]
    return dict(raw_solver_U_over_D_max_abs=float(np.max(np.abs(delta_U))),
                raw_solver_Q_over_D_max_abs=float(np.max(np.abs(delta_Q))),
                raw_stored_U_max_abs=float(np.max(np.abs(value["U"] - reference["U"]))),
                raw_stored_Q_max_abs=float(np.max(np.abs(value["Q"] - reference["Q"]))),
                protected_goals_abs_m=np.abs(model["raw_goals"].T @ delta_U).tolist(),
                different_fields=sum(not np.array_equal(reference[k], value[k]) for k in reference),
                total_state_fields=len(reference))


def check_native(args):
    started = time.monotonic()
    adopted, bound, fields, origin_ref, _, origin = bind_origin(args)
    binding_ref = adopted.pin(args.binding, args.binding_sha256)
    binding = adopted.read(binding_ref)
    adopted.require(binding["origin"] == origin_ref and binding["dt_s"] == DT_S,
                    "D07 ALGB binding differs from the accepted origin/step")
    args.output.mkdir(parents=True, exist_ok=False)
    begin = origin["clock_s"]
    end = begin + DT_S
    base_tally = dict(bound.tally)
    engine, model = bound.engine, bound.model
    factor = bound.factor(DT_S)
    half = bound.factor(DT_S//2)
    expected = binding["outputs"]["A_NATIVE_CSR"]["matrix_digest"]
    expected_half = binding["outputs"]["A_HALF_NATIVE_CSR"]["matrix_digest"]
    adopted.require(matrix_digest(factor["A"]) == expected and matrix_digest(half["A"]) == expected_half,
                    "Recovered actual factors differ from ALGB matrix identities")
    program = adopted.put(args.output / "D07_PROGRAM.json", dict(
        origin=origin_ref, D01=binding_ref, implementation=adopted.pin(Path(__file__)),
        begin_s=begin, end_s=end, factor_bindings=bound.factor_refs, max_wall_s=args.max_wall_s,
        linear_residual_limit=LINEAR_RTOL, protected_goal_tolerance_m=PROTECTED_GOAL_TOLERANCE_M,
        validation="baseline, actual FP64 mixed-precision iterative refinement candidate, bad proposals, physical rollback, cold state",
        first_candidate_may_use_reference_factor=True, speedup_claim=False, calendar_write=False))

    base, base_step, base_hook = advance_bound(adopted, bound, fields, begin, end,
                                               args.output / "baseline", {})
    baseline_tally = dict(bound.tally)
    adopted.require(all(row["kind"] == "NO_CANDIDATE" for row in base_hook["linear_calls"]),
                    "Baseline called a candidate")

    def refined(factors):
        def action(rhs):
            rough = factors["solve"](rhs).astype(np.float32).astype(np.float64)
            return rough + factors["solve"](rhs - factors["A"] @ rough)
        return action

    good = {
        DT_S: LinearCandidate("mixed_precision_refinement_with_same_factor", expected, refined(factor)),
        DT_S//2: LinearCandidate("mixed_precision_refinement_with_same_factor", expected_half, refined(half)),
    }

    observed_candidate_comparisons = []

    def compare_candidate(value, step):
        errors = compare_states(model, base, value)
        observed_candidate_comparisons.append(errors)
        return (
            step["status"] == "PASS"
            and max(errors["protected_goals_abs_m"]) <= PROTECTED_GOAL_TOLERANCE_M
        )

    bound.tally = dict(base_tally)
    candidate, candidate_step, reported = advance_bound(
        adopted, bound, fields, begin, end, args.output/"candidate", good, accept=compare_candidate)
    adopted.put(args.output / "D07_CANDIDATE_COMPARISON.json",
                dict(comparisons=observed_candidate_comparisons, candidate_hook=reported,
                     full_coordinates_reported_not_used_as_a_separate_goal=True))
    adopted.require(len(reported["linear_calls"]) == 3 and
                    all(row["kind"] == "CANDIDATE_ACCEPTED" for row in reported["linear_calls"]),
                    "Independent D07 path did not actually consume a candidate at each native solve")
    accepted = engine.detached(args.output, "D07_NATIVE_CANDIDATE.npz", candidate, end,
                               "P04 D07 adopted guarded native step with digest-bound callback", program)
    engine.compare(engine.birth.b14.reopened(accepted), candidate)

    first_bad_call = True

    def bad_half(rhs):
        nonlocal first_bad_call
        if first_bad_call:
            first_bad_call = False
            return np.full_like(rhs, np.nan)
        return np.empty(0)

    bad = {DT_S: LinearCandidate("wrong_basis", expected_half, lambda rhs: rhs),
           DT_S//2: LinearCandidate("malformed", expected_half, bad_half)}
    bound.tally = dict(base_tally)
    fallback, _, fallback_report = advance_bound(adopted, bound, fields, begin, end,
                                                   args.output / "bad_candidates", bad, accept=compare_candidate)
    engine.compare(fallback, base)
    adopted.require(bound.tally == baseline_tally
                    and [row["kind"] for row in fallback_report["linear_calls"]]
                    == ["WRONG_OPERATOR_IDENTITY", "NONFINITE", "WRONG_SHAPE"],
                    "Malformed candidates did not fall back exactly")

    bound.tally = dict(base_tally)
    retried, _, retry = advance_bound(adopted, bound, fields, begin, end,
                                       args.output/"reject_after_native_trial", good,
                                       accept=lambda value, step: False)
    engine.compare(retried, base)
    adopted.require(retry["route"] == "FALLBACK_AFTER_PHYSICAL_REJECTION" and bound.tally == baseline_tally,
                    "A discarded guarded step was not rolled back exactly")
    return adopted.put(args.output/"D07_NATIVE_HOOK.json", dict(
        task="D07", status="SCOPED_PASS", scope="ACTUAL_FIRST_POSITIVE_NATIVE_B23_STEP_AND_TRANSACTIONAL_HOOK",
        program=program, source_origin=origin_ref, d01=binding_ref, clock_s=end, dt_s=DT_S,
        baseline_step=base_step, candidate_step=candidate_step, accepted=candidate_step["status"] == "PASS",
        candidate_calls=reported, rejected_linear_candidates=fallback_report, rejected_trial_fallback=retry,
        native_successor=accepted, protected_comparison=compare_states(model, base, candidate),
        state_fields=engine.fields_sha(candidate), cold_restart_byte_equal=True,
        state_historical_prefix_count=len(origin["committed_ids"]),
        fallback_to_same_input_and_original_factors=True, calendar_write=False,
        trained_candidate_used=False, native_model_admitted=False, elapsed_s=time.monotonic()-started))


if __name__ == "__main__":
    cli = parser(__doc__)
    cli.add_argument("--binding", type=Path, required=True)
    cli.add_argument("--binding-sha256", required=True)
    print(json.dumps(check_native(cli.parse_args()), ensure_ascii=True), flush=True)
