"""Advance an own-state B23 trajectory with qualified local-bubble Schur elimination."""

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz

from native_binding import bind_origin, matrix_digest, parser
from native_hook import LinearCandidate, advance_bound, compare_states


REGULAR_DT_S = 3_944_700
STR_LIMIT = .05
GOAL_LIMIT_M = 1.e-8
TRACE_LIMIT_M = 1.e-7
RECORDED_STATIC = ("_active_mass_kg", "_active_height_m", "_alpha_by_cohort",
                   "_registered_by_cohort", "_roof_contact_active", "_cohort_index_0")


def load_schur(path):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("p04_bound_physical_b23_schur", path)
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load the pinned local Schur implementation")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.BubbleSchur


def phase_rows(step):
    return [step["full_step"], *step["half_steps"]]


def balance_comparison(direct, trial):
    keys = ("equilibrium_relative", "trace_m", "peak_strain", "energy_relative")
    return [
        {name: abs(original[name]-reduced[name]) for name in keys}
        for original, reduced in zip(phase_rows(direct), phase_rows(trial), strict=True)
    ]


def audit_step(model, goal, reference, candidate, direct_step, candidate_step):
    details = compare_states(model, reference, candidate)
    du = candidate["U"] - reference["U"]
    dq = candidate["Q"] - reference["Q"]
    sample = -np.asarray(goal @ (du[model["free"]] / model["reduced_D"])).ravel()
    trace = model["raw_mesh"][0]["T"]
    scalar_deviation = lambda data: float(np.max(np.abs(data), initial=0.))
    observed_material = model["observer"].measure(
        du, {"local_peak_strain": 0.0, "tension_Pa": 0.0})
    max_support_strain_delta = max(observed_material[k] for k in
                                   ("exterior_max_strain", "exterior", "new_detailed_max_strain"))
    local_strain = scalar_deviation(candidate["epsilon"] - reference["epsilon"])
    max_support_strain_delta = max(max_support_strain_delta, local_strain)
    min_margin = STR_LIMIT - max(row["peak_strain"] for row in phase_rows(direct_step))
    preserved = all(np.array_equal(reference[key], candidate[key]) for key in reference if
                    key in {"active_global", "active_cut_fractions", "D", "ep", "chi"}
                    or key.endswith(RECORDED_STATIC))
    gap_difference = max((scalar_deviation(candidate[key]-reference[key])
                          for key in reference if key.endswith("_roof_gap_m")), default=0.)
    measured_U = scalar_deviation(trace @ du)
    measured_Q = scalar_deviation(trace @ dq)
    details.update(dict(
        actual_host_trace_displacement_max_abs_m=measured_U,
        actual_host_trace_memory_max_abs_m=measured_Q,
        physical_gap_max_abs_delta_m=gap_difference,
        physical_retained_support_strain_max_delta=max_support_strain_delta,
        original_strain_margin=min_margin,
        active_material_and_contact_registration_unchanged=preserved,
        mean_free_PL12_shape_delta_m=sample.tolist(),
        guards_absolute_difference=balance_comparison(direct_step, candidate_step),
    ))
    qualified = (preserved and candidate_step["status"] == "PASS"
                 and max(measured_U, measured_Q, gap_difference) <= TRACE_LIMIT_M
                 and max(scalar_deviation(sample), max(details["protected_goals_abs_m"])) <= GOAL_LIMIT_M
                 and 0 <= max_support_strain_delta < min_margin)
    return qualified, details


def run(args):
    started = time.monotonic()
    adopted, bound, fields, origin_ref, _, origin = bind_origin(args)
    program_ref = adopted.pin(args.attribution, args.attribution_sha256)
    attribution = adopted.read(program_ref)
    vector_ref = attribution["ownership"]
    solver_code = adopted.pin(args.schur, args.schur_sha256)
    goal_ref = adopted.pin(args.goal, args.goal_sha256)
    adopted.pin(vector_ref["path"], vector_ref["sha256"])
    adopted.require(attribution["status"] == "PASS_SCOPED_B20_B22_PHYSICALLY_OWNED_BUBBLE_ROWS",
                    "Only exact physically attributed B20/B22 ownership is permitted")
    with np.load(vector_ref["path"], allow_pickle=False) as vectors:
        internal = vectors["free_0"].copy()
        raw_i = vectors["raw_0"].copy()
    adopted.require(len(internal) == 27 and np.array_equal(bound.model["free"][internal], raw_i),
                    "Unexpected certified B23 interior map")
    dt = REGULAR_DT_S
    adopted.require(bound.engine.DT == dt and 1 <= args.steps <= 48, "Invalid guarded B23 forecast grid")
    goal = load_npz(goal_ref["path"]).tocsr()
    adopted.require(goal.shape == (31, len(bound.model["free"])), "Wrong native PL12 goal")
    output = args.output
    output.mkdir(parents=True, exist_ok=False)

    interval = adopted.read(bound.entry["interval_program"])
    provider = bound.engine.birth.mixed_provider(Path(interval["dependencies"]["mixed_provider"]["path"]))
    accepted = interval["operator"]["accepted_rock_recipe"]
    old_B20 = provider.engine.load_post_context(bound.store, accepted["retained_rock_recipe"])
    old_factor_path = args.history/"b20_research_ready/B20_cut_retained_01/SUCCESSOR_3944700_FACTORS"
    old_factor_refs = [adopted.pin(old_factor_path/name) for name in bound.engine.FACTORS]
    original_factor = bound.engine.reopen_factor(old_B20, dt, old_factor_path)
    setup_started = time.monotonic()
    Schur = load_schur(Path(solver_code["path"]))
    candidates = {}
    schur = {}
    for duration in (dt, dt//2):
        bound.remaining()
        exact = bound.factor(duration)
        schur[duration] = Schur(exact["A"], internal, original_factor["solve"], rtol=1.e-12)
        candidates[duration] = LinearCandidate("P04 attributed B23 B20-bubble exact Schur", matrix_digest(exact["A"]),
                                                schur[duration].solve)
    basis = {
        "origin": origin_ref, "ownership": program_ref, "native_factor_paths": bound.factor_refs,
        "prior_B20_preconditioner": old_factor_refs, "Schur": solver_code, "PL12_goal": goal_ref,
        "dt_s": dt, "steps_from_origin_target": args.steps, "implementation": adopted.pin(Path(__file__)),
        "objective_definition": "same native C1, B23 fully installed six-cohort support; 27 exact signed bubble interiors",
        "unchanged_far_field": True, "calendar_write": False, "post_origin_archived_states_used": False,
        "same_prior_independent_factor_comparison_each_step": True,
        "additional_admission": {"PL12_and_protected_goal_max_m": GOAL_LIMIT_M,
                                  "host_displacement_memory_contact_gap_max_m": TRACE_LIMIT_M,
                                  "support_strain_below_original_direct_margin": True},
        "preconditioner_is_earlier_B20_factor_not_exact_B23_full_inverse": True,
        "setup_seconds": time.monotonic()-setup_started,
    }
    clock = origin["clock_s"]
    saved = []
    if args.resume is not None:
        resume_ref = adopted.pin(args.resume, args.resume_sha256)
        resume = adopted.read(resume_ref)
        prior_program = adopted.read(resume["program"])
        key_set = set(basis) - {"steps_from_origin_target", "setup_seconds"}
        adopted.require(all(prior_program[key] == basis[key] for key in key_set),
                        "A resumed forecast changed its ownership, solver, cadence, guards or source")
        for pos, ref in enumerate(resume["accepted_steps"], start=1):
            step = adopted.read(ref)
            adopted.require(step["status"] == "PASS_SCOPED_R0_STEP"
                            and step["through_s"] == origin["clock_s"]+dt*pos, "Resume prefix not causal")
            saved.append(ref)
        adopted.require(saved and resume["through_s"] == origin["clock_s"] + dt*len(saved)
                        and resume["last_state"]["clock_s"] == resume["through_s"],
                        "Resume native state has the wrong clock")
        fields = bound.engine.birth.b14.reopened(resume["last_state"])
        clock = resume["through_s"]
        bound.tally = bound.engine.validate_budget(resume["accuracy_budget"])
        basis["resumed_from"] = resume_ref
    program = adopted.put(output/"PROGRAM.json", basis)
    last_native = None if not saved else resume["last_state"]
    failures = []
    for step in range(len(saved)+1, args.steps+1):
        bound.remaining()
        next_time = clock+dt
        interval = output/f"step_{step:03d}"
        interval.mkdir()
        prior_tally = dict(bound.tally)
        started_full = time.perf_counter()
        try:
            reference, direct_step, _ = advance_bound(adopted, bound, fields, clock, next_time,
                                                      interval/"authoritative_control", {})
        except Exception as error:
            failures.append({"through_s": next_time, "phase":"ORIGINAL_FULL_NATIVE_GUARD",
                             "reason": str(error)})
            bound.tally = prior_tally
            break
        direct_wall = time.perf_counter()-started_full
        bound.tally = dict(prior_tally)
        errors = {}
        started_r0 = time.perf_counter()
        stats_initial = {dur: len(schur[dur].calls) for dur in schur}

        def admission(candidate, trial_step):
            ok, metrics = audit_step(bound.model, goal, reference, candidate, direct_step, trial_step)
            errors.update(metrics)
            return ok

        try:
            trial, trial_step, routes = advance_bound(adopted, bound, fields, clock, next_time,
                                                       interval/"R0", candidates, accept=admission)
        except Exception as error:
            failures.append({"through_s": next_time, "phase":"R0_CANDIDATE_OR_NATIVE_GUARD",
                             "reason": str(error), "physical_comparison": errors})
            bound.tally = prior_tally
            break
        r0_wall = time.perf_counter()-started_r0
        if routes["route"] != "TRIAL_PASSED" or len(routes["linear_calls"]) != 3 or any(
                row["kind"] != "CANDIDATE_ACCEPTED" for row in routes["linear_calls"]):
            failures.append({"through_s": next_time, "phase":"R0_NATIVE_FALLBACK",
                             "reason":"A candidate at the reduced runtime required exact factor fallback",
                             "routes":routes, "physical_comparison":errors})
            bound.tally = prior_tally
            break
        fields = trial
        clock = next_time
        yearly_or_final = step % 8 == 0 or step == args.steps
        native = bound.engine.detached(interval, "R0_NATIVE.npz", fields, clock, "P04 signed B23 27 bubbles R0 native",
                                       program) if yearly_or_final else None
        accepted_ref = adopted.put(interval/"NATIVE_STEP.json", dict(
            status="PASS_SCOPED_R0_STEP", program=program, through_s=clock, prior_s=clock-dt,
            comparison=errors, candidate_routes=routes, native=native,
            full_wall_s=direct_wall, reduced_wall_s=r0_wall,
            schur_outer={str(dur): schur[dur].calls[stats_initial[dur]:] for dur in schur},
            unmodified_reference_guards=direct_step, state_field_sha256=bound.engine.fields_sha(fields),
            observed_accuracy_budget=bound.engine.budget_record(bound.tally)))
        saved.append(accepted_ref)
        if native is not None:
            last_native = native
            adopted.put(interval/"R0_RESUME.json", dict(program=program, through_s=clock,
                        accepted_steps=saved, accuracy_budget=bound.engine.budget_record(bound.tally), last_state=last_native))
        print(f"R0 step {step}/{args.steps} through {clock}, paired full/reduced {direct_wall:.3f}/{r0_wall:.3f}s",
              flush=True)
    if last_native is None or last_native["clock_s"] != clock:
        last_native = bound.engine.detached(output, "LAST_R0_PROVEN_NATIVE.npz", fields, clock,
                                            "P04 last proven accepted B23 post-step with buffer", program)
    resume_ref = adopted.put(output/"R0_RESUME.json", dict(program=program, through_s=clock,
                              accepted_steps=saved, accuracy_budget=bound.engine.budget_record(bound.tally),
                              last_state=last_native))
    return adopted.put(output/"SCOPED_R0_TRAJECTORY.json", dict(task="D13", status="SCOPED_PASS" if
        len(saved) == args.steps else "HOLD_PARTIAL_TRAJECTORY", program=program,
        scope="R0 conditional on exact B23 local bubble ownership with retained opaque host",
        actual_accepted_r0_steps=len(saved), through_s=clock, causal_checkpoint=resume_ref,
        exit_findings=failures, no_calendar_mutation=True, native_B24_transition_admitted=False,
        elapsed_s=time.monotonic()-started))


if __name__ == "__main__":
    cli = parser(__doc__)
    for arg in ("attribution", "schur", "goal"):
        cli.add_argument("--"+arg, required=True, type=Path)
        cli.add_argument("--"+arg+"-sha256", required=True)
    cli.add_argument("--steps", type=int, default=3)
    cli.add_argument("--resume", type=Path)
    cli.add_argument("--resume-sha256")
    print(json.dumps(run(cli.parse_args()), ensure_ascii=True), flush=True)
