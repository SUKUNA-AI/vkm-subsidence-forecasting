"""Own B23 forecast through the established same-clock B24 bridge frontier."""

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz

from native_binding import bind_origin, matrix_digest, parser
from native_hook import LinearCandidate, advance_bound
from run_scoped_r0 import GOAL_LIMIT_M, REGULAR_DT_S, TRACE_LIMIT_M, audit_step, load_schur


FRONTIER_S = 2_410_211_700
EXPECTED_BUBBLES = 2_979
EXPECTED_PRISMS = 182


def build_r0_port_solver(adopted, bound, args):
    refs = {key: adopted.pin(getattr(args, key), getattr(args, key + "_sha256"))
            for key in ("ownership", "solver", "goal")}
    receipt = adopted.read(refs["ownership"])
    arrays = receipt["ownership"]
    adopted.pin(arrays["path"], arrays["sha256"])
    with np.load(arrays["path"], allow_pickle=False) as vectors:
        interior = vectors["free_0"].copy()
        raw = vectors["raw_0"].copy()
    adopted.require(len(interior) == EXPECTED_BUBBLES
                    and np.array_equal(bound.model["free"][interior], raw),
                    "Wrong signed B23 physical ownership or free/raw map")
    positions = {key: index for index, key in enumerate(interior)}
    by_prism = [np.array([positions[key] for key in row["eliminated_free"]], dtype=int)
                for row in receipt["owned_prisms"]]
    adopted.require(len(by_prism) == EXPECTED_PRISMS
                    and np.array_equal(np.sort(np.concatenate(by_prism)), np.arange(len(interior))),
                    "Physical interior is omitted or assigned to multiple owner prisms")
    goal = load_npz(refs["goal"]["path"]).tocsr()
    adopted.require(goal.shape == (31, len(bound.model["free"])), "Wrong native PL12 observation goal")

    interval = adopted.read(bound.entry["interval_program"])
    provider = bound.engine.birth.mixed_provider(Path(interval["dependencies"]["mixed_provider"]["path"]))
    accepted = interval["operator"]["accepted_rock_recipe"]
    old_B20 = provider.engine.load_post_context(bound.store, accepted["retained_rock_recipe"])
    old_factor_path = args.history/"b20_research_ready/B20_cut_retained_01/SUCCESSOR_3944700_FACTORS"
    old_factor_refs = [adopted.pin(old_factor_path/name) for name in bound.engine.FACTORS]
    original_factor = bound.engine.reopen_factor(old_B20, REGULAR_DT_S, old_factor_path)
    sys.path.insert(0, str(args.ownership.parent.parent))
    Schur = load_schur(Path(refs["solver"]["path"]))
    candidates = {}
    solvers = {}
    for dt in (REGULAR_DT_S, REGULAR_DT_S//2):
        bound.remaining()
        exact = bound.factor(dt)
        solvers[dt] = Schur(exact["A"], interior, original_factor["solve"],
                            rtol=1.e-12, groups=by_prism)
        candidates[dt] = LinearCandidate("P04 Schur in 182 B23 physical owner prisms",
                                         matrix_digest(exact["A"]), solvers[dt].solve)
    refs["prior_B20_preconditioner"] = old_factor_refs
    refs["full_and_half_B23_factors"] = bound.factor_refs
    return refs, goal, candidates, solvers


def sequence(adopted, bound, fields, clock, horizon, output, program, goal, candidates, solvers,
             native_scope, ica_start=0, compare_first=None):
    """Causal detached chain. Comparison uses the same candidate parent at each epoch."""
    dt = REGULAR_DT_S
    saved = []
    figures = []
    failures = []
    last_native = None
    for step in range(ica_start+1, ica_start+1+(horizon-clock)//dt):
        bound.remaining()
        to_clock = clock+dt
        folder = output/f"step_{step:03d}"
        folder.mkdir(exist_ok=False)
        starting_budget = dict(bound.tally)
        direct_wall = None
        try:
            if compare_first is not None and not saved:
                reference, direct_step = compare_first
            else:
                t = time.perf_counter()
                reference, direct_step, _ = advance_bound(adopted, bound, fields, clock,
                                                          to_clock, folder/"direct", {})
                direct_wall = time.perf_counter()-t
        except Exception as error:
            failures.append(dict(status="HOLD_ORIGINAL_NATIVE_GUARD", target_clock_s=to_clock, reason=str(error)))
            bound.tally = starting_budget
            break
        bound.tally = dict(starting_budget)
        comparison = {}

        def admit(trial, trial_step):
            decision, metrics = audit_step(bound.model, goal, reference, trial, direct_step, trial_step)
            comparison.update(metrics)
            return decision

        t = time.perf_counter()
        cursors = {k: len(v.calls) for k,v in solvers.items()}
        try:
            trial, trial_step, route = advance_bound(adopted, bound, fields, clock, to_clock,
                                                      folder/"R0", candidates, accept=admit)
        except Exception as error:
            failures.append(dict(status="HOLD_CANDIDATE_OR_NATIVE_GUARD", target_clock_s=to_clock, reason=str(error)))
            bound.tally = starting_budget
            break
        trial_wall = time.perf_counter()-t
        if route["route"] != "TRIAL_PASSED" or len(route["linear_calls"]) != 3 or any(
                row["kind"] != "CANDIDATE_ACCEPTED" for row in route["linear_calls"]):
            failures.append(dict(status="HOLD_REDUCED_CANDIDATE", target_clock_s=to_clock,
                                 comparison=comparison, route=route))
            bound.tally = starting_budget
            break
        extra = float(max(comparison["protected_goals_abs_m"]))
        solver_budget = {**bound.tally, "solver_and_memory": bound.tally["solver_and_memory"] + extra}
        try:
            bound.engine.validate_budget(bound.engine.budget_record(solver_budget))
        except ValueError as error:
            failures.append(dict(status="HOLD_COMBINED_NUMERICAL_BUDGET", target_clock_s=to_clock, reason=str(error)))
            bound.tally = starting_budget
            break
        bound.tally = solver_budget
        fields = trial
        clock = to_clock
        target = (clock - adopted.clock(2004)) % (8*dt) == 0 or clock == horizon
        if target:
            last_native = bound.engine.detached(folder, "R0_NATIVE.npz", fields, clock, native_scope, program)
        selected = adopted.put(folder/"R0_STEP.json", dict(
            status="PASS_SCOPED_R0_STEP", program=program, through_s=clock, prior_s=clock-dt,
            state_field_sha256=bound.engine.fields_sha(fields),
            checkpoint=last_native if target else None, paired_original_solver=adopted.pin(
                folder/"direct"/"trial"/f"STEP_{clock}.json") if direct_wall is not None else "B24_L2_adopted_probe",
            candidate=adopted.pin(folder/"R0"/"trial"/f"STEP_{clock}.json"),
            elapsed_s=dict(direct_paired=direct_wall, reduced_paired_with_checks=trial_wall),
            solver_calls=route, schur_outer={str(k): v.calls[cursors[k]:] for k,v in solvers.items()},
            measured_errors=comparison, accuracy_budget=bound.engine.budget_record(bound.tally)))
        saved.append(selected)
        if target:
            figures.append(dict(clock_s=clock, native=last_native, receipt=selected))
            adopted.put(folder/"R0_CHECKPOINT.json", dict(program=program, through_s=clock,
                        own_native=last_native, steps=saved, reported_points=figures,
                        accuracy_budget=bound.engine.budget_record(bound.tally)))
            print(f"R0 cold checkpoint at {clock}, paired steps {len(saved)}", flush=True)

    if last_native is None or last_native["clock_s"] != clock:
        last_native = bound.engine.detached(output, "LAST_OWN_R0_NATIVE.npz", fields, clock, native_scope, program)
    result = adopted.put(output/"R0_CONTINUATION.json", dict(program=program,
        status="SCOPED_PASS" if clock==horizon else "HOLD_PARTIAL_R0_TRAJECTORY", through_s=clock,
        requested_horizon_s=horizon, steps=saved, reported_points=figures, last_native=last_native,
        terminal_findings=failures, accuracy_budget=bound.engine.budget_record(bound.tally)))
    return result


def run(args):
    start = time.monotonic()
    adopted, bound, fields, origin_ref, _, origin = bind_origin(args)
    action_s = time.monotonic()
    refs, goal, candidates, solvers = build_r0_port_solver(adopted, bound, args)
    before_build = time.monotonic() - action_s
    code = adopted.pin(Path(__file__))
    assert (FRONTIER_S - origin["clock_s"]) % REGULAR_DT_S == 0
    args.output.mkdir(parents=True, exist_ok=False)
    program = adopted.put(args.output/"PROGRAM.json", dict(
        task="D13", arm="R0", mode="SCOPED_B23_EXACT_SIGNED_B20_BUBBLES", origin=origin_ref,
        start_s=origin["clock_s"], end_s=FRONTIER_S, dt_s=REGULAR_DT_S,
        inputs=refs, implementation=code, initial_ownership=EXPECTED_BUBBLES, owner_prisms=EXPECTED_PRISMS,
        independent_ongoing_native_paired_check=True, goals_m=GOAL_LIMIT_M, trace_m=TRACE_LIMIT_M,
        solver_budget_uses_measured_legacy_goal_max_per_interval=True,
        extra_guard_support_strain_within_unchanged_strain_margin=True,
        prior_b24_bridge_known_in_hindsight=True, original_calendar_writes=False,
        preexecuted_post_origin_native_states_loaded=False, wall_budget_s=args.max_wall_s,
        candidate_setup_s=before_build, all_seconds_before_run=time.monotonic()-start))
    return sequence(adopted, bound, fields, origin["clock_s"], FRONTIER_S, args.output, program,
                    goal, candidates, solvers, "P04 R0 own B23 causal trajectory / 2979 physical interiors")


if __name__ == "__main__":
    cli = parser(__doc__)
    for ref in ("ownership", "solver", "goal"):
        cli.add_argument("--"+ref, type=Path, required=True)
        cli.add_argument("--"+ref+"-sha256", required=True)
    print(json.dumps(run(cli.parse_args()), ensure_ascii=True), flush=True)
