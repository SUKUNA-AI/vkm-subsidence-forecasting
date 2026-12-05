"""Verify exact native hook equivalence and localize the failed numerical candidate."""

import json
import time
from pathlib import Path

import numpy as np

from native_binding import DT_S, bind_origin, matrix_digest, parser
from native_hook import LinearCandidate, advance_bound, compare_states


GUARDS = ("equilibrium_relative", "peak_strain", "trace_m", "energy_relative")


def field_delta(left, right, name):
    return float(np.max(np.abs(left[name] - right[name]), initial=0.))


def diagnostic_probe(adopted, model, base, candidate, base_step, probe_step, support_ref, basis_ref):
    """Read actual physical traces without interpreting a generalized mode as nodal motion."""
    D, free = model["D"], model["free"]
    delta_U = candidate["U"] - base["U"]
    delta_Q = candidate["Q"] - base["Q"]
    delta_z = delta_U / D
    hotspot = int(np.argmax(np.abs(delta_z)))
    raw_index = np.flatnonzero(free == hotspot)
    if len(raw_index) != 1:
        raise ValueError("Largest observed discrepancy is not a single raw/free representative")
    i = int(raw_index[0])

    with np.load(basis_ref["path"], allow_pickle=False) as binding:
        compact_match = np.flatnonzero(binding["compact_to_raw"] == hotspot)
        if len(compact_match) > 1:
            raise ValueError("Maximum raw coordinate repeats on the compact support")
        restored = bool(np.isin(compact_match, binding["restore_compact"]).any())
    with np.load(support_ref["path"], allow_pickle=False) as observation:
        index = observation["raw_vertical_dofs"]
        weights = observation["shape_weights"]
        np.testing.assert_array_equal(D[index], observation["physical_scale"])
        centered = -(weights @ delta_U[index])
        absolute = centered.copy()
        centered -= centered.mean()
        station_ids = observation["station_ids"].tolist()
    T = model["raw_mesh"][0]["T"]
    host_delta_U = (T @ delta_U).reshape(-1, 3)
    host_delta_Q = (T @ delta_Q).reshape(-1, 3)
    host_displacement_max = float(np.max(np.linalg.norm(host_delta_U, axis=1), initial=0.))
    host_memory_max = float(np.max(np.linalg.norm(host_delta_Q, axis=1), initial=0.))
    measured_strain = model["observer"].measure(
        delta_U, {"local_peak_strain": 0.0, "tension_Pa": 0.0})
    measured_memory_strain = model["observer"].measure(
        delta_Q, {"local_peak_strain": 0.0, "tension_Pa": 0.0})
    strain_components = ("exterior_max_strain", "exterior", "new_detailed_max_strain")
    energy = float(0.5 * (delta_z @ (model["raw_forms"]["K"] @ delta_z)))

    local_names = set("local_displacement local_maxwell ep chi epsilon sigma".split())
    contact_names = sorted(name for name in base if
                           name.endswith(("_floor_z_m", "_roof_z_m", "_roof_gap_m", "_active_mass_kg")))
    comparisons = []
    for r, s in zip([base_step["full_step"], *base_step["half_steps"]],
                    [probe_step["full_step"], *probe_step["half_steps"]], strict=True):
        comparisons.append(dict(
            dt_s=r["dt_s"], coupled_guard_pass=True,
            absolute_guard_difference={key: abs(r[key]-s[key]) for key in GUARDS},
            absolute_rock_energy_delta_J={name: abs(r["rock_energy"][name]-s["rock_energy"][name])
                for name in ("gravity_work_J", "retained_energy_change_J", "viscosity_J", "integrator_J", "residual_J")}))

    return dict(raw=compare_states(model, base, candidate), exact_hotspot={
        "raw_index_0": hotspot, "free_index_0": i,
        "compact_index_0": int(compact_match[0]) if len(compact_match) else None,
        "restored_B20_bubble": restored,
        "D": float(D[hotspot]),
        "reference_scaled_U": float(base["U"][hotspot]),
        "reference_unscaled_U": float(base["U"][hotspot]/D[hotspot]),
        "candidate_unscaled_U": float(candidate["U"][hotspot]/D[hotspot]),
        "scaled_U_delta": float(delta_U[hotspot]),
        "trace_column_nnz": int(T[:, [hotspot]].nnz),
        "absolute_raw_stiffness_diagonal": float(abs(model["raw_forms"]["K"][hotspot, hotspot])),
    }, host_native_trace=dict(displacement_vector_max_m=host_displacement_max,
                              memory_vector_max_m=host_memory_max),
        strain_difference_on_retained_support={key: measured_strain[key] for key in strain_components},
        memory_strain_difference_on_retained_support={key: measured_memory_strain[key] for key in strain_components},
        probe_difference_quadratic_rock_energy_J=energy,
        local_field_differences={key: field_delta(base, candidate, key) for key in sorted(local_names & base.keys())},
        native_contact_field_max_abs={key: field_delta(base, candidate, key) for key in contact_names},
        full_and_half_guard_comparisons=comparisons,
        pl12={
            "station_ids": station_ids,
            "positive_down_displacement_delta_m": absolute.tolist(),
            "positive_down_mean_free_delta_m": centered.tolist(),
            "mean_free_delta_max_abs_m": float(np.max(np.abs(centered))),
            "actual_surface_map_sha256": support_ref["sha256"],
        })


def run(args):
    begin_run = time.monotonic()
    adopted, bound, fields, origin_ref, _, origin = bind_origin(args)
    probe_ref = adopted.pin(args.probe, args.probe_sha256)
    probe = adopted.read(probe_ref)
    binding_ref = adopted.pin(args.binding, args.binding_sha256)
    binding = adopted.read(binding_ref)
    support_ref = adopted.pin(args.support, args.support_sha256)
    basis_ref = adopted.pin(args.basis, args.basis_sha256)
    begin, end = origin["clock_s"], origin["clock_s"]+DT_S
    adopted.require(probe["source_origin"] == origin_ref and probe["clock_s"] == end
                    and probe["d01"] == binding_ref, "Wrong detached diagnostic successor")
    measured_candidate = bound.engine.birth.b14.reopened(probe["native_successor"])
    args.output.mkdir(parents=True, exist_ok=False)
    program = adopted.put(args.output/"PROGRAM.json", dict(
        origin=origin_ref, diagnostic_trial=probe_ref, algebraic_binding=binding_ref,
        physical_observation_support=support_ref, accepted_B20_raw_basis=basis_ref,
        native_hook=adopted.pin(Path(__file__).with_name("native_hook.py")),
        same_cycle=True, reuse_original_factor_acceptance=True, prior_calendar_readonly=True))
    initial_tally = dict(bound.tally)
    base, base_step, _ = advance_bound(adopted, bound, fields, begin, end,
                                       args.output/"reference", {})
    base_tally = dict(bound.tally)
    base_ref = bound.engine.detached(args.output, "D07_NATIVE_EXACT_BASELINE.npz", base, end,
                                     "P04 D07 authoritative cold native reference", program)
    audit = diagnostic_probe(adopted, bound.model, base, measured_candidate, base_step,
                             probe["candidate_step"], support_ref, basis_ref)
    probe_hold = adopted.put(args.output/"D07_APPROXIMATE_CANDIDATE_HOLD.json", dict(
        task="D07_APPROXIMATE_CANDIDATE", status="HOLD",
        reason="A tiny residual and small observed goals do not qualify all raw and physical material state changes",
        prior_guarded_trial=probe_ref, reference_state=base_ref, comparison=audit,
        model_call_isolated=True, safe_candidate_for_rollout=False,
        triggers="Use exact adopted factor until full physical state or allowed near-null modes are qualified"))

    # Actual production callback on the same origin; exact equivalence is a fail-closed
    # complete-step contract for this integration test, before a distinct algorithm is admitted.
    by_duration = {}
    for dt, key in [(DT_S, "A_NATIVE_CSR"), (DT_S//2, "A_HALF_NATIVE_CSR")]:
        factor = bound.factor(dt)
        expected = binding["outputs"][key]["matrix_digest"]
        adopted.require(expected == matrix_digest(factor["A"]), "Original factor mismatches ALGB identity")
        by_duration[dt] = LinearCandidate("exact_adopted_Cholesky_control", expected, factor["solve"])

    guarded_without_rule = False
    bound.tally = dict(initial_tally)
    try:
        advance_bound(adopted, bound, fields, begin, end, args.output/"missing_admission", by_duration)
    except ValueError as error:
        guarded_without_rule = "complete-step admission" in str(error)
    adopted.require(guarded_without_rule and not (args.output/"missing_admission").exists()
                    and bound.tally == initial_tally, "An undeclared candidate reached the native hook")

    def exact_admission(value, step):
        return (step["status"] == "PASS"
                and bound.engine.fields_sha(value) == bound.engine.fields_sha(base))

    admitted, accepted_step, control = advance_bound(adopted, bound, fields, begin, end,
                                                       args.output/"exact_control", by_duration, accept=exact_admission)
    bound.engine.compare(admitted, base)
    adopted.require(control["route"] == "TRIAL_PASSED" and bound.tally == base_tally
                    and len(control["linear_calls"]) == 3
                    and all(c["kind"] == "CANDIDATE_ACCEPTED" for c in control["linear_calls"]),
                    "Exact control was not actually consumed on the paired native step")
    bound.engine.compare(bound.engine.birth.b14.reopened(base_ref), admitted)

    def rejected_rhs(rhs):
        raise MemoryError("Pretend candidate allocation failure before access to authoritative native state")

    wrong = {DT_S: LinearCandidate("candidate_test_raises_MemoryError", by_duration[DT_S].expected_matrix_digest, rejected_rhs)}
    bound.tally = dict(initial_tally)
    fallback, _, fallback_control = advance_bound(adopted, bound, fields, begin, end,
                                                    args.output/"memory_error_control", wrong, accept=exact_admission)
    bound.engine.compare(fallback, base)
    adopted.require(fallback_control["linear_calls"][0]["kind"] == "CANDIDATE_ERROR"
                    and fallback_control["linear_calls"][0]["factor_fallback"] and bound.tally == base_tally,
                    "Candidate allocation failure did not fall back to the original factor")
    return adopted.put(args.output/"NATIVE_HOOK.json", dict(
        task="D07", status="SCOPED_PASS", scope="EXACT_NATIVE_HOOK_AND_TRANSACTIONAL_ROLLBACK_CONTROL_ONLY",
        program=program, accepted_native_successor=base_ref, through_s=end, dt_s=DT_S,
        settled_state_fields=len(admitted), exact_control=control, exact_cold_restart=True,
        accepted_step=accepted_step, required_complete_step_admission=True,
        allocation_failure_fallback=fallback_control,
        previous_native_bad_proposal_and_full_step_rollback_control=probe_ref,
        approximate_candidate_hold=probe_hold, accelerated_candidate_admitted=False,
        no_calendar_write=True, elapsed_s=time.monotonic()-begin_run))


if __name__ == "__main__":
    cli = parser(__doc__)
    for source in ("probe", "support", "binding", "basis"):
        cli.add_argument("--"+source, required=True, type=Path)
        cli.add_argument("--"+source+"-sha256", required=True)
    print(json.dumps(run(cli.parse_args()), ensure_ascii=True), flush=True)
