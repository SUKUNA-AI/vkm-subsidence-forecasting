"""Compare independently admitted H1 scenarios at a common native clock."""

from math import fsum
from pathlib import Path
import sys

from physical_continue import _B24_CLOCK, _REPO, bind_native, parser, read, record


def run(args):
    sys.path[:0] = [str(_REPO / name) for name in ("src", "scripts/amhf_p04", "scripts/amhf_p09")]
    sys.path[:0] = [str(args.history / name) for name in (
        "b24_retained_tet_143798", "b22_b25_mixed_ready", "b21_b24_birth_ready")]

    import numpy as np
    from vkm_world.representations.world0.checkpoint_generation import resolve_generation
    from vkm_world.representations.world0.forecast_runtime import ForecastRuntime

    native = bind_native(args)
    sums = ("retained_energy_change_J", "viscosity_J", "plastic_J", "integrator_J")

    def view(interval, ramp):
        report = read(ramp / "B24_RESUME.json")
        registered = read(ramp / "OWN_B24_REGISTRATION.json")
        store = interval / "accepted"
        trajectory = read(resolve_generation(store).admission)["identity"]["trajectory_id"]
        physical = ForecastRuntime(store, trajectory_id=trajectory)
        terminal = physical.current()
        evidence = []
        phases = []
        seen = set()
        for state in physical.accepted_states():
            seen.add(state.generation)
            if state.clock_s > _B24_CLOCK:
                for phase in state.admission["original_guards"]["physical_phase_receipts"][1:]:
                    phases.append(phase["summary"])
                    rock = phase["summary"].get("rock_energy") or phase["work"]["original_B24_ledger"]
                    evidence.append(rock)
        if not {report["source_p11_pre_generation"], report["own_final_generation"]} <= seen or not phases:
            raise ValueError("The registered scenario does not belong to the supplied native trajectory")
        metrics = dict(case_fraction=registered.get("fill_fraction", .70), planned_mass_kg=registered["planned_model_mass_kg"],
            ramp_final=report["own_final_generation"], final_generation=terminal.generation,
            final_clock_s=terminal.clock_s, final_manifest=terminal.manifest_sha256, fine_substeps=len(phases),
            peak_strain=max(phase["peak_strain"] for phase in phases),
            peak_relative_energy=max(phase["energy_relative"] for phase in phases),
            totals={name: fsum(entry[name] for entry in evidence) for name in sums})
        return terminal, report["source_p11_pre_generation"], registered["source_pre_manifest"], metrics

    left, first, left_pre, baseline = view(args.resume_from, args.base_ramp)
    right, second, right_pre, alternate = view(args.alternative, args.alt_ramp)
    if (left.clock_s != right.clock_s or left.event_cursor != right.event_cursor or first != second or
            left_pre != right_pre or left.identity.world_id != right.identity.world_id or
            left.identity.calendar_sha256 != right.identity.calendar_sha256 or
            left.identity.representation_sha256 != right.identity.representation_sha256 or
            left.identity.recipe_sha256 == right.identity.recipe_sha256 or set(left.fields) != set(right.fields)):
        raise ValueError("The compared forecasts do not have one shared PRE and support with distinct scenario recipes")
    fields = left.fields
    np.testing.assert_array_equal(fields["D"], right.fields["D"])
    stored_delta_u = right.fields["U"] - fields["U"]
    stored_delta_q = right.fields["Q"] - fields["Q"]
    delta = native.model["raw_goals"].T @ (stored_delta_u / fields["D"])
    # Use the same signed native interpolation as the mechanical observer.
    # The amplitudes of local basis terms depend on normalization and support.
    host = native.capsule["geometry"]["mesh"]["T"]
    decoded_u = host @ stored_delta_u[:host.shape[1]]
    decoded_q = host @ stored_delta_q[:host.shape[1]]
    result = dict(status="PASS_INDEPENDENT_H1_SCENARIO_COMPARISON", scope="MODEL_CHOICE_NOT_FIELD_OBSERVATION",
        exact_B24_common_pre_s=_B24_CLOCK, common_generation=first, common_manifest=left_pre,
        compared_until_s=left.clock_s, event_cursor=left.event_cursor, source_baseline=baseline,
        source_alternate=alternate, goal_delta_alternate_minus_baseline_m=delta.tolist(),
        retained_host_nodal_displacement_component_delta_linf_m=float(np.max(np.abs(decoded_u))),
        retained_host_nodal_Maxwell_component_delta_linf_m=float(np.max(np.abs(decoded_q))),
        difference_late_retained_rock_energy_J={k:alternate["totals"][k]-baseline["totals"][k] for k in sums})
    args.output.mkdir(parents=True, exist_ok=False)
    record(args.output / "B24_SCENARIO_COMPARISON.json", result)
    print(result, flush=True)
    return result


if __name__ == "__main__":
    import os
    cli = parser()
    cli.add_argument("--base-ramp", type=Path, required=True)
    cli.add_argument("--alt-ramp", type=Path, required=True)
    cli.add_argument("--alternative", type=Path, required=True)
    args = cli.parse_args()
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[variable] = str(args.threads)
    run(args)
