"""Advance the admitted own B24 ramp endpoint to the next exact PRE."""

import importlib
from pathlib import Path
import shutil
import sys
import time
from unittest.mock import patch

from physical_birth_b24 import plan_on_own_pre, stable_installed_work
from physical_continue import _B24_CLOCK, _REPO, _STEP, authorized, bind_native, digest, parser, read, record


_B25_CLOCK = 2_508_829_200


def bind_completed_b24(args, native, store, b24_root):
    """Rebuild the signed B24 load from its own PRE and compare the admitted ramp lineage."""
    import numpy as np
    from vkm_world.representations.world0.event_state_io import array_digest

    parent = store.current()
    b24 = read(b24_root / "B24_RESUME.json")
    if b24["status"] != "PASS_OWN_B24_H1_RAMP" or parent.event_cursor != 24:
        raise ValueError("The accepted input is not the own P11 B24 completed physical ramp")
    one_pre, one_ramp = None, None
    for candidate in store.accepted_states():
        if candidate.generation == b24["source_p11_pre_generation"]:
            one_pre = candidate
        if candidate.generation == b24["own_final_generation"]:
            one_ramp = candidate
    if (one_pre is None or one_pre.clock_s != _B24_CLOCK or one_pre.event_cursor != 23
            or one_ramp is None or one_ramp.manifest_sha256 != b24["manifest_sha256"]
            or one_ramp.clock_s != native.engine.TARGETS["B25"].start_s
            or one_ramp.event_cursor != 24 or parent.identity != one_ramp.identity):
        raise ValueError("B24 lineage lacks the exact own PRE and admitted ramp endpoint")
    registered = read(b24_root / "OWN_B24_REGISTRATION.json")
    placement, _ = plan_on_own_pre(args, native, one_pre.fields, registered.get("fill_fraction", .70))
    if (array_digest(placement["config"]["planned_mass_kg"]) != registered["planned_mass_sha256"] or
            array_digest(placement["force"]) != registered["signed_force_sha256"]):
        raise ValueError("The current B24 force and planned fill mass differ from the accepted ramp")
    np.testing.assert_array_equal(parent.fields["B24_active_mass_kg"], placement["config"]["planned_mass_kg"])

    retained_scaling = native.model["D"]
    def observe(fields):
        # A B25 additive representation projects the displacement to the
        # retained prefix before calling the inherited observation adapter.
        # Its current native scaling may still include the new coordinates.
        scaling = fields["D"][:len(retained_scaling)]
        np.testing.assert_array_equal(scaling, retained_scaling)
        return native.engine.birth.observe(placement, fields["U"], scaling, 1.)

    native.cohorts.append(dict(tag="B24", config=placement["config"], force=placement["force"],
                               evaluate_fields=observe))
    native.vertical["B24"] = placement["ports"]["floor"][2]
    return parent, one_pre, placement


def run_after_b24(args):
    deadline = authorized(args)
    if args.resume_from is None:
        raise ValueError("An admitted P11 B24 ramp continuation is required")
    sys.path[:0] = [str(_REPO / name) for name in ("src", "scripts/amhf_p04", "scripts/amhf_p09")]
    sys.path[:0] = [str(args.history / name) for name in (
        "b24_retained_tet_143798", "b22_b25_mixed_ready", "b21_b24_birth_ready")]

    import numpy as np
    from native_binding import matrix_digest
    from refine_local_b23 import physical_step, single_thread_matlab
    from vkm_world.representations.world0.checkpoint_generation import resolve_generation
    from vkm_world.representations.world0.forecast_runtime import (
        ForecastMode, ForecastRuntime, TrialRejected, run_forecast,
    )
    from vkm_world.representations.world0.physical_forecast_operator import (
        PhysicalForecastOperator, PhysicalPhase, TimedOperator,
    )

    native = bind_native(args)
    engine, model = native.engine, native.model
    if engine.TARGETS["B25"].finish_s != _B25_CLOCK:
        raise ValueError("The original B25 calendar date differs from the event-aware forecast")
    source = args.resume_from.resolve() / "accepted"
    accepted = resolve_generation(source)
    trajectory = read(accepted.admission)["identity"]["trajectory_id"]
    store = ForecastRuntime(source, trajectory_id=trajectory)
    parent, own_pre, _ = bind_completed_b24(args, native, store, args.b24 or args.resume_from)
    archive_calendar = digest(native.calendar)
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copytree(source, args.output / "accepted", ignore=shutil.ignore_patterns("WRITER.lock"))
    store = ForecastRuntime(args.output / "accepted", trajectory_id=trajectory)
    factors = {}
    source_operators = {row["dt_s"]: row["operator_sha256"] for row in own_pre.admission["phases"]}
    shared = (read(args.reuse_factors_from / "PHYSICAL_B25_PRE_RESUME.json")["tangent_sha256"]
              if args.reuse_factors_from else {})
    factor_module = importlib.import_module("advance_b02_pre")

    def budget():
        if time.monotonic() + 15. >= deadline:
            raise TrialRejected("Owner wall budget reached; restart from the last own interval")

    def prepare(dt):
        if dt not in factors:
            budget()
            if dt in source_operators:
                cached = engine.reopen_factor(model, dt, native.p10 / f"DT_{dt}")
                actual = matrix_digest(cached["A"])
                if actual != source_operators[dt]:
                    raise ValueError("B24 fixed fill changed the exact original rock tangent")
            elif str(dt) in shared:
                cached = engine.reopen_factor(model, dt, args.reuse_factors_from / f"DT_{dt}")
                actual = matrix_digest(cached["A"])
                if actual != shared[str(dt)]:
                    raise ValueError("Shared B24 factor belongs to a different rock tangent")
            else:
                path = args.output / f"DT_{dt}"
                with patch.object(factor_module, "solve_matrix", single_thread_matlab):
                    cached = engine.physics.prepare_step(model, dt, path)
                actual = matrix_digest(cached["A"])
            factors[dt] = TimedOperator(dt, actual, cached)
            print(f"B24 fixed-cohort factor {dt}: {actual}", flush=True)
        return factors[dt]

    def phase(context, timed, mode):
        budget()
        native.bracket.clear()
        try:
            with stable_installed_work(native, context.parent_fields):
                fields, summary, work, _ = physical_step(
                    engine, model, native.cohorts, context.parent_fields,
                    timed.dt_s, timed.factors, native.data)
            return PhysicalPhase(fields, summary, dict(P09_surface_port_ledger=work))
        except ValueError as ex:
            record(args.output / f"HOLD_{context.end_s}_{context.phase}.json",
                   dict(phase=context.provenance(), reason=str(ex), guards=native.bracket))
            raise TrialRejected(str(ex)) from ex

    def goals(full, fine):
        return np.abs(model["raw_goals"].T @ ((full["U"] - fine["U"]) / model["D"]))

    original = PhysicalForecastOperator(identity=parent.identity, event_cursor=24, cohorts=(
        "B14", "B16", "B17", *(row["tag"] for row in native.cohorts)),
        factors=prepare, substep=phase, goals=goals, adjudicate=engine.adjudicate)
    result = run_forecast(store, original, target_s=args.target_s, step_s=_STEP,
                          mode=ForecastMode.REFERENCE, next_event=lambda _: (_B25_CLOCK, "B25"),
                          target_event_side=args.event_side)
    cold = store.current()
    if cold.generation != result.frontier.generation or digest(native.calendar) != archive_calendar:
        raise ValueError("Cold readback and original history guard did not match the B24 trajectory")
    report = dict(status="HOLD_ORIGINAL_SCOPE" if result.stop_reason else "PASS_OWN_B24_INTERVAL",
                  source_clock_s=parent.clock_s, final_clock_s=cold.clock_s, requested_clock_s=args.target_s,
                  event_cursor=cold.event_cursor, next_calendar_s=_B25_CLOCK,
                  final_generation=cold.generation, manifest_sha256=cold.manifest_sha256,
                  full_native_fields=len(cold.fields), accepted_steps=[vars(row) for row in result.accepted_steps],
                  attempts=list(result.attempts), stop_reason=result.stop_reason, final_budget=dict(cold.budget),
                  tangent_sha256={str(dt): value.digest for dt, value in factors.items()},
                  cold_reopen_all_fields=True, calendar_written=False, future_physical_archive_opened=False)
    record(args.output / "PHYSICAL_B25_PRE_RESUME.json", report)
    print(report["status"], cold.clock_s, len(report["accepted_steps"]), report["stop_reason"], flush=True)
    return report


if __name__ == "__main__":
    import os
    cmd = parser()
    cmd.set_defaults(target_s=_B25_CLOCK, event_side="PRE")
    cmd.add_argument("--b24", type=Path, help="Completed B24 archive for an interval restart")
    cmd.add_argument("--reuse-factors-from", type=Path, help="Hash-bound factors on the identical rock tangent")
    args = cmd.parse_args()
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[variable] = str(args.threads)
    run_after_b24(args)
