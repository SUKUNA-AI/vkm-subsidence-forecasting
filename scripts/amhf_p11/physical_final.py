"""Commit the qualified B25 transfer and event, then continue its own native tail."""

from dataclasses import replace
import importlib
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

from physical_after_b24 import _B25_CLOCK, bind_completed_b24
from physical_b25 import observe_composed
from physical_birth_b24 import stable_installed_work
from physical_continue import _REPO, authorized, bind_native, digest, parser, read, record


_FINAL = 2_903_299_200


def run(args):
    deadline = authorized(args)
    if args.resume_from is None:
        raise ValueError("An own P11 B25 PRE and a qualified detached B25 event are required")
    sys.path[:0] = [str(_REPO / name) for name in ("src", "scripts/amhf_p04", "scripts/amhf_p09")]
    sys.path[:0] = [str(args.history / name) for name in (
        "b24_retained_tet_143798", "b22_b25_mixed_ready", "b21_b24_birth_ready")]

    import numpy as np
    import run_b25_after_p2 as original
    from native_binding import matrix_digest
    from refine_local_b23 import physical_step, single_thread_matlab
    from vkm_world.representations.world0.checkpoint_generation import resolve_generation
    from vkm_world.representations.world0.event_state_io import signature
    from vkm_world.representations.world0.forecast_runtime import (
        ForecastMode, ForecastRuntime, NativeTrial, StepRequest, Transition, TrialRejected, run_forecast,
    )
    from vkm_world.representations.world0.physical_forecast_operator import (
        PhysicalForecastOperator, PhysicalPhase, TimedOperator,
    )

    native = bind_native(args)
    timeline = native.engine
    if timeline.END != _FINAL:
        raise ValueError("Final requested epoch differs from the original physical calendar")
    source = args.resume_from.resolve() / "accepted"
    record_ref = resolve_generation(source)
    trajectory = read(record_ref.admission)["identity"]["trajectory_id"]
    prior = ForecastRuntime(source, trajectory_id=trajectory)
    pre, _, _ = bind_completed_b24(args, native, prior, args.b24)
    scope = read(args.b25 / "OWN_B25_QUALIFIED.json")
    if (pre.clock_s != _B25_CLOCK or pre.event_cursor != 24 or
            scope["status"] != "QUALIFIED_OWN_B25_DETACHED" or
            scope["source_b25_pre_generation"] != pre.generation or
            scope["source_b25_pre_manifest_sha256"] != pre.manifest_sha256 or
            not scope["originals_untouched"] or scope["archive_state_used"]):
        raise ValueError("B25 qualification does not descend from the exact selected own PRE")
    before = dict(pre.budget)
    original_calendar = digest(native.calendar)
    m, fixed, compose = original.m, original.fixed, original.combine
    recipe = scope["recipe"]
    level = read(native.checked(scope["levels"][-1]["checkpoint"]))
    if level["level"] != 4 or level["B24_prefix_native_size"] != len(pre.fields["D"]):
        raise ValueError("Use the existing L4 admitted B25 detail refinement")
    support = read(args.b25 / "B25_SUPPORT_BINDING.json")
    case = fixed.read_capsule(recipe["rebase_plan"], 4)
    with patch.object(compose, "P2_WIDTHS", {40: support["P2_coordinate_count"]}):
        variant = compose.compose_variant(case, native.model, support)
    rebase = compose.bind_composed(native.model, pre.fields, variant)
    context = native.model["context"]
    traces = np.r_[context["active"], np.arange(fixed.engine.source.RAW_OLD, fixed.engine.source.RAW_NEW)]
    observer, observer_proof = observe_composed(fixed, native, variant["size"])(
        read(native.checked(recipe["B20_signed_binding"])), context, traces, variant["source"], 4, "POST")
    refined = fixed.projection.model_variant(native.model, rebase, rebase["fields"], "post", observer, observer_proof)
    if (m.signature(fixed.engine.cut.last_hash(refined["raw_forms"], refined["D"])) != m.signature(level["raw_KSF"]) or
            m.signature(fixed.engine.cut.last_hash(refined["forms"], refined["reduced_D"])) !=
            m.signature(level["reduced_KSF"])):
        raise ValueError("Reopened L4 B25 rock operator differs from its paired physical qualification")
    projected = fixed.b14.reopened(level["projection"]["candidate"])
    alpha0 = fixed.b14.reopened(scope["alpha0"])
    admitted_ramp_endpoint = fixed.b14.reopened(scope["candidate"])
    if any(not np.array_equal(projected[key], rebase["fields"][key])
           for key in ("Q", "D", "local_maxwell", "ep", "chi", "active_global")):
        raise ValueError("B25 same-time embedding altered inherited constitutive or plastic state")
    size = len(refined["D"])
    for cohort in native.cohorts:
        cohort["vertical_raw"] = native.vertical[cohort["tag"]].multiply(1./native.model["D"]).tocsr()
    native.cohorts = list(fixed.pad_inherited(native.cohorts, len(native.model["D"]), size))
    for cohort in native.cohorts:
        native.vertical[cohort["tag"]] = cohort["vertical_raw"].multiply(refined["D"]).tocsr()
    own_root = args.b25 / "OWN_PRE"
    own_file = own_root / "checkpoint.json"
    own_doc = read(own_file)
    own = dict(checkpoint=fixed.pin(own_file), state=fixed.pin(own_root / own_doc["state"]["path"]),
               event_ids=own_doc["inputs"]["signed_events"], field_sha256=pre.admission["fields"])
    geometry = fixed.pad_geometry(m.port_geometry("B25", native.base_model), len(native.model["D"]))
    placed = m.own_plan(geometry, own, pre.fields, scope["occupancy"], native.model)
    actual = fixed.pad_geometry(geometry, size)
    vertical = actual["ports"]["floor"][0][2]
    signed_force = -original.late.G * refined["D"] * np.asarray(
        vertical.T @ placed["config"]["planned_mass_kg"]).ravel()
    np.testing.assert_array_equal(signed_force[:len(native.model["D"])], placed["force"])
    if m.array_digest(signed_force) != level["floor_force_sha256"]:
        raise ValueError("Reopened B25 birth load differs from the qualified L4 signed floor force")
    placed = {**placed, "geometry": actual, "force": signed_force}
    native.model = refined

    args.output.mkdir(parents=True, exist_ok=False)
    opened = args.output / "accepted"
    projection_proof = read(native.checked(level["projection"]["proof"]))
    lift_identity = replace(pre.identity,
        representation_sha256=signature(dict(raw=projection_proof["KSF"], layout=level["layout"]["sha256"])),
        recipe_sha256=signature(dict(prior=pre.identity.recipe_sha256, projection=level["projection"]["proof"]["sha256"])))
    post_identity = replace(lift_identity,
        representation_sha256=signature(dict(raw=level["raw_KSF"], layout=level["layout"]["sha256"])),
        recipe_sha256=signature(dict(prior=lift_identity.recipe_sha256, event="B25", signed_c4=own["event_ids"],
                                     occupancy=scope["occupancy"]["sha256"], exact_KSF=level["raw_KSF"])))
    dt = (original.EVENT.end - original.EVENT.clock) // 4
    measured = scope["measured"]["accumulated_observed_surface_m"]
    projected_budget = {**before, "transfer": measured["transfer"]}
    event_budget = {**projected_budget, "space": measured["space"], "solver_and_memory": measured["solver_and_memory"]}
    cohort_names = ("B14", "B16", "B17", *(row["tag"] for row in native.cohorts), "B25")

    def available():
        if time.monotonic() + 15. >= deadline:
            raise TrialRejected("Owner wall budget reached; keep the latest own checkpoint")

    def goals(full, fine):
        return np.abs(refined["raw_goals"].T @ ((full["U"] - fine["U"]) / refined["D"]))

    def ramp_phase(ctx, timed, mode):
        available()
        ix, remainder = divmod(ctx.end_s - _B25_CLOCK, timed.dt_s)
        if remainder:
            raise ValueError("Original B25 staged ramp epoch off the physical grid")
        value, guards = fixed.dry_ramp.ramp_step(
            refined, ctx.parent_fields, native.cohorts, placed, timed.factors, timed.dt_s, ix)
        phase = guards["rock"]
        details = dict(dt_s=timed.dt_s, equilibrium_relative=max(phase["equilibrium_relative"],
                       phase["mechanics"]["relative_equilibrium_patch"]), trace_m=phase["trace_m"],
                       peak_strain=phase["peak_strain"], energy_relative=guards["coupled_relative"],
                       installed_cohorts=guards["contacts"])
        return PhysicalPhase(value, details, dict(adopted_B25_ramp=guards))

    ramp_factors = {}
    for subdivision in (4, 8):
        available()
        stride = (original.EVENT.end - original.EVENT.clock) // subdivision
        folder = args.b25 / "L4" / f"RAMP_FACTORS_{subdivision}"
        value = timeline.reopen_factor(refined, stride, folder)
        ramp_factors[stride] = TimedOperator(stride, matrix_digest(value["A"]), value)
    ramp = PhysicalForecastOperator(identity=post_identity, event_cursor=25, cohorts=cohort_names,
        factors=ramp_factors.__getitem__, substep=ramp_phase, goals=goals, adjudicate=timeline.adjudicate)

    state = SimpleNamespace(fields=alpha0, clock_s=_B25_CLOCK, identity=post_identity,
                            event_cursor=25, budget=event_budget)
    trials = []
    for ix in range(1, 5):
        step = _B25_CLOCK + ix*dt
        result = ramp(state, StepRequest(step), ForecastMode.REFERENCE)
        state = SimpleNamespace(fields=result.fields, clock_s=step, identity=post_identity,
                                event_cursor=25, budget=result.budget)
        trials.append(result)
    if timeline.fields_sha(state.fields) != timeline.fields_sha(admitted_ramp_endpoint):
        raise ValueError("Unified runtime did not reproduce the original own fine B25 ramp candidate")
    time_charge = max(trials[-1].budget["time"], measured["time"])
    trials[-1] = replace(trials[-1], budget={**trials[-1].budget, "time": time_charge})
    timeline.validate_budget(timeline.budget_record(trials[-1].budget))

    shutil.copytree(source, opened, ignore=shutil.ignore_patterns("WRITER.lock"))
    store = ForecastRuntime(opened, trajectory_id=trajectory)
    initial = store.current()
    stored = store.advance(initial, StepRequest(_B25_CLOCK, Transition.TRANSFER), ForecastMode.REFERENCE,
        lambda *_: NativeTrial(lift_identity, 24, projected, projected_budget,
            dict(status="PASS", memory_transfer="PASS", proof=level["projection"]["proof"],
                 same_time_transfer=True, physical_dissipation_J=0.),
            "REFERENCE_DIRECT_NATIVE_B25_PROJECTION"))
    alpha0_layout = {key: {"before": None, "after": list(value.shape)}
                     for key, value in alpha0.items() if key not in projected}
    stored = store.advance(stored, StepRequest(_B25_CLOCK, Transition.EVENT, "B25"), ForecastMode.REFERENCE,
        lambda *_: NativeTrial(post_identity, 25, alpha0, event_budget,
            dict(status="PASS", event_layout_changes=alpha0_layout, adopted_c4_events=own["event_ids"],
                 quality=level["dry_qualification"], signed_retained=level["t11"],
                 birth_occupancy=scope["occupancy"], independent_ramp=level["ramp_ledger"]),
            "REFERENCE_DIRECT_NATIVE_B25_MIXED"), calendar_boundary_s=_B25_CLOCK)
    event_generation = stored.generation
    for ix, result in enumerate(trials, 1):
        stored = store.advance(stored, StepRequest(_B25_CLOCK + ix*dt), ForecastMode.REFERENCE,
                               lambda *_, value=result: value)
    if timeline.fields_sha(stored.fields) != timeline.fields_sha(admitted_ramp_endpoint):
        raise ValueError("Atomic B25 ramp endpoint differs from the qualified original fine trajectory")
    record(args.output / "B25_EVENT_RESUME.json", dict(
        status="PASS_OWN_B25_ATOMIC", clock_s=stored.clock_s, cursor=stored.event_cursor,
        event_generation=event_generation, ramp_end=stored.generation, event_count=len(own["event_ids"]),
        native_fields=len(stored.fields), original_native_fine_state_bitwise_exact=True,
        original_limits_unchanged=True, causal_lineage=stored.manifest_sha256,
        original_calendar_changed=False, future_physical_archive_opened=False))

    def finally_installed(fields):
        return m.observe(placed, fields, 1.)

    native.cohorts.append(dict(tag="B25", config=placed["config"], force=placed["force"],
                               evaluate_fields=finally_installed))
    native.vertical["B25"] = placed["geometry"]["ports"]["floor"][0][2].multiply(refined["D"]).tocsr()
    time_cache = {}
    factor_module = importlib.import_module("advance_b02_pre")

    def prepare(duration):
        if duration not in time_cache:
            available()
            print(f"P11 FINAL factor start: {duration}", flush=True)
            path = args.output / f"DT_{duration}"
            with patch.object(factor_module, "solve_matrix", single_thread_matlab):
                prepared = timeline.physics.prepare_step(refined, duration, path)
            time_cache[duration] = TimedOperator(duration, matrix_digest(prepared["A"]), prepared)
            print(f"P11 FINAL factor ready: {duration}", flush=True)
        return time_cache[duration]

    def phase(ctx, timed, mode):
        available()
        native.bracket.clear()
        try:
            with stable_installed_work(native, ctx.parent_fields):
                fields, summary, work, _ = physical_step(
                    timeline, refined, native.cohorts, ctx.parent_fields,
                    timed.dt_s, timed.factors, native.data)
            return PhysicalPhase(fields, summary, dict(P09_surface_port_ledger=work))
        except ValueError as ex:
            record(args.output / f"FINAL_HOLD_{ctx.end_s}_{ctx.phase}.json",
                   dict(phase=ctx.provenance(), reason=str(ex), guards=native.bracket))
            raise TrialRejected(str(ex)) from ex

    base = PhysicalForecastOperator(identity=post_identity, event_cursor=25, cohorts=cohort_names, factors=prepare,
                                    substep=phase, goals=goals, adjudicate=timeline.adjudicate)
    requested_retries = []

    def shorter(parent, request, reason):
        # Two finer guarded attempts can distinguish a marginal kinetic or
        # material crossing from the nominated initial time representation.
        if len(requested_retries) >= 2 or time.monotonic() + 120. >= deadline:
            return None
        if not ("Original B25 material guard" in reason or "Original cumulative physical criteria" in reason):
            return None
        duration = ((request.end_s - parent.clock_s) // 4) * 2
        if duration < timeline.DT // 8:
            return None
        requested_retries.append(dict(parent=parent.generation, from_s=request.end_s, to_s=parent.clock_s+duration))
        return duration

    result = run_forecast(store, base, target_s=args.target_s, step_s=timeline.DT,
                          mode=ForecastMode.REFERENCE, next_event=lambda _: None, smaller_step=shorter)
    cold = store.current()
    if cold.generation != result.frontier.generation or digest(native.calendar) != original_calendar:
        raise ValueError("Cannot cold restart the P11 own accepted state or frozen history changed")
    report = dict(status="HOLD_ORIGINAL_PHYSICS" if result.stop_reason else "PASS_OWN_P11_FINAL",
                  source_b25_pre_s=_B25_CLOCK, own_b25_ramp_end_s=stored.clock_s,
                  reached_s=cold.clock_s, requested_s=args.target_s, event_cursor=cold.event_cursor,
                  native_field_count=len(cold.fields), generation=cold.generation, manifest_sha256=cold.manifest_sha256,
                  accepted_tail=[vars(row) for row in result.accepted_steps], reason=result.stop_reason,
                  attempts=list(result.attempts), finer_time_attempts=requested_retries,
                  final_budget=dict(cold.budget), frozen_archive_calendar_written=False,
                  field_validation="NOT_RUN", no_new_material_exemptions=True, original_strain_limit=.05)
    record(args.output / "P11_FINAL_RESUME.json", report)
    print(report["status"], cold.clock_s, len(report["accepted_tail"]), report["reason"], flush=True)
    return report


if __name__ == "__main__":
    import os
    cmd = parser()
    cmd.add_argument("--b24", required=True, type=Path)
    cmd.add_argument("--b25", required=True, type=Path)
    cmd.set_defaults(target_s=_FINAL)
    args = cmd.parse_args()
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[variable] = str(args.threads)
    run(args)
