"""Qualify the original detached B24 H1 birth on the own P11 PRE state."""

from contextlib import contextmanager
from dataclasses import replace
import shutil
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

from physical_continue import _B24_CLOCK, _REPO, authorized, bind_native, digest, parser, read, record


def plan_on_own_pre(args, native, fields, fill_fraction=.70):
    """Rebind physical ports to the same inherited trace and evaluate the actual PRE aperture."""
    import numpy as np
    from scipy.sparse import csr_matrix, hstack
    import plan_late_own_pre as planner

    if not 0. < fill_fraction <= .70:
        raise ValueError("This open-roof H1 scenario only supports positive fill up to the admitted .70 capacity")

    root = args.history
    static_file = root / "b21_b24_birth_ready/static_01/B24_STATIC_READBACK.json"
    separation_file = root / "b22_b25_mixed_ready/B24_P2_PORT_DISJOINT_01/P2_B25_PORT_DISJOINT.json"
    static = read(static_file)
    if (static["status"] != "PASS_STATE_FREE_B24_NATIVE_3D_PORTS" or
            static["event_ids"] != ["C4N37-0256"] or static["birth_clock_s"] != _B24_CLOCK):
        raise ValueError("Invalid frozen B24 ownership or support proof")
    separation = read(separation_file)
    owner_ids = native.capsule["ids"]
    matching = [level for level in separation["levels"] if np.array_equal(level["tet_ids_0"], owner_ids)]
    if len(matching) != 1:
        raise ValueError("No exact original B24 separation receipt on the own retained TET support")
    scoped = matching[0]["birth_cohort_checks"]["C4N37-0256"]
    if (scoped["intersects_closed_reference_support"] or scoped["reference_area_overlap_m2"] != 0.
            or scoped["minimum_reference_plan_distance_m"] <= 0.):
        raise ValueError("New retained edge modes overlap the B24 floor/roof and need their own signed trace")

    model = native.model
    n = static["native_raw_coordinate_count"]
    same = {**fields, **{key: fields[key][:n] for key in ("U", "Q", "D", "active_global")}}
    old_ports = planner.arrays(native.checked(static["payload"]))
    wall_ceiling = max(float(old_ports[f"{side}_reference_xyz"][:, 2].max()) for side in ("floor", "roof"))
    wedge_floor = float(np.min(native.data["points_m"][..., 2]))
    if wall_ceiling >= wedge_floor or model["P"][:n, np.count_nonzero(model["free"] < n):].nnz:
        raise ValueError("The own P09 surface or local modes may enter the B24 floor/roof trace")
    with patch.object(planner, "FRACTION", fill_fraction):
        floor, roof, _, config, loads = planner.physical_plan(static, old_ports, same)

    def full(matrix):
        width = len(model["D"]) - n
        out = hstack((matrix, csr_matrix((matrix.shape[0], width))), format="csr")
        if (out @ model["P"] - out[:, model["free"]]).nnz:
            raise ValueError("The own supported floor/roof trial changes the accepted native trace")
        return out

    ports = {label: [full(matrix) for matrix in rows] for label, rows in (("floor", floor), ("roof", roof))}
    force = -native.engine.birth.G * (ports["floor"][2].T @ config["planned_mass_kg"])
    np.testing.assert_array_equal(force, np.pad(config["Fadd_planned"], (0, len(model["D"]) - n)))
    event = native.engine.birth.EVENTS["B24"]
    placed = dict(event=event, config=config, base=old_ports, ports=ports, force=force)
    receipt = dict(
        scenario="H1_IDEAL_ROUGH_NO_SLIP", fill_fraction=fill_fraction, observed_field_capacity="UNKNOWN",
        static_sha256=digest(static_file), source_original_policy_sha256=digest(separation_file),
        retained_support_TET_count=len(owner_ids), retained_support_minimum_plan_distance_m=
        scoped["minimum_reference_plan_distance_m"],
        surface_wedge_depth_separation_m=wedge_floor-wall_ceiling,
        exact_original_b24_floor_and_roof_trace=True,
        planned_model_mass_kg=float(config["planned_mass_kg"].sum()),
        planned_model_volume_m3=float(config["area_m2"] @ config["planned_thickness_m"]),
        event_ids=list(event.ids), **loads,
    )
    return placed, receipt


@contextmanager
def stable_installed_work(native, prior):
    """Use the verified signed increment with the original fixed-mass work invariant."""
    from vkm_world.representations.world0.physical_forecast_operator import retained_port_work

    rock = native.engine.physics
    birth = native.engine.birth
    original_step = rock.physical_step
    original_ledger = birth.b14.deposited_ledger
    tags = {id(cohort["config"]): cohort["tag"] for cohort in native.cohorts}
    trace = {}

    def capture(*pos, **kw):
        evolved, evidence = original_step(*pos, **kw)
        trace["increment"] = (evolved["U"] - prior["U"]) / native.model["D"]
        return evolved, evidence

    def ledger(alpha0, alpha1, config, z0, z1, work):
        tag = tags.get(id(config))
        if tag is None or alpha0 != 1. or alpha1 != 1.:
            return original_ledger(alpha0, alpha1, config, z0, z1, work)
        increment = native.vertical[tag] @ trace["increment"]
        return retained_port_work(z0, z1, increment, config["planned_mass_kg"], birth.G, work)

    with patch.object(rock, "physical_step", capture), patch.object(birth.b14, "deposited_ledger", ledger):
        yield


def run_birth(args):
    deadline = authorized(args)
    if args.resume_from is None:
        raise ValueError("B24 requires the exact accepted own PRE continuation")
    sys.path[:0] = [str(_REPO / name) for name in ("src", "scripts/amhf_p04", "scripts/amhf_p09")]
    sys.path[:0] = [str(args.history / name) for name in (
        "b24_retained_tet_143798", "b22_b25_mixed_ready", "b21_b24_birth_ready")]
    import numpy as np
    import importlib
    from native_binding import matrix_digest
    from refine_local_b23 import single_thread_matlab, weak_port_ledger
    from vkm_world.representations.world0.checkpoint_generation import resolve_generation
    from vkm_world.representations.world0.event_state_io import array_digest, signature
    from vkm_world.representations.world0.forecast_runtime import (
        ForecastMode, ForecastRuntime, NativeTrial, StepRequest, Transition,
    )
    from vkm_world.representations.world0.physical_forecast_operator import (
        PhysicalForecastOperator, PhysicalPhase, TimedOperator,
    )

    native = bind_native(args)
    source = args.resume_from.resolve() / "accepted"
    current = resolve_generation(source)
    if current is None or current.admission is None:
        raise ValueError("No accepted P11 PRE B24 checkpoint")
    trajectory = read(current.admission)["identity"]["trajectory_id"]
    pre = ForecastRuntime(source, trajectory_id=trajectory).current()
    if pre.clock_s != _B24_CLOCK or pre.event_cursor != 23:
        raise ValueError("B24 requires the exact own qualified PRE B24 and cursor 23")
    archive_calendar = digest(native.calendar)
    args.output.mkdir(parents=True, exist_ok=False)
    placement, support = plan_on_own_pre(args, native, pre.fields, args.fill_fraction)
    birth = native.engine.birth
    own_fields, entry_contact = birth.observe(placement, pre.fields["U"], pre.fields["D"], 0.)
    if set(own_fields) & set(pre.fields) or entry_contact["installed_mass_kg"] != 0.:
        raise ValueError("B24 event is not a new zero-load registration")
    alpha0 = {**pre.fields, **own_fields}
    static_plan = dict(support, source_pre_generation=pre.generation, source_pre_manifest=pre.manifest_sha256,
                       planned_mass_sha256=array_digest(placement["config"]["planned_mass_kg"]),
                       signed_force_sha256=array_digest(placement["force"]), alpha0_contact=entry_contact)
    record(args.output / "OWN_B24_REGISTRATION.json", static_plan)
    identity = replace(pre.identity,
                       recipe_sha256=signature(dict(prior=pre.identity.recipe_sha256, placement=static_plan)))
    span = placement["event"].end - placement["event"].clock
    dt = span // 16
    if span != 16 * dt or dt % 2:
        raise ValueError("Expected the original exact 16/32 B24 ramp grids")
    engine, model = native.engine, native.model
    base = engine.physics
    factor_module = importlib.import_module("advance_b02_pre")
    factors = {}

    def budget():
        if time.monotonic() + 15. >= deadline:
            raise ValueError("P11 resource boundary reached before full B24 admission")

    def phase(context, timed, mode):
        interval = context.end_s - _B24_CLOCK
        i, remainder = divmod(interval, timed.dt_s)
        if remainder or i < 1:
            raise ValueError("Off-grid B24 deposition request")
        result, summary, work = advance(context.parent_fields, timed, i)
        return PhysicalPhase(result, summary, work)

    def advance(prior, timed, index):
        budget()
        inner = []
        original_local = base.mechanics

        def capture(*pos, **kwargs):
            trial = original_local(*pos, **kwargs)
            inner.append(trial[0].copy())
            return trial

        with stable_installed_work(native, prior), patch.object(base, "mechanics", capture):
            end, ledger = birth.step(base, model, timed.factors, native.cohorts, placement,
                                     prior, timed.dt_s, index)
        assert len(inner) == 1
        extra_force = sum((row["force"] for row in native.cohorts), start=ledger["alpha"] * placement["force"])
        port, _ = weak_port_ledger(native.data, model, prior, end, extra_force, inner[0])
        if (port["relative_work_duality"] > 1e-12 or port["full_force_equilibrium_relative"] > 5e-8
                or port["relative_independent_free_mode_residual"] > 5e-8):
            raise ValueError("B24 failed the original P09 signed surface patch work check")
        summary = dict(
            dt_s=timed.dt_s, equilibrium_relative=max(ledger["full_equilibrium_relative"],
                                                     ledger["relative_equilibrium_patch"]),
            trace_m=ledger["patch_port_trace_m"], peak_strain=ledger["own_full_strain"],
            energy_relative=max(ledger["external_work_partition_relative"],
                                ledger["coupled_relative_energy"], ledger["relative_balance"]),
            installed_cohorts=ledger["cohort_contact"],
        )
        return end, summary, dict(original_B24_ledger=ledger, original_P09_signed_work=port)

    def goals(full, fine):
        return np.abs(model["raw_goals"].T @ ((full["U"] - fine["U"]) / model["D"]))

    def commit(trials, whole_diff):
        shutil.copytree(source, args.output / "accepted", ignore=shutil.ignore_patterns("WRITER.lock"))
        store = ForecastRuntime(args.output / "accepted", trajectory_id=trajectory)
        state = store.current()
        changes = {key: {"before": None, "after": list(value.shape)} for key, value in own_fields.items()}
        state = store.advance(state, StepRequest(_B24_CLOCK, Transition.EVENT, placement["event"].ids[0]),
            ForecastMode.REFERENCE, lambda previous, request, mode: NativeTrial(
                identity, 24, alpha0, previous.budget,
                dict(status="PASS", event_layout_changes=changes, research_scenario=static_plan,
                     exact_zero_load_and_no_mechanical_change=True, qualified_ramp_goal_m=whole_diff.tolist()),
                "REFERENCE_DIRECT_NATIVE_B24_REGISTRATION"), calendar_boundary_s=_B24_CLOCK)
        alpha0_generation = state.generation
        for i, proposal in enumerate(trials, 1):
            if i == len(trials):
                full_time = max(proposal.budget["time"], pre.budget["time"] + float(whole_diff[0]))
                proposal = replace(proposal, budget={**proposal.budget, "time": full_time})
            state = store.advance(state, StepRequest(_B24_CLOCK + i*dt),
                                  ForecastMode.REFERENCE, lambda *_, value=proposal: value)
        cold = store.current()
        if (cold.generation != state.generation or digest(native.calendar) != archive_calendar or
                cold.clock_s != placement["event"].end or cold.event_cursor != 24):
            raise ValueError("Accepted detached B24 failed restart or untouched historical calendar verification")
        return cold, alpha0_generation

    try:
        cached_tangents = {}
        if args.reuse_factors_from is not None:
            if not args.reuse_factors_from.resolve().is_relative_to(args.grant.parent.resolve()):
                raise ValueError("Reuse factors only from an own authorized P11 B24 ramp")
            other = read(args.reuse_factors_from / "B24_RESUME.json")
            saved = resolve_generation(args.reuse_factors_from / "accepted")
            if (other["status"] != "PASS_OWN_B24_H1_RAMP" or other["source_p11_pre_generation"] != pre.generation
                    or saved.manifest_sha256 != other["manifest_sha256"]):
                raise ValueError("Cached B24 factor scope is foreign to this own PRE")
            cached_tangents = {row["dt_s"]: row["operator_sha256"] for row in read(saved.admission)["phases"]}
        for stride in (dt, dt // 2):
            budget()
            print(f"B24 preparing native factor {stride}", flush=True)
            if cached_tangents:
                value = engine.reopen_factor(model, stride, args.reuse_factors_from / f"DT_{stride}")
                if matrix_digest(value["A"]) != cached_tangents[stride]:
                    raise ValueError("A changed scenario must not change the reused exact B24 rock tangent")
            else:
                path = args.output / f"DT_{stride}"
                with patch.object(factor_module, "solve_matrix", single_thread_matlab):
                    value = base.prepare_step(model, stride, path)
            factors[stride] = TimedOperator(stride, matrix_digest(value["A"]), value)
            print(f"B24 prepared native factor {stride}", flush=True)
        solver = PhysicalForecastOperator(identity=identity, event_cursor=24, cohorts=(
            "B14", "B16", "B17", *(row["tag"] for row in native.cohorts), "B24"),
            factors=factors.__getitem__, substep=phase, goals=goals, adjudicate=engine.adjudicate)

        fine = SimpleNamespace(fields=alpha0, clock_s=_B24_CLOCK,
                               identity=identity, event_cursor=24, budget=pre.budget)
        coarse = alpha0
        trials = []
        independent_checks = []
        current_scope = "initial"
        for i in range(1, 17):
            current_scope = f"paired_ramp_{i}"
            trial = solver(fine, StepRequest(_B24_CLOCK + i*dt), ForecastMode.REFERENCE)
            fine = SimpleNamespace(**{**vars(fine), "fields": trial.fields,
                                      "clock_s": _B24_CLOCK + i*dt, "budget": trial.budget})
            trials.append(trial)
            current_scope = f"independent_coarse_ramp_{i}"
            coarse, summary, work = advance(coarse, factors[dt], i)
            independent_checks.append(dict(summary=summary, balances=work))
            print(f"B24 qualified paired ramp {i} / 16", flush=True)
        whole_diff = goals(coarse, fine.fields)
        budget_items = {**fine.budget, "time": max(fine.budget["time"], pre.budget["time"] + whole_diff[0])}
        engine.validate_budget(engine.budget_record(budget_items))
        if float(whole_diff.max()) > engine.LIMITS["time"]:
            raise ValueError("Independent original 16/32 B24 ramp protected targets failed the physical criterion")
        record(args.output / "OWN_B24_RAMP_QUALIFICATION.json", dict(
            status="PASS", time_subdivisions=[16, 32], parent=pre.generation, independent_goals_m=whole_diff.tolist(),
            coarse_independent_guards=independent_checks, max_accepted_spatial_time_budget=dict(budget_items),
            paired_physical_hashed_guards=[row.guards for row in trials],
        ))
        cold, alpha0_generation = commit(trials, whole_diff)
        report = dict(status="PASS_OWN_B24_H1_RAMP", actual_clock_s=cold.clock_s, event_cursor=cold.event_cursor,
                      source_p11_pre_generation=pre.generation, alpha0_generation=alpha0_generation,
                      own_final_generation=cold.generation, manifest_sha256=cold.manifest_sha256,
                      native_field_count=len(cold.fields), alpha_end=float(cold.fields["B24_alpha_by_cohort"][0]),
                      own_time_error_m=whole_diff.tolist(), all_original_thresholds_unchanged=True,
                      fill_fraction=args.fill_fraction,
                      qualified_own_scenario="H1_IDEAL_ROUGH_NO_SLIP", not_observed_field_parameter=True,
                      detached_calendar_commit_only=True, archive_calendar_unchanged=True,
                      source_future_archive_opened=False)
        record(args.output / "B24_RESUME.json", report)
        print(report, flush=True)
        return report
    except Exception as error:
        record(args.output / "B24_HOLD.json", dict(status="HOLD_OWN_B24", error=str(error),
               phase=locals().get("current_scope", "factor_or_registration"), own_frontier=pre.generation,
               evidence=locals().get("independent_checks", []), step_guard_observations=native.bracket,
               archive_calendar_unchanged=digest(native.calendar) == archive_calendar,
               source_future_archive_opened=False))
        raise


if __name__ == "__main__":
    import os
    from pathlib import Path
    command = parser()
    command.add_argument("--fill-fraction", type=float, default=.70)
    command.add_argument("--reuse-factors-from", type=Path)
    arguments = command.parse_args()
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[variable] = str(arguments.threads)
    run_birth(arguments)
