"""Resume the native P10/P09 carrier from its accepted 2010 state."""

import argparse
from dataclasses import replace
from datetime import datetime
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch


_REPO = Path(__file__).resolve().parents[2]
_SOURCE_CLOCK = 2_429_935_200
_B24_CLOCK = 2_477_271_600
_STEP = 1_972_350
_ANCHOR = "d439d40b0c7fc508310d7b68036d0721edd248fc49aa78154bc96b462da0b39d"
_STRAIN = .05
_LINEAR = 1e-10
_LOG = logging.getLogger("amhf.p11")


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def record(path, value):
    pending = path.with_suffix(".tmp")
    with pending.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(pending, path)


def authorized(args):
    grant = read(args.grant)
    if grant["campaign"] != "AMHF_P11" or grant["status"] != "EFFECTIVE":
        raise ValueError("Current P11 owner grant is required")
    binding = read(args.grant.with_name("RUN_BINDING.json"))
    if binding["grant_sha256"] != digest(args.grant):
        raise ValueError("P11 owner grant differs from its session binding")
    now = datetime.now().astimezone()
    until = datetime.fromisoformat(grant["heavy_stop_at"])
    if now < datetime.fromisoformat(grant["started_at"]) or until <= now:
        raise ValueError("P11 calculation is outside its owner-granted budget")
    if not 1 <= args.threads <= 4 or not 1 <= args.wall_s <= 3600:
        raise ValueError("Choose 1–4 CPU threads and a bounded run of at most 3600 seconds")
    if not args.output.resolve().is_relative_to(args.grant.parent.resolve()):
        raise ValueError("Write new detached generations inside the approved P11 run store")
    return time.monotonic() + min(args.wall_s, (until - now).total_seconds())


def bind_native(args):
    """Reassemble the exact P10 representation without reopening a future state."""
    import numpy as np
    from scipy.sparse import csr_matrix, hstack
    from native_binding import bind_origin, matrix_digest
    from refine_local_b23 import cohort_maps, make_observer, owner_patches, require, scale_and_assemble
    from vkm_world.representations.world0.event_state_io import load_native_fields

    p10 = args.p10 / "mechanics" / "kr2_forecast_03"
    accepted = read(p10 / "D04_RESUME.json")
    frozen_native = read(args.previous / "refine/x15_time_01/RESUME.json")["own_last_accepted"]

    def checked(item):
        path = Path(item["path"])
        if digest(path) != item["sha256"]:
            raise ValueError(f"Different source dependency: {path.name}")
        return path

    old = load_native_fields(checked(frozen_native["payload"]), layout=frozen_native["layout"],
                             clock_s=frozen_native["clock_s"], identity=frozen_native["identity"],
                             scope=frozen_native["scope"])
    config = read(args.previous / "refine/EXEC_PROGRAM_03.json")
    pins = config["pins"]
    p03 = checked(pins["origin"]).parents[2]
    adopted, bound, origin_fields, _, _, _ = bind_origin(SimpleNamespace(
        public=_REPO, p03=p03, history=args.history, max_wall_s=args.wall_s))
    engine, base = bound.engine, bound.model
    require(bound.window.finish_s == _B24_CLOCK and int(bound.node["research_cursor"]) == 23,
            "The original executed B23 interval changed")
    with np.load(checked(pins["owned_forms"]), allow_pickle=False) as arrays:
        data = dict(arrays)
    p09, expected, _ = scale_and_assemble(data, base, origin_fields, config["criteria"])
    np.testing.assert_array_equal(expected["D"], old["D"])

    from project_b25_pre import model_variant
    p09 = model_variant(base, p09, old, "pre", make_observer(base, data), pins["ownership"])
    import coupled_retained_p2 as kernel
    from bind_b22_p2_ports import rebind
    from mixed_native import port_geometry

    geometry = kernel.scoped_geometry()
    old_width = len(old["D"])
    raw_width = len(base["D"])
    with patch.object(kernel, "OLD_SIZE", old_width):
        capsule = kernel.capsule(geometry, old["D"], 1)

        def inherited_measure(displacement, mechanics):
            return base["observer"].measure(displacement[:raw_width], mechanics)

        model, _ = kernel.extend({**p09, "observer": SimpleNamespace(measure=inherited_measure)}, old, capsule)
    for form in ("K", "S"):
        require(matrix_digest(model["forms"][form]) == accepted["scope"]["operators"][form],
                f"Different P10 state carrier: {form}")
    bracket = []
    retained_measure = model["observer"].measure
    wedge_ids = np.column_stack((data["coarse_raw_dof_0"], data["tail_raw_dof_0"]))
    wedge_owners = tuple(owner_patches(data))

    def measure(displacement, mechanics):
        with patch.object(kernel, "OLD_SIZE", old_width):
            details = retained_measure(displacement, mechanics)
        wedge = [part.max_tet_strain(displacement[row])
                 for part, row in zip(wedge_owners, wedge_ids, strict=True)]
        details.update(new_surface_tet_peak_strain=max(wedge), new_surface_tet_per_parent_strain=wedge)
        details["peak"] = float(max(details["peak"], *wedge))
        return details

    def observe(displacement, mechanics):
        details = measure(displacement, mechanics)
        bracket.append(details)
        require(details["peak"] <= _STRAIN and mechanics["tension_Pa"] <= 1.83e6 + 1e-3,
                f"Original guard on the P10 carrier: peak strain {details['peak']}, "
                f"tension {mechanics['tension_Pa']} Pa")
        return details

    observe.measure = measure
    model["observer"] = observe
    cohorts, vertical = [], {}
    for item in bound.cohorts:
        tag = item["tag"]
        if tag == "B22":
            prior, = cohort_maps(engine, (item,), old_width)
            installed = rebind(prior, port_geometry("B22", base), model, capsule["edges"], old_width=old_width)
            vertical[tag] = installed["vertical_raw"].multiply(model["D"]).tocsr()
        else:
            installed, = cohort_maps(engine, (item,), len(model["D"]))
            registration = read(checked(item["binding"]))
            plan = engine.birth.read_plan(engine.birth.EVENTS[tag], registration, base["D"],
                                          np.flatnonzero(origin_fields["active_global"]), base["P"], base["free"])
            operation = plan["ports"]["floor"][2]
            padding = len(model["D"]) - operation.shape[1]
            vertical[tag] = hstack((operation, csr_matrix((operation.shape[0], padding))), format="csr")
        observed_force = np.asarray(vertical[tag].T @ installed["config"]["planned_mass_kg"]).ravel()
        np.testing.assert_allclose(-engine.birth.G * observed_force, installed["force"], atol=1e-8, rtol=1e-12)
        cohorts.append(installed)
    return SimpleNamespace(adopted=adopted, engine=engine, model=model, cohorts=cohorts, data=data,
                           bracket=bracket, p10=p10, calendar=bound.store / "checkpoint.json",
                           accepted=accepted, checked=checked, vertical=vertical, capsule=capsule, base_model=base)


def archived_event(native):
    """Read the actual B24 proof without loading its foreign PRE/POST payloads."""
    post_file = native.calendar.with_name("B24_POST_RESUME.json")
    post = read(post_file)
    qualification = read(native.checked(post["event_qualification"]))
    ramp = read(post_file.with_name("B24_RAMP_RESUME.json"))
    plan = qualification["operator_recipe"]
    pre = read(native.checked(plan["parent_checkpoint"]))

    def get_width():
        bridge = qualification["admitted_interior_transfer"]
        refs = [pre, bridge] if isinstance(bridge, dict) else [pre]
        for doc in refs:
            layout = doc.get("layout")
            if isinstance(layout, dict) and "U" in layout:
                return layout["U"][0]
        return None

    return dict(tag="B24", archived_event_clock_s=post["clock_s"],
                original_event_ids=qualification["event_ids"], archive_status=qualification["decision"],
                archived_parent_sha256=plan["parent_checkpoint"]["sha256"],
                archived_parent_operator_sha256=plan["parent_operator_sha256"],
                archive_width_declared=get_width(), current_width=len(native.model["D"]),
                archived_ramp_end_s=ramp["clock_s"], carrier_transfer="HOLD_UNQUALIFIED_OWN_B24_PORTS",
                proof_sha256=post["event_qualification"]["sha256"],
                read_whole_future_state=False)


def run(args, *, corrections=None, observer=None):
    """Run the same ForecastRuntime through reference or injected native candidates."""
    deadline = authorized(args)
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = str(args.threads)
    sys.path[:0] = [str(_REPO / name) for name in ("src", "scripts/amhf_p04", "scripts/amhf_p09")]
    sys.path[:0] = [str(args.history / name) for name in ("b24_retained_tet_143798", "b22_b25_mixed_ready")]

    import numpy as np
    from native_binding import matrix_digest
    from refine_local_b23 import physical_step
    from vkm_world.representations.world0.checkpoint_generation import resolve_generation
    from vkm_world.representations.world0.forecast_runtime import (
        ForecastMode, ForecastRuntime, TrialRejected, run_forecast,
    )
    from vkm_world.representations.world0.physical_forecast_operator import (
        PhysicalForecastOperator, PhysicalPhase, TimedOperator, retained_port_work,
    )
    from vkm_world.representations.world0.event_state_io import signature

    args.output.mkdir(parents=True, exist_ok=True)
    native = bind_native(args)
    _LOG.info("Restored P10 representation %s", native.accepted["scope"]["operators"])
    p10_store = native.p10 / "accepted"
    p10_gen = resolve_generation(p10_store)
    p10_doc = read(p10_gen.admission)
    p10_parent = ForecastRuntime(p10_store, trajectory_id=p10_doc["identity"]["trajectory_id"]).current()
    if (p10_parent.clock_s != _SOURCE_CLOCK or p10_gen.manifest_sha256 != native.accepted["final_manifest_sha256"]
            or p10_parent.admission["fields"] != native.accepted["final_field_sha256"]
            or digest(p10_gen.payload) != _ANCHOR):
        raise ValueError("The exact accepted P10 native 2010 parent is required")
    np.testing.assert_array_equal(native.model["D"], p10_parent.fields["D"])
    identity = replace(p10_parent.identity, trajectory_id=args.trajectory)
    engine, model = native.engine, native.model
    calendar_sha = digest(native.calendar)
    source_tangent = {row["dt_s"]: row["operator_sha256"] for row in p10_parent.admission["phases"]}
    event = archived_event(native)
    record(args.output / "B24_SCOPE.json", event)
    if event["archived_event_clock_s"] != _B24_CLOCK:
        raise ValueError("Frozen historical B24 date changed")

    store = ForecastRuntime(args.output / "accepted", trajectory_id=identity.trajectory_id)
    if args.resume_from:
        old_store = args.resume_from.resolve() / "accepted"
        if (store.root.exists() or old_store == store.root.resolve() or
                not old_store.is_relative_to(args.grant.parent.resolve())):
            raise ValueError("Resume into a fresh output from an admitted P11 generation directory")
        shutil.copytree(old_store, store.root, ignore=shutil.ignore_patterns("WRITER.lock"))
    store.root.mkdir(exist_ok=True)
    state = store.current()
    if state is None:
        state = store.initialize(p10_parent.fields, identity=identity, clock_s=p10_parent.clock_s,
                                 event_cursor=23, source_sha256=_ANCHOR, budget=p10_parent.budget)
    else:
        source = next(store.accepted_states())
        if source.admission["source_sha256"] != _ANCHOR or source.identity != identity:
            raise ValueError("Detached retry does not descend from the exact declared P10 source")

    factors = {}

    def prepared(dt):
        if dt not in source_tangent:
            raise TrialRejected(f"No original bound backward Euler factor for {dt} s")
        if dt not in factors:
            folder = native.p10 / f"DT_{dt}"
            factor = engine.reopen_factor(model, dt, folder)
            exact = matrix_digest(factor["A"])
            if exact != source_tangent[dt]:
                raise ValueError("Archived timed factor is no longer the authoritative operator")
            factors[dt] = TimedOperator(dt, exact, factor)
            _LOG.info("Reopened exact P10 factor %d s, %s", dt, exact)
        return factors[dt]

    counters = dict(calls=0, accepted=0, fallback=0)
    repaired_cases = []

    def phase(context, timed, mode):
        if time.monotonic()+15 >= deadline:
            raise TrialRejected("Owner wall budget reached; resume from the accepted pointer")
        native.bracket.clear()
        phase_factor = timed.factors
        route, learned = "REFERENCE_DIRECT_NATIVE", False
        if corrections is not None and mode == ForecastMode.HYBRID:
            candidate = corrections(native, context, timed)

            def solve(rhs):
                nonlocal route, learned
                counters["calls"] += 1
                try:
                    value, kind = candidate(rhs)
                    if (kind not in {"RAW_ACCEPTED", "SCALED_COMPLEMENT", "WARM_ITERATIVE"}
                            or not isinstance(value, np.ndarray) or value.shape != rhs.shape or value.dtype != np.float64
                            or not np.isfinite(value).all()
                            or np.linalg.norm(timed.factors["A"] @ value - rhs) >
                            _LINEAR * max(1., np.linalg.norm(rhs))):
                        raise ValueError("Learned step did not pass the unchanged original linear guard")
                except (ValueError, FloatingPointError):
                    route, learned = "FULL_EXACT_FALLBACK", False
                    counters["fallback"] += 1
                    return timed.factors["solve"](rhs)
                route, learned = kind, True
                counters["accepted"] += 1
                return value

            phase_factor = {**phase_factor, "solve": solve}
        try:
            prior_fields = context.parent_fields
            if args.increment_work:
                # The original evaluator still checks frequency, contact, force partition,
                # active states, time and every numerical tolerance.
                original_ledger = engine.birth.b14.deposited_ledger
                original_evolution = engine.physics.physical_step
                fixed_cohorts = {id(cohort["config"]): cohort["tag"] for cohort in native.cohorts}
                captured = {}

                def capture(*pos, **kw):
                    evolved, guards = original_evolution(*pos, **kw)
                    captured["motion"] = (evolved["U"] - prior_fields["U"]) / model["D"]
                    return evolved, guards

                def ledger(alpha0, alpha1, config, z0, z1, work):
                    previous = original_ledger(alpha0, alpha1, config, z0, z1, work)
                    tag = fixed_cohorts.get(id(config))
                    if tag is None or alpha0 != 1. or alpha1 != 1.:
                        return previous
                    signed_increment = native.vertical[tag] @ captured["motion"]
                    repaired = retained_port_work(z0, z1, signed_increment, config["planned_mass_kg"],
                                                  engine.birth.G, work)
                    if previous["glued_port_virtual_work_relative"] >= 1e-7:
                        repaired_cases.append(dict(phase=context.provenance(), cohort=tag,
                                                   original_absolute_elevation=previous,
                                                   signed_increment=repaired,
                                                   threshold=1e-7))
                    return repaired

                with patch.object(engine.physics, "physical_step", capture), patch.object(
                        engine.birth.b14, "deposited_ledger", ledger):
                    fields, summary, work, _ = physical_step(
                        engine, model, native.cohorts, prior_fields, timed.dt_s, phase_factor, native.data)
            else:
                fields, summary, work, _ = physical_step(
                    engine, model, native.cohorts, prior_fields, timed.dt_s, phase_factor, native.data)
        except ValueError as ex:
            record(args.output / f"HOLD_{context.end_s}_{context.phase}_{mode}.json",
                   dict(phase=context.provenance(), reason=str(ex), guards=native.bracket))
            raise TrialRejected(str(ex)) from ex
        work = dict(P09_surface_port_ledger=work, retained_strain=list(native.bracket))
        return PhysicalPhase(fields, summary, work, route, learned)

    def goals(full, fine):
        return np.abs(model["raw_goals"].T @ ((full["U"] - fine["U"]) / model["D"]))

    def b24_handoff(parent, request, mode):
        raise TrialRejected("B24 existing event proof binds an archived alternative carrier. "
                            "Own B24 port, memory and load transfer require admission.")

    operator = PhysicalForecastOperator(identity=identity, event_cursor=23,
        cohorts=("B14", "B16", "B17", *(row["tag"] for row in native.cohorts)),
        factors=prepared, substep=phase, goals=goals, adjudicate=engine.adjudicate, events=b24_handoff)
    report = run_forecast(store, operator, target_s=args.target_s, step_s=_STEP, mode=args.mode,
                          next_event=lambda _: (_B24_CLOCK, "B24"), observer=observer,
                          target_event_side=args.event_side)
    cold = store.current()
    if (cold.generation != report.frontier.generation or digest(native.calendar) != calendar_sha or
            len(cold.fields) != 116):
        raise ValueError("Cold readback or immutable calendar verification failed")
    result = dict(status="HOLD_ORIGINAL_SCOPE" if report.stop_reason else "PASS_DETACHED_INTERVAL",
                  source_clock_s=_SOURCE_CLOCK, start_of_invocation_s=state.clock_s,
                  frontier_clock_s=cold.clock_s, requested_clock_s=args.target_s,
                  event_cursor=cold.event_cursor, next_calendar_s=_B24_CLOCK, exact_original_strain_gate=_STRAIN,
                  original_p10_native_sha256=_ANCHOR, own_final_generation=cold.generation,
                  own_final_manifest_sha256=cold.manifest_sha256,
                  accepted_steps=[vars(row) for row in report.accepted_steps], attempts=list(report.attempts),
                  final_budget=dict(cold.budget), learned=counters, mode=str(args.mode),
                  stop_reason=report.stop_reason, owner_grant_sha256=digest(args.grant),
                  evaluated_fixed_mass_work_from_signed_increments=args.increment_work,
                  factors={str(dt): value.digest for dt, value in factors.items()},
                  scenario_signature=signature(dict(identity=identity.__dict__, input_native_sha256=_ANCHOR)),
                  cold_reopen_all_116_fields=True, calendar_written=False, future_physical_archive_opened=False)
    record(args.output / "PHYSICAL_RESUME.json", result)
    record(args.output / "WORK_PRECISION.json", repaired_cases)
    return result


def parser():
    cmd = argparse.ArgumentParser(description=__doc__)
    for key in ("p10", "previous", "history", "grant", "output"):
        cmd.add_argument(f"--{key}", type=Path, required=True)
    cmd.add_argument("--target-s", type=int, default=_B24_CLOCK)
    cmd.add_argument("--event-side", choices=("PRE", "POST"), default="PRE")
    cmd.add_argument("--mode", choices=("REFERENCE", "HYBRID"), default="REFERENCE")
    cmd.add_argument("--trajectory", default="P11/P10/P09-own-KrII-L1")
    cmd.add_argument("--resume-from", type=Path)
    cmd.add_argument("--increment-work", action="store_true")
    cmd.add_argument("--threads", type=int, default=2)
    cmd.add_argument("--wall-s", type=int, default=900)
    return cmd


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    print(json.dumps(run(parser().parse_args()), ensure_ascii=True))
