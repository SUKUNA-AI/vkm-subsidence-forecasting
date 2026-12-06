"""Own B23 causal forecast on recovered native factors, under the active P10 grant."""

import argparse
import copy
from datetime import datetime
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace


_REPO = Path(__file__).resolve().parents[2]
_SOURCE_BINDINGS = ("engine", "origin", "origin_index", "linear_binding")


@dataclass(frozen=True)
class SolverPlan:
    candidates: dict
    verify_complete: object
    declared_route: str
    overrides: dict | None = None
    phase_actions: tuple = ()


def pse_solver_plan(actions_by_duration, verify_complete):
    """Bind actions built for this pair only, with an independent complete-step gate."""
    from native_hook import LinearCandidate

    candidates = {dt: LinearCandidate("PHYSICSNEMO_PSE", action.binding.operator_sha256,
                                      context_action=action)
                  for dt, action in actions_by_duration.items()}
    return SolverPlan(candidates, verify_complete, "PSE", phase_actions=tuple(actions_by_duration.values()))


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write(path, value):
    stage = path.with_suffix(".tmp")
    with stage.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(stage, path)


def _authorize(run, out, requested_s):
    binding = _read(run / "RUN_BINDING.json")
    grant_path = run / "OWNER_GRANT.json"
    grant = _read(grant_path)
    if (binding["grant_sha256"] != _sha(grant_path) or binding["grant_id"] != grant["grant_id"] or
            grant["campaign"] != "AMHF_P10" or grant["status"] != "EFFECTIVE" or
            not out.resolve().is_relative_to(run.resolve()) or (run / "RUN_STOP.json").exists()):
        raise ValueError("Current P10 grant and detached output binding required")
    now = datetime.now().astimezone()
    start = datetime.fromisoformat(grant["started_at"])
    cutoff = datetime.fromisoformat(grant["heavy_stop_no_later_than"])
    if not start <= now < cutoff or not math.isfinite(requested_s) or requested_s <= 0:
        raise ValueError("P10 native experiment is outside its resource window")
    return min(requested_s, (cutoff - now).total_seconds()), binding


def _inputs(program, expected_sha):
    if _sha(program) != expected_sha:
        raise ValueError("The exact qualified B23 source program is required")
    refs = _read(program)["inputs"]
    paths = {}
    for key in _SOURCE_BINDINGS:
        path = Path(refs[key]["path"])
        if _sha(path) != refs[key]["sha256"]:
            raise ValueError(f"Different B23 input: {key}")
        paths[key] = path
    return paths


class C1Observer:
    """Project accepted state fields to the registered C1 surface and PL-12."""

    def __init__(self, path, sha256, trace_program, trace_sha256, raw_size):
        import numpy as np
        from read_surface_forecasts import checked
        from vkm_world.representations.world0.forecast_surface import bind_c1_surfaces

        if _sha(path) != sha256 or _sha(trace_program) != trace_sha256:
            raise ValueError("Surface and trace programs must retain their exact source bindings")
        self.binding = dict(locator_sha256=sha256, trace_program_sha256=trace_sha256)
        locator = _read(path)["pins"]
        refs = _read(trace_program)["pins"]
        with (np.load(checked(locator["surface"]), allow_pickle=False) as geometry,
              np.load(checked(locator["observation_support"]), allow_pickle=False) as stations,
              np.load(checked(refs["trace"]), allow_pickle=False) as trace):
            if (not np.array_equal(stations["raw_vertical_dofs"], trace["old_raw_dof"]) or
                    not np.array_equal(stations["shape_weights"], trace["old_W"]) or
                    trace["physical_sign_up"].item() != 1):
                raise ValueError("B23 surface and PL-12 do not use the same physical trace")
            self.supports = bind_c1_surfaces(
                xy_m=geometry["xy"], triangles=geometry["triangles"], frame_id=geometry["frame_id"].item(),
                vertical_raw_dofs=stations["raw_vertical_dofs"], raw_size=raw_size,
                station_ids=stations["station_ids"], station_xy_m=trace["station_xy_m"],
                station_weights=stations["shape_weights"])
        self.series = ([], [])

    def __call__(self, state):
        from vkm_world.representations.world0.forecast_surface import observe_accepted

        for support, epochs in zip(self.supports, self.series, strict=True):
            epochs.append(observe_accepted(
                support, state.fields["U"], trajectory_id=state.identity.trajectory_id,
                representation_id=state.identity.representation_sha256, generation=state.generation,
                parent_generation=state.parent_generation, clock_s=state.clock_s,
                transition=state.admission["transition"], accepted=True))

    def report(self, clock_s, hold):
        from vkm_world.representations.world0.forecast_surface import surface_series

        return dict(binding=self.binding, observations_read=False, field_score=False,
                    **{label: surface_series(series, requested_clock_s=clock_s, stop_reason=hold)
                       for label, series in zip(("whole_surface", "pl12"), self.series, strict=True)})


def _observer(args, raw_size):
    support_inputs = (args.support_program, args.support_program_sha256, args.trace_program,
                      args.trace_program_sha256)
    if any(support_inputs) and not all(support_inputs):
        raise ValueError("Provide both exact projection program bindings together")
    return C1Observer(*support_inputs, raw_size) if all(support_inputs) else None


def _readback(args):
    sys.path.insert(0, str(_REPO / "src"))
    from vkm_world.representations.world0.forecast_runtime import ForecastRuntime

    result = _read(args.readback / "RESULT.json")
    store = ForecastRuntime(args.readback / "state", trajectory_id="P10-B23-detached-reference")
    observer = None
    for state in store.accepted_states():
        if observer is None:
            observer = _observer(args, state.fields["U"].size)
            if observer is None:
                raise ValueError("Surface readback requires both exact support programs")
        observer(state)
    if observer is None or state.generation != result["frontier_generation"]:
        raise ValueError("Surface series did not end at the receipted native frontier")
    if args.output.exists():
        raise FileExistsError(args.output)
    _write(args.output, observer.report(result["requested_clock_s"], result["stop_reason"]))


class B23Executor:
    """Bind the P03/P04 physical authority to the shared accepted runtime.

    Candidate plans, when qualified, are injected at the existing linear hook.
    They declare their type separately from the result of the original guards.
    """

    def __init__(self, adopted, bound, identity, output, matrix_by_duration, plans=None):
        self.adopted = adopted
        self.bound = bound
        self.identity = identity
        self.output = output
        self.matrix_by_duration = dict(matrix_by_duration)
        self.plans = dict(plans or {})

    def __call__(self, parent, request, mode):
        from native_hook import advance_bound
        from vkm_world.representations.world0.forecast_runtime import (
            ForecastMode, NativeTrial, Transition, TrialRejected,
        )

        if parent.identity != self.identity or parent.event_cursor != 23:
            raise ValueError("Wrong B23 origin or physical operator")
        if request.transition != Transition.INTERVAL:
            raise TrialRejected("B23 binding ends at the original B24 event")
        duration = request.end_s - parent.clock_s
        if duration not in self.matrix_by_duration or duration // 2 not in self.matrix_by_duration:
            raise TrialRejected("No matching qualified FULL/HALF B23 factors for this duration")
        path = self.output / f"{parent.clock_s}_{request.end_s}_{mode}"
        clone = copy.copy(self.bound)
        clone.tally = dict(parent.budget)
        plan = self.plans.get(mode)
        if mode != ForecastMode.REFERENCE and plan is None:
            raise TrialRejected(f"{mode}: no admitted solver plan for this exact B23 ABI")
        trial_plan = plan(parent, request) if plan else SolverPlan({}, None, "AUTHORITATIVE_DIRECT")
        planned = trial_plan.declared_route
        if planned not in ("AUTHORITATIVE_DIRECT", "DETERMINISTIC_REDUCTION", "RESIDENT_DIRECT", "PSE"):
            raise ValueError("Unknown B23 candidate stage")
        try:
            fields, original, report = advance_bound(
                self.adopted, clone, parent.fields, parent.clock_s, request.end_s, path, trial_plan.candidates,
                trial_plan.verify_complete, factor_overrides=trial_plan.overrides, read_context=True)
        except ValueError as error:
            if str(error).startswith("Unchanged native guard rejected step:"):
                raise TrialRejected(str(error)) from error
            raise
        phases = tuple(original["substep_contexts"])
        if any(self.matrix_by_duration[row["dt_s"]] != row["operator_sha256"] for row in phases):
            raise ValueError("An exact B23 native tangent binding changed")
        calls = report["linear_calls"]
        accepted = sum(row["kind"] == "CANDIDATE_ACCEPTED" for row in calls)
        stayed_candidate = report["route"] == "TRIAL_PASSED" and accepted == len(calls) == 3
        actual = planned if not plan or stayed_candidate else "AUTHORITATIVE_FALLBACK"
        learned = False
        correction = [witness for action in trial_plan.phase_actions for witness in action.witnesses]
        if actual == "PSE":
            selected = {row["context"]["phase"]: row for row in correction}
            useful = {row["selected"]["route"] for phase, row in selected.items()
                      if phase in ("HALF1", "HALF2") and row["learned_linear"]}
            actual = "PSE_WITHOUT_LEARNED_ADMISSION"
            if mode == ForecastMode.HYBRID and useful:
                actual = next(route for route in ("WARM_ITERATIVE", "SCALED_COMPLEMENT", "RAW_ACCEPTED")
                              if route in useful)
                learned = True
        _write(path / "ROUTES.json", {**report, "requested_mode": str(mode), "actual_route": actual,
                                      "learned_accepted": learned, "correction_phases": correction})
        return NativeTrial(self.identity, 23, fields, clone.tally,
                           {**original, "substep_contexts": None}, actual, phases, learned)


def _main(args):
    if args.readback:
        _readback(args)
        return
    if not all((args.run, args.source_program, args.source_program_sha256)):
        raise ValueError("The live run requires its grant and exact source program")
    wall_s, binding = _authorize(args.run, args.output, args.max_wall_s)
    paths = _inputs(args.source_program, args.source_program_sha256)
    if not 1 <= args.threads <= 2 or not 1 <= args.pairs <= 2:
        raise ValueError("The initial B23 experiment is bounded to 1–2 threads and 1–2 pairs")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = str(args.threads)
    sys.path[:0] = [str(_REPO / name) for name in ("src", "scripts/amhf_p04")]
    from native_binding import DT_S, bind_origin
    from vkm_world.representations.world0.event_state_io import signature
    from vkm_world.representations.world0.forecast_runtime import (
        ForecastIdentity, ForecastMode, ForecastRuntime, run_forecast,
    )

    start = time.monotonic()
    adopted, bound, origin_fields, source, _, origin = bind_origin(SimpleNamespace(
        public=_REPO, p03=paths["origin"].parents[2], history=paths["engine"].parent, max_wall_s=wall_s))
    origin_s = origin["clock_s"]
    target_s = origin_s + args.pairs * DT_S
    if target_s >= bound.window.finish_s:
        raise ValueError("Target crosses the bound B24 event")
    factor_info = _read(paths["linear_binding"])["outputs"]
    matrices = {DT_S: factor_info["A_NATIVE_CSR"]["matrix_digest"],
                DT_S // 2: factor_info["A_HALF_NATIVE_CSR"]["matrix_digest"]}
    identity = ForecastIdentity(
        "P10-B23-detached-reference", origin["geometry"], origin["physical_operator_sha256"],
        bound.recipe_sha256, signature(origin["committed_ids"]))
    args.output.mkdir(parents=True, exist_ok=False)
    store = ForecastRuntime(args.output / "state", trajectory_id=identity.trajectory_id)
    store.root.mkdir()
    executor = B23Executor(adopted, bound, identity, args.output, matrices)
    origin_state = store.initialize(origin_fields, identity=identity, clock_s=origin_s, event_cursor=23,
                                    source_sha256=source["sha256"], budget=bound.tally)
    observer = _observer(args, origin_fields["U"].size)
    run = run_forecast(store, executor, target_s=target_s, step_s=DT_S,
                       mode=ForecastMode.REFERENCE, next_event=lambda _: (bound.window.finish_s, "B24"),
                       observer=observer)
    cold = ForecastRuntime(store.root, trajectory_id=identity.trajectory_id).current()
    if cold.admission["fields"] != run.frontier.admission["fields"] or cold.generation != run.frontier.generation:
        raise ValueError("Cold readback differs from the accepted result")
    receipt = dict(
        campaign="AMHF_P10", status="HOLD" if run.stop_reason else "PASS",
        source_program_sha256=args.source_program_sha256, grant_sha256=binding["grant_sha256"],
        origin_generation=origin_state.generation, origin_clock_s=origin_s,
        frontier_generation=cold.generation, frontier_parent=cold.parent_generation,
        frontier_manifest_sha256=cold.manifest_sha256, frontier_clock_s=cold.clock_s,
        field_count=len(cold.fields), frontier_q_sha256=cold.admission["fields"]["Q"],
        origin_q_sha256=origin_state.admission["fields"]["Q"], numerical_budget=dict(cold.budget),
        requested_clock_s=target_s, stop_reason=run.stop_reason, attempts=run.attempts,
        threads=args.threads, elapsed_s=time.monotonic()-start, original_calendar_write=False,
        learned_accepted=False, native_route="AUTHORITATIVE_DIRECT",
    )
    _write(args.output / "RESULT.json", receipt)
    if observer is not None:
        _write(args.output / "SURFACE.json", observer.report(target_s, run.stop_reason))
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for option in ("run", "source-program", "readback", "support-program", "trace-program"):
        cli.add_argument(f"--{option}", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    for name in ("source", "support", "trace"):
        cli.add_argument(f"--{name}-program-sha256")
    cli.add_argument("--max-wall-s", type=float, default=300.0)
    cli.add_argument("--threads", type=int, default=2)
    cli.add_argument("--pairs", type=int, default=2)
    _main(cli.parse_args())
