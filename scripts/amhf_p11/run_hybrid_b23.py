"""Compare the P11 PhysicsNeMo candidate with the same original native B23 executor."""

import argparse
from collections import Counter
import copy
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[2]


def _read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _remaining(run, output):
    grant_file = run / "OWNER_GRANT.json"
    grant = _read(grant_file)
    binding = _read(run / "RUN_BINDING.json")
    now = datetime.now().astimezone()
    deadline = datetime.fromisoformat(grant["heavy_stop_at"])
    if (grant["campaign"] != "AMHF_P11" or grant["status"] != "EFFECTIVE" or
            binding["grant_sha256"] != _sha(grant_file) or binding["grant_id"] != grant["grant_id"] or
            not (datetime.fromisoformat(grant["started_at"]) <= now < deadline) or
            not output.resolve().is_relative_to(run.resolve()) or (run / "RUN_STOP.json").exists()):
        raise ValueError("Current P11 native trial requires its bound local owner grant")
    return min((deadline - now).total_seconds(), 480.)


class EquilibratedPcg:
    """Fixed congruence and PCG, with the PSE used only to propose the initial vector."""

    def __init__(self, matrix, capability, maxiter):
        from vkm_world.representations.world0.batched_native_pcg import equilibrate
        from vkm_world.representations.world0.solver_capability import iterative_operator

        if capability.system_class != "SPD" or capability.method != "PCG":
            raise ValueError("A trained warm-start cannot authorize PCG")
        original = iterative_operator(matrix, capability)
        self.matrix, self.scale, self.symmetry_defect = equilibrate(original)
        self.maxiter = maxiter
        self.last_run = None

    def __call__(self, rhs, initial):
        import numpy as np
        from scipy.sparse.linalg import cg

        started = perf_counter()
        work = 0

        def iteration(_):
            nonlocal work
            work += 1

        value, info = cg(self.matrix, rhs / self.scale, x0=initial * self.scale,
                         rtol=2e-12, atol=0., maxiter=self.maxiter, callback=iteration)
        self.last_run = dict(iterations=work, status=int(info), seconds=perf_counter()-started,
                             scaling_symmetry_defect=self.symmetry_defect)
        if info or not np.isfinite(value).all():
            raise ValueError("The fixed original-compatible PCG did not converge within its trial cap")
        return value / self.scale


def _model(args):
    import torch
    from vkm_world.representations.world0.pse_schema import load_schema_checkpoint
    from vkm_world.representations.world0.structured_pse import UnifiedPhysicsPSE

    if _sha(args.checkpoint) != args.checkpoint_sha256:
        raise ValueError("The frozen training checkpoint changed")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    signature = checkpoint["signature"]
    model = UnifiedPhysicsPSE(residual_conditioned=True, width=signature["width"],
                              levels=signature["levels"], processor_size=signature["processor_size"]).eval()
    if int(checkpoint["epoch"]) <= 0:
        raise ValueError("Initialized weights cannot be admitted as a trained solver")
    load_schema_checkpoint(model, checkpoint)
    return model, {"epoch": checkpoint["epoch"], "signature": signature,
                   "plan_sha256": checkpoint.get("plan_sha256")}


def _run(args):
    if not 1 <= args.threads <= 4 or not 1 <= args.pairs <= 2 or not 1 <= args.maxiter <= 256:
        raise ValueError("Invalid bounded native comparison settings")
    wall_s = _remaining(args.run, args.output)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = str(args.threads)
    sys.path[:0] = [str(ROOT / place) for place in (
        "src", "scripts/amhf_p04", "scripts/amhf_p05", "scripts/amhf_p07", "scripts/amhf_p08",
        "scripts/amhf_p10")]

    import numpy as np
    from scipy import sparse
    import torch
    from native_binding import DT_S, bind_origin, matrix_digest
    from native_hook import PROTECTED_GOAL_TOLERANCE_M, advance_bound, compare_states
    from pse_native import build_scope
    from run_native_forecast import B23Executor, _inputs, _write, pse_solver_plan
    from run_pse_b23_diagnostic import bound_global_action
    from vkm_world.representations.world0.event_state_io import signature
    from vkm_world.representations.world0.forecast_learning import LocalCorrectionReach, PseBinding, PhysicalPseAction
    from vkm_world.representations.world0.forecast_runtime import (
        ForecastIdentity, ForecastMode, ForecastRuntime, run_forecast,
    )
    from vkm_world.representations.world0.physical_port_io import read_signed_packet

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_grad_enabled(False)
    started = perf_counter()
    refs = _inputs(args.source_program, args.source_program_sha256)
    if _sha(args.port_program) != args.port_program_sha256:
        raise ValueError("The signed port program changed")
    ports = _read(args.port_program)
    adopted, bound, fields, source, _, origin = bind_origin(SimpleNamespace(
        public=ROOT, p03=refs["origin"].parents[2], history=refs["engine"].parent, max_wall_s=wall_s))
    origin_s = origin["clock_s"]
    horizon_s = origin_s + args.pairs * DT_S
    first_budget = dict(bound.tally)
    if horizon_s >= bound.window.finish_s:
        raise ValueError("The held B23 numerical reference does not authorize B24")
    model, checkpoint = _model(args)
    selected_ports = {key: adopted.pin(value["path"], value["sha256"])
                      for key, value in ports["pins"].items() if key in {"B23_PACKET", "D05", "D01"}}
    packet = read_signed_packet(Path(selected_ports["B23_PACKET"]["path"]))
    input_graph = adopted.read(selected_ports["D05"])
    source_linear = adopted.read(selected_ports["D01"])
    native_goals = np.asarray(bound.model["goals"], dtype=np.float64)
    if not np.allclose(native_goals, bound.model["P"].T @ bound.model["raw_goals"], rtol=2e-13, atol=1e-16):
        raise ValueError("The two protected goals differ from the original carrier")
    goals = sparse.csr_matrix(native_goals.T)
    args.output.mkdir(parents=True, exist_ok=False)
    matrix_info = _read(refs["linear_binding"])["outputs"]
    if matrix_info["A_NATIVE_CSR"]["matrix_digest"] != source_linear["outputs"]["A_NATIVE_CSR"]["matrix_digest"]:
        raise ValueError("Independent B23 native source programs bind different operators")
    graphs, factors = {}, {}
    for dt, key in ((DT_S, "A_NATIVE_CSR"), (DT_S // 2, "A_HALF_NATIVE_CSR")):
        phase_setup = perf_counter()
        expected = matrix_info[key]["matrix_digest"]
        factor = bound.factor(dt)
        original = factor["A"]
        if matrix_digest(original) != expected or source_linear["outputs"][key]["matrix_digest"] != expected:
            raise ValueError("Changed original native operator")
        coarse, proof = bound_global_action(adopted, original, expected, bound.recipe_sha256,
                                           dt, ports["e03_globals"][str(dt)])
        carrier, make_frame, graph = build_scope(original, expected, input_graph, packet, bound, fields["D"],
                                                  float(source_linear["rate_per_s"]), model,
                                                  capability=coarse.capability)
        ordered = EquilibratedPcg(original, coarse.capability, args.maxiter)
        reach = LocalCorrectionReach(carrier.binding.decoder)
        factors[dt] = (factor, PseBinding(model, carrier, expected, make_frame, coarse), ordered, reach)
        graphs[dt] = {**graph, "global_proof": proof, "operator": expected,
                      "setup_s": perf_counter()-phase_setup}

    def plan(parent, request):
        """Check candidate phases and their resulting physical state against this same parent."""
        dt = request.end_s - parent.clock_s
        reference_bound = copy.copy(bound)
        reference_bound.tally = dict(parent.budget)
        out = args.output / f"comparison_{parent.clock_s}_{request.end_s}"
        baseline, strict, control = advance_bound(
            adopted, reference_bound, parent.fields, parent.clock_s, request.end_s, out, {})
        numerical = {}

        def check(endpoint, step):
            metrics = compare_states(bound.model, baseline, endpoint)
            valid = (strict["status"] == step["status"] == "PASS" and
                     max(metrics["protected_goals_abs_m"]) <= PROTECTED_GOAL_TOLERANCE_M)
            numerical.update(valid=valid, comparison=metrics, control_timing=control["timing"])
            _write(out / "PHYSICAL_COMPARISON.json", numerical)
            return valid

        settings = dict(relative_tolerance=1e-10, energy_relative_tolerance=1e-6,
                        goal_absolute_tolerance=PROTECTED_GOAL_TOLERANCE_M)
        actions = {duration: PhysicalPseAction(factors[duration][1], goal_rows=goals,
                                               baseline=factors[duration][0]["solve"],
                                               iterate=factors[duration][2], exact=factors[duration][0]["solve"],
                                               guard_options=settings, compare_corrector=True,
                                               local_reach=factors[duration][3])
                   for duration in sorted({dt, dt // 2})}
        return pse_solver_plan(actions, check)

    outputs = {}
    for mode in (ForecastMode.REFERENCE, ForecastMode.HYBRID):
        root = args.output / str(mode).lower()
        root.mkdir()
        store = ForecastRuntime(root / "state", trajectory_id=f"P11-DETACHED-B23-{mode}")
        store.root.mkdir()
        identity = ForecastIdentity(store.trajectory_id, origin["geometry"], origin["physical_operator_sha256"],
                                    bound.recipe_sha256, signature(origin["committed_ids"]))
        store.initialize(fields, identity=identity, clock_s=origin_s, event_cursor=23,
                         source_sha256=source["sha256"], budget=first_budget)
        engine = B23Executor(adopted, bound, identity, root,
                             {duration: row["operator"] for duration, row in graphs.items()},
                             plans={ForecastMode.HYBRID: plan})
        begin = perf_counter()
        result = run_forecast(store, engine, target_s=horizon_s, step_s=DT_S,
                              mode=mode, next_event=lambda _: (bound.window.finish_s, "B24"))
        cold = ForecastRuntime(store.root, trajectory_id=identity.trajectory_id).current()
        if cold.admission["fields"] != result.frontier.admission["fields"]:
            raise ValueError("Cold readback differs")
        routes = [_read(path) for path in sorted(root.glob("*_*/ROUTES.json"))]
        correction_stages = Counter(
            (phase["selected"] or {}).get("route", "NO_CORRECTION_ADMITTED")
            for step in routes for phase in step["correction_phases"])
        outputs[str(mode)] = dict(clock_s=cold.clock_s, generation=cold.generation,
                                  manifest_sha256=cold.manifest_sha256, field_count=len(cold.fields),
                                  status="PASS" if result.stop_reason is None else "HOLD",
                                  stop_reason=result.stop_reason, attempts=result.attempts,
                                  elapsed_s=perf_counter()-begin, learned_pairs=sum(x["learned_accepted"] for x in routes),
                                  native_routes=[x["actual_route"] for x in routes],
                                  attempted_selection_stages=dict(correction_stages),
                                  learned_linear=sum(sum(p["learned_linear"] for p in x["correction_phases"])
                                                     for x in routes))
    hybrid = outputs["HYBRID"]
    _write(args.output / "RESULT.json", dict(
        status="ACCEPTED_LEARNED_PHYSICAL" if hybrid["learned_pairs"] else "HOLD_NO_ACCEPTED_LEARNED_PHYSICAL",
        scope="Detached held-out actual B23 operator family, matched original reference and hybrid",
        origin_clock_s=origin_s, target_clock_s=horizon_s, asked_pairs=args.pairs, model=checkpoint,
        checkpoint_sha256=args.checkpoint_sha256, signed_port_program_sha256=args.port_program_sha256,
        graphs=graphs, routes=outputs, elapsed_s=perf_counter()-started, calendar_write=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "source-program", "port-program", "checkpoint", "output"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("source-program", "port-program", "checkpoint"):
        cli.add_argument(f"--{name}-sha256", required=True)
    cli.add_argument("--threads", type=int, default=2)
    cli.add_argument("--pairs", type=int, default=2)
    cli.add_argument("--maxiter", type=int, default=64)
    _run(cli.parse_args())
