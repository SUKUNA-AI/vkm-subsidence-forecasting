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
    p12_grant = run / "OWNER_GRANT_PILOT.json"
    if p12_grant.is_file():
        grant, binding = _read(p12_grant), _read(run / "RUN_BINDING.json")
        now = datetime.now().astimezone()
        deadline = datetime.fromisoformat(grant["deadline"])
        if (grant["campaign"] != "AMHF_P12" or grant["scope"] != "PILOT" or grant["status"] != "EFFECTIVE"
                or binding["owner"]["sha256"] != _sha(p12_grant)
                or not datetime.fromisoformat(grant["starts_at"]) <= now < deadline
                or not output.resolve().is_relative_to(run.resolve())):
            raise ValueError("The detached B23 control needs its effective P12 pilot grant")
        return min((deadline - now).total_seconds(), 480.)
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

    def __init__(self, matrix, capability, maxiter, *, partition_mechanics=None, diagnostic_interval=0):
        from scipy.sparse.linalg import LinearOperator
        from vkm_world.representations.world0.batched_native_pcg import equilibrate
        from vkm_world.representations.world0.solver_capability import iterative_operator

        if capability.system_class != "SPD" or capability.method != "PCG":
            raise ValueError("A trained warm-start cannot authorize PCG")
        self.original = matrix
        original = iterative_operator(matrix, capability)
        self.matrix, self.scale, self.symmetry_defect = equilibrate(original)
        self.preconditioner = None
        if partition_mechanics is not None:
            if (partition_mechanics.two_level is None or
                    partition_mechanics.decoder.operator_sha256 != capability.matrix_sha256):
                raise ValueError("Fixed partition inverses must share the exact qualified SPD carrier")
            # Capturing the solver here would keep every evicted workset alive until cyclic GC.
            scale = self.scale
            self.preconditioner = LinearOperator(self.matrix.shape, dtype=self.matrix.dtype,
                matvec=lambda value: scale * partition_mechanics.local_precondition(scale * value))
        self.maxiter = maxiter
        self.diagnostic_interval = diagnostic_interval
        self.last_run = None

    def __call__(self, rhs, initial):
        return self._solve(rhs, initial, self.maxiter, require_convergence=True)

    def bounded_iterate(self, rhs, initial, iterations):
        """Return a training iterate from the fixed corrector without granting acceptance."""
        if type(iterations) is not int or not 1 <= iterations <= self.maxiter:
            raise ValueError("A training iterate must be within the fixed PCG cap")
        return self._solve(rhs, initial, iterations, require_convergence=False)

    def _solve(self, rhs, initial, cap, *, require_convergence):
        import numpy as np
        from scipy.sparse.linalg import cg

        started = perf_counter()
        work = 0
        trace = {}
        norm_rhs = max(np.linalg.norm(rhs), np.finfo(float).tiny)

        def iteration(value):
            nonlocal work
            work += 1
            if self.diagnostic_interval and work % self.diagnostic_interval == 0:
                trace[work] = float(np.linalg.norm(self.original @ (value / self.scale) - rhs) / norm_rhs)

        value, info = cg(self.matrix, rhs / self.scale, x0=initial * self.scale,
                         M=self.preconditioner, rtol=2e-12, atol=0., maxiter=cap, callback=iteration)
        answer = value / self.scale
        original_remainder = np.linalg.norm(self.original @ answer - rhs) / norm_rhs
        self.last_run = dict(iterations=work, status=int(info), seconds=perf_counter()-started,
                             scaling_symmetry_defect=self.symmetry_defect,
                             preconditioner="NONE" if self.preconditioner is None else "FIXED_SPD_BLOCK_JACOBI",
                             original_relative_residual=float(original_remainder), diagnostic_original_residual=trace)
        if info < 0 or (require_convergence and info) or not np.isfinite(value).all():
            raise ValueError("The fixed original-compatible PCG did not converge within its trial cap")
        return answer


def _model(args):
    import torch
    from vkm_world.representations.world0.pse_schema import load_schema_checkpoint
    from vkm_world.representations.world0.structured_pse import ODD_GATED_ARCHITECTURE, UnifiedPhysicsPSE

    if _sha(args.checkpoint) != args.checkpoint_sha256:
        raise ValueError("The frozen training checkpoint changed")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    signature = checkpoint["signature"]
    full_domain = "full_domain" in signature["architecture"]
    model = UnifiedPhysicsPSE(residual_conditioned=True, width=signature["width"],
                              levels=signature["levels"], processor_size=signature["processor_size"],
                              full_domain=full_domain,
                              odd_gated=signature["architecture"] == ODD_GATED_ARCHITECTURE).to(args.device).eval()
    steps = checkpoint.get("cursor", {}).get("completed_steps", checkpoint.get("step", 0))
    if int(checkpoint["epoch"]) <= 0 and int(steps) <= 0:
        bank_sha = checkpoint.get("run_config", {}).get("bank_sha256")
        if not bank_sha:
            raise ValueError("Initialized weights cannot be admitted as a trained solver")
        from scripts.amhf_p12.native_readiness import verify_incumbent_wrapper

        verify_incumbent_wrapper(args.checkpoint, checkpoint, bank_sha)
        steps = checkpoint["report"]["incumbent"]["source_optimizer_step"]
        if type(steps) is not int or steps <= 0:
            raise ValueError("The original incumbent has no completed optimizer updates")
    load_schema_checkpoint(model, checkpoint)
    configuration = checkpoint.get("run_config", {})
    return model, {"epoch": checkpoint["epoch"], "optimizer_steps": int(steps), "signature": signature,
                   "plan_sha256": checkpoint.get("plan_sha256"),
                   "execution_policy": configuration.get("execution_policy", "reference"),
                   "expected_library_sha256": configuration.get("native_library_sha256")}


def _run(args):
    if not 1 <= args.threads <= 4 or not 1 <= args.pairs <= 2 or not 1 <= args.maxiter <= 256:
        raise ValueError("Invalid bounded native comparison settings")
    wall_s = _remaining(args.run, args.output)
    if args.device == "cuda" and os.getenv("P12_CUDA_LEASE") != "ACTIVE":
        raise ValueError("CUDA inference must use the active project GPU lease")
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
    from vkm_world.representations.world0.forecast_learning import (
        FixedPartitionSeed, LocalCorrectionReach, PseBinding, PhysicalPseAction,
    )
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
    policy = checkpoint["execution_policy"]
    if policy.endswith("-hp") and (
        checkpoint["expected_library_sha256"] is None
        or checkpoint["expected_library_sha256"] != args.native_library_sha256
    ):
        raise ValueError("The HP mechanical proposal must bind its qualified native library")
    if args.native_library or args.native_library_sha256:
        from scripts.amhf_p11.train_residual_pse import load_training_library

        load_training_library(args.native_library, args.native_library_sha256, torch.device(args.device))
        checkpoint["native_library_sha256"] = args.native_library_sha256
    selected_ports = {key: adopted.pin(value["path"], value["sha256"])
                      for key, value in ports["pins"].items() if key in {"B23_PACKET", "D05", "D01"}}
    packet = read_signed_packet(Path(selected_ports["B23_PACKET"]["path"]))
    input_graph = adopted.read(selected_ports["D05"])
    source_linear = adopted.read(selected_ports["D01"])
    native_goals = np.asarray(bound.model["goals"], dtype=np.float64)
    if not np.allclose(native_goals, bound.model["P"].T @ bound.model["raw_goals"], rtol=2e-13, atol=1e-16):
        raise ValueError("The two protected goals differ from the original carrier")
    goals = sparse.csr_matrix(native_goals.T)
    full_geometry = None
    if model.full_domain:
        if not args.geometry_program or _sha(args.geometry_program) != args.geometry_program_sha256:
            raise ValueError("Full-domain B23 requires a pinned geometry program")
        from scripts.amhf_p11.train_native_teachers import native_mesh
        from scripts.amhf_p12.native_bank import carrier_xyz

        trace, xyz, inherited_d = native_mesh(_read(args.geometry_program)["geometry"])
        if not np.array_equal(inherited_d, fields["D"][:len(inherited_d)]):
            raise ValueError("Inherited B23 geometry uses another coordinate scaling")
        full_geometry, geometric_mask = carrier_xyz(trace, bound.model["free"], xyz, bound.factor(DT_S)["A"])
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
                                                  capability=coarse.capability, full_domain_geometry=full_geometry)
        ordered = EquilibratedPcg(original, coarse.capability, args.maxiter,
            partition_mechanics=carrier.blocks if args.corrector == "block-jacobi" else None)
        reach = LocalCorrectionReach(carrier.binding.decoder)
        seed = FixedPartitionSeed(carrier.blocks, coarse) if model.full_domain else coarse
        precision = "bf16-static" if policy == "resident-bf16-static-hp" else None
        binding = PseBinding(model, carrier, expected, make_frame, seed,
                             neural_precision=precision, fast_graph=policy.endswith("-hp"))
        factors[dt] = (factor, binding, ordered, reach)
        graphs[dt] = {**graph, "global_proof": proof, "operator": expected,
                      "geometric_rows": None if full_geometry is None else int(geometric_mask.sum()),
                      "setup_s": perf_counter()-phase_setup}

    def plan(parent, request):
        """Check candidate phases and their resulting physical state against this same parent."""
        dt = request.end_s - parent.clock_s
        reference_bound = copy.copy(bound)
        reference_bound.tally = dict(parent.budget)
        out = args.output / f"comparison_{parent.clock_s}_{request.end_s}"
        def exact_physical():
            return advance_bound(adopted, reference_bound, parent.fields, parent.clock_s, request.end_s, out, {})

        precomputed = exact_physical() if args.execution == "qualification" else None
        numerical = {}

        def check(endpoint, step):
            baseline, strict, control = precomputed if precomputed is not None else exact_physical()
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
                                               local_reach=factors[duration][3],
                                               residual_updates=args.residual_updates,
                                               safeguard_original_seed=model.full_domain)
                   for duration in sorted({dt, dt // 2})}
        return pse_solver_plan(actions, check)

    outputs = {}
    modes = (ForecastMode.REFERENCE, ForecastMode.HYBRID) if args.execution == "qualification" else (ForecastMode.HYBRID,)
    for mode in modes:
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
        graphs=graphs, routes=outputs, elapsed_s=perf_counter()-started, calendar_write=False,
        execution=args.execution, inference_device=args.device,
        exact_oracle_required_by_original_goal_and_energy_contract=True))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "source-program", "port-program", "checkpoint", "output"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("source-program", "port-program", "checkpoint"):
        cli.add_argument(f"--{name}-sha256", required=True)
    cli.add_argument("--threads", type=int, default=2)
    cli.add_argument("--pairs", type=int, default=2)
    cli.add_argument("--maxiter", type=int, default=64)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--execution", choices=("qualification", "inference"), default="qualification")
    cli.add_argument("--geometry-program", type=Path)
    cli.add_argument("--geometry-program-sha256")
    cli.add_argument("--residual-updates", type=int, choices=range(5), default=0)
    cli.add_argument("--corrector", choices=("equilibrated", "block-jacobi"), default="equilibrated")
    cli.add_argument("--native-library", type=Path)
    cli.add_argument("--native-library-sha256")
    _run(cli.parse_args())
