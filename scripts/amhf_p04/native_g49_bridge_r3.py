"""Use a frozen algebraic proposal inside the accepted scoped B23 physical Schur solver."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy import sparse

import native_training_r3 as neural


ROOT = Path(__file__).resolve().parents[1]
PHYSICAL_GOAL_ATOL_M = 1e-8
PHYSICAL_NATIVE_TRACE_ATOL_M = 1e-7


def pin_argument(args, name):
    value = {"path": str(getattr(args, name).resolve()), "sha256": getattr(args, name + "_sha256")}
    source = neural.checked(value)
    return value, json.loads(source.read_bytes())


def bind_bridge(args):
    binding_ref, binding = pin_argument(args, "binding")
    graph_ref, graph = pin_argument(args, "physical_graph")
    data_ref = {"path": str(args.dataset.resolve()), "sha256": args.dataset_sha256}
    dataset, order, offsets = neural.read_dataset(neural.checked(data_ref))
    expected = binding["outputs"]["A_NATIVE_CSR"]
    if (
        dataset["D01"]["sha256"] != binding_ref["sha256"]
        or dataset["operator"]["sha256"] != expected["sha256"]
        or graph["native_operator"]["sha256"] != expected["sha256"]
        or graph["native_operator"]["matrix_digest"] != expected["matrix_digest"]
        or graph["operator_identity"] != binding["full_operator_sha256"]
        or graph["source_date_clock_s"] != binding["clock_s"]
        or graph["source_step_dt_s"] != binding["dt_s"] or
        graph["status"] != "PASS_SCOPED_B23_PHYSICAL_KERNEL_GRAPH_WITH_OPAQUE_EXTERIOR"
    ):
        raise ValueError("Physical graph and numerical iterate do not share the exact B23 support")
    lift = sparse.load_npz(neural.checked(binding["outputs"]["P_NATIVE_CSR"])).tocsr()
    if lift.shape[1] != len(order):
        raise ValueError("Full native lift and graph order differ")
    owner = np.empty(len(order), dtype=np.int64)
    owner[order] = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    all_interiors = []
    port_incidences = 0
    crossing_interiors = 0
    crossing_whole_kernels = 0
    for prism in graph["graphs"]["blocks"]:
        inner = np.asarray(prism["interior_free"], dtype=int)
        raw = np.asarray(prism["interior_raw"], dtype=int)
        ports = np.asarray(prism["retained_coupling_ports_free"], dtype=int)
        ports_raw = np.asarray(prism["retained_coupling_ports_raw"], dtype=int)
        if not (
            np.all(np.asarray(lift[raw, inner]).ravel() == 1)
            and np.all(np.asarray(lift[ports_raw, ports]).ravel() == 1)
        ):
            raise ValueError("Graph's physical trace is not in the exact native solve coordinates")
        crossing_interiors += int(len(set(owner[inner])) > 1)
        crossing_whole_kernels += int(len(set(owner[np.r_[inner, ports]])) > 1)
        all_interiors.append(inner)
        port_incidences += len(ports)
    owned = np.concatenate(all_interiors)
    if len(owned) != len(np.unique(owned)) or len(owned) != graph["n_physical_interiors"]:
        raise ValueError("Physical ownership is no longer unique")
    information = {
        "task": "G49_SCOPED_COMPOSITION_BINDING", "status": "SCOPED_PASS", "D01": binding_ref,
        "D05": graph_ref, "G44": data_ref, "native_linear_identity": expected["matrix_digest"],
        "native_rows": len(order), "physical_prisms": len(all_interiors), "physical_interiors": len(owned),
        "physical_port_incidences_checked": port_incidences, "algebraic_supports": len(offsets) - 1,
        "physical_interiors_crossing_algebraic_groups": crossing_interiors,
        "physical_kernels_or_ports_crossing_algebraic_groups": crossing_whole_kernels,
        "training_heldout_targets_opened": False,
        "neural_training_graph_physical_equivalence": False,
        "scope": "exact scalar DOF addresses permit an algebraic warm vector as arbitrary initial iterate in qualified physical Schur",
        "unchanged_physical_correction": "x = v + BubbleSchur.solve(rhs - A @ v), then authoritative physical guard",
        "learned_physical_alignment_claim": False,
    }
    return information, binding, graph, all_interiors


def checked_slice(args):
    evidence, *_ = bind_bridge(args)
    neural.write_json(args.output, evidence)
    return evidence


def check_warm_before_schur(row, amplitude):
    """Emit a serializable gate decision and request original-factor fallback."""
    row["warm_admitted"] = bool(row["warm_admitted"])
    row["tested_warm_start_difference_vs_deterministic"] = float(
        row["tested_warm_start_difference_vs_deterministic"])
    row["learned_effect_above_fp64_floor"] = bool(
        row["tested_warm_start_difference_vs_deterministic"] > 32 * np.finfo(float).eps * float(amplitude))
    if not (row["warm_admitted"] and row["learned_effect_above_fp64_floor"]):
        row["disposition"] = "LEARNED_WARM_REJECTED_RETURN_TO_ADOPTED_FACTOR"
        raise RuntimeError("Learned warm correction rejected; use the original factor")


def run_native(args):
    began = time.perf_counter()
    if "P04_JOB_DEADLINE_UNIX_S" not in os.environ or neural.stop():
        raise ValueError("G49 requires an active authorized host GPU queue job")
    bridge, binding, graph, interior_groups = bind_bridge(args)
    graph_gate, g48 = pin_argument(args, "g48")
    hook_gate, d07 = pin_argument(args, "d07")
    hook_program = json.loads(neural.checked(d07["program"]).read_bytes())
    eval_gate, g47 = pin_argument(args, "g47")
    if (
        g48.get("status") not in {"SCOPED_PASS", "PARTIAL"}
        or g48.get("scope") != "ACTUAL_B23_PHYSICAL_PRISM_INTERIOR_AND_PORT_ACTION_WITH_OPAQUE_COMPLEMENT"
        or g48.get("characterized_interior_dofs") != bridge["physical_interiors"]
        or max(g48.get("cuda_split_action_fp64_relative_error", [np.inf])) >= 1e-11
        or max(g48.get("cuda_reciprocal_port_work_relative_defect", [np.inf])) >= 1e-11
        or g48.get("graph_evidence_sha256") != bridge["D05"]["sha256"]
        or g48.get("native_cpu_ssm_paired_step_sha256") != graph["actual_native_ssm_parity"]["sha256"]
        or g48.get("hook_evidence_sha256") != hook_gate["sha256"]
        or g48.get("source_binding_sha256") != bridge["D01"]["sha256"]
        or not g48.get("native_cpu_ssm_parity")
        or not g48.get("values_match_exact_native_sparse_cross_blocks")
        or d07.get("status") != "SCOPED_PASS" or hook_program.get("algebraic_binding", {}).get("sha256") != bridge["D01"]["sha256"]
        or not d07.get("exact_cold_restart") or not d07.get("no_calendar_write")
        or g47.get("status") not in {"SCOPED_PASS", "PARTIAL"}
        or g47.get("whole_operator_shape") != binding["outputs"]["A_NATIVE_CSR"]["shape"]
    ):
        raise ValueError("Actual graph, corrector, hook or independent numerical allowlist missing")
    independent = [row for row in g47["whole_native_cases"]
                   if row.get("status") == "SCOPED_PASS" and row["routes"]["hybrid"]["accepted"]
                   and row["routes"]["hybrid"]["warm_admitted"]]
    if not independent:
        raise ValueError("No held-out whole-native case accepted the actual learned warm candidate")
    model_path = neural.checked(g47["frozen"])
    frozen = json.loads(model_path.read_bytes())
    if (frozen["dataset"]["sha256"] != bridge["G44"]["sha256"]
        or frozen.get("architecture") != neural.ARCH or frozen.get("evaluation_generated_or_scored") is not False):
        raise ValueError("Frozen weights are on a different native operator")
    for folder in ("a1", "a2", "gpu"):
        sys.path.insert(0, str(ROOT / folder))
    from native_binding import DT_S, bind_origin, matrix_digest
    import native_hook
    from native_hook import LinearCandidate, advance_bound
    import run_scoped_r0
    from run_scoped_r0 import audit_step
    from b23_bubble_schur import BubbleSchur
    from g43_native_solver import additive_preparation
    from vector_scale_control import cuda_matrix

    adopted, bound, fields, origin_ref, _, origin = bind_origin(args)
    matrix = bound.factor(DT_S)["A"]
    factor = bound.factor(DT_S)["solve"]
    begin = origin["clock_s"]
    end = begin + DT_S
    if matrix_digest(matrix) != bridge["native_linear_identity"] or (
        hook_program["origin"] != origin_ref or d07["through_s"] != end
        or Path(native_hook.__file__).resolve() != neural.checked(hook_program["native_hook"])
    ):
        raise ValueError("Native hook rebuilt a different external operator or origin")
    reference = bound.engine.birth.b14.reopened(d07["accepted_native_successor"])
    goal = sparse.load_npz(neural.checked({"path": str(args.goal.resolve()), "sha256": args.goal_sha256}))
    n = matrix.shape[0]
    free = bound.model["free"]
    if goal.shape != (31, n) or np.asarray(free).shape != (n,):
        raise ValueError("Exact inner PL-12 goal has a changed coordinate binding")
    owned = np.sort(np.concatenate(interior_groups))
    lookup = np.full(n, -1, dtype=int)
    lookup[owned] = np.arange(len(owned))
    schur = BubbleSchur(matrix, owned, factor, rtol=2e-12, groups=[lookup[part] for part in interior_groups])
    torch, module = neural.imports()
    if neural.checked(frozen["source"]) != Path(neural.__file__).resolve() or (
        neural.checked(frozen["graph_source"]) != Path(module.__file__).resolve()
    ):
        raise ValueError("Numerical graph program is not the frozen training implementation")
    device = torch.device("cuda:0")
    bank = neural.Banks(neural.checked(frozen["dataset"]), device, frozen["support_audit"])
    model = module.OperatorCorrection(**neural.ARCH).to(device)
    checkpoint = torch.load(neural.checked(frozen["best_checkpoint"]), map_location="cpu", weights_only=True)
    if checkpoint.get("dataset_sha256") != bridge["G44"]["sha256"]:
        raise ValueError("Frozen weights lost the exact numerical data binding")
    model.load_state_dict(checkpoint["model"])
    model.eval()
    support = [
        (i, torch.as_tensor(bank.indices(i), dtype=torch.long, device=device), bank.support(i)[1])
        for i in range(len(bank.offsets) - 1)
    ]
    gpu_a = cuda_matrix(bank.matrix, torch, torch.float64)
    deterministic, setup = additive_preparation(bank.working, torch)
    trace = []
    stats = []

    def candidate(rhs):
        if neural.stop():
            raise RuntimeError("Job stop requested before model proposal")
        # Match the authoritative and physical-only warm routes on this exact RHS.
        tick = time.perf_counter()
        direct_answer = factor(rhs)
        direct_s = time.perf_counter() - tick
        tick = time.perf_counter()
        physical_answer = schur.solve(rhs)
        physical_only_s = time.perf_counter() - tick
        direct_error = np.linalg.norm(matrix @ direct_answer - rhs) / max(np.linalg.norm(rhs), 1.0)
        physical_error = np.linalg.norm(matrix @ physical_answer - rhs) / max(np.linalg.norm(rhs), 1.0)
        if max(direct_error, physical_error) > 1e-10:
            raise RuntimeError("A matched baseline did not pass the unchanged FP64 linear gate")
        start = time.perf_counter()
        with torch.no_grad():
            device_rhs = torch.as_tensor(rhs, dtype=torch.float64, device=device).reshape(-1, 1)
            coarse = deterministic(device_rhs)
            residual = device_rhs - torch.sparse.mm(gpu_a, coarse)
            delta = torch.zeros_like(coarse)
            for group, rows, features in support:
                scaled, amplitude = bank.model_rhs(group, residual.index_select(0, rows))
                local = bank.native_solution(group, model(features, scaled), amplitude)
                delta.index_copy_(0, rows, local.reshape(-1, 1))
            learned_norm = float(torch.linalg.vector_norm(delta).item())
            start_gpu, admitted = neural.safe_warm(gpu_a, device_rhs, coarse + delta, torch)
            coarse_start, _ = neural.safe_warm(gpu_a, device_rhs, coarse, torch)
            difference = float(torch.linalg.vector_norm(start_gpu - coarse_start).item())
            amplitude = float(torch.linalg.vector_norm(start_gpu).item())
            starter = start_gpu.cpu().numpy().ravel()
        proposal_s = time.perf_counter() - start
        row = {"warm_admitted": admitted,
               "learned_proposal_norm": learned_norm if np.isfinite(learned_norm) else None,
               "tested_warm_start_difference_vs_deterministic": difference,
               "direct_factor_reuse_s": direct_s, "physical_only_Schur_s": physical_only_s,
               "direct_original_relative_residual": float(direct_error),
               "physical_only_original_relative_residual": float(physical_error),
               "proposal_s": proposal_s}
        trace.append(row)
        check_warm_before_schur(row, amplitude)
        error = rhs - matrix @ starter
        start = time.perf_counter()
        answer = starter + schur.solve(error)
        residual_final = np.linalg.norm(matrix @ answer - rhs) / max(np.linalg.norm(rhs), 1.0)
        row.update(physical_schur_correction_s=time.perf_counter() - start,
                   original_relative_residual=float(residual_final))
        return answer

    def accept(value, step):
        admitted, checks = audit_step(bound.model, goal, reference, value, d07["accepted_step"], step)
        stats.append(checks)
        return admitted

    args.output.mkdir(parents=True, exist_ok=False)
    program = adopted.put(args.output / "PROGRAM.json", dict(
        task="G49", origin=origin_ref, operator=bridge["native_linear_identity"], G48=graph_gate,
        D07=hook_gate, G47=eval_gate, model=g47["frozen"], D05=bridge["D05"], fixed_scope=bridge,
        begin_s=begin, end_s=end, learned_step_dt_s=DT_S, learned_halves=False,
        goal_atol_m=PHYSICAL_GOAL_ATOL_M, goal_sha256=args.goal_sha256,
        native_trace_atol_m=PHYSICAL_NATIVE_TRACE_ATOL_M,
        physical_audit_source=neural.ref(run_scoped_r0.__file__),
        physical_admission_unchanged=True, no_training_updates=True))
    options = {DT_S: LinearCandidate("algebraic_warm_plus_exact_physical_Schur",
                                     bridge["native_linear_identity"], candidate)}
    fields_out, step, transaction = advance_bound(adopted, bound, fields, begin, end, args.output / "native", options,
                                                   accept=accept)
    accepted = bool(transaction["route"] == "TRIAL_PASSED"
                    and any(item["kind"] == "CANDIDATE_ACCEPTED" for item in transaction["linear_calls"])
                    and any(row["warm_admitted"] and row["learned_effect_above_fp64_floor"]
                            and row["original_relative_residual"] <= 1e-10 for row in trace))
    successor = bound.engine.detached(args.output, "G49_NATIVE_STEP.npz", fields_out, end,
                                       "P04 guarded B23 algebraic warm start + physical Schur", program)
    bound.engine.compare(bound.engine.birth.b14.reopened(successor), fields_out)
    return adopted.put(args.output / "G49_NATIVE_HYBRID_STEP.json", dict(
        task="G49", status="SCOPED_PASS" if accepted else "HOLD",
        scope="one genuine B23 scoped native step with unchanged physical Schur and SSM",
        reason=None if accepted else "linear or native warm contribution did not pass existing gates",
        programme=program, step=step, transaction=transaction, numerical_calls=trace, state_comparison=stats,
        state=successor, cold_restart_byte_equal=True, native_learned_step_accepted=accepted,
        learned_physical_alignment=False, independent_qualified_warm_cases=len(independent),
        setup=setup, elapsed_total_s=time.perf_counter() - began,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        scope_after_carrier_change="NOT_RUN", historical_write=False))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    check = actions.add_parser("check")
    run = actions.add_parser("run")
    for part in (check, run):
        for name in ("binding", "physical-graph", "dataset"):
            part.add_argument("--" + name, type=Path, required=True)
            part.add_argument("--" + name + "-sha256", required=True)
        part.add_argument("--output", type=Path, required=True)
    for name in ("g47", "g48", "d07", "goal"):
        run.add_argument("--" + name, type=Path, required=True)
        run.add_argument("--" + name + "-sha256", required=True)
    for name in ("public", "p03", "history"):
        run.add_argument("--" + name, type=Path, required=True)
    run.add_argument("--max-wall-s", type=float, default=600.0)
    arguments = parser.parse_args(argv)
    print(json.dumps(checked_slice(arguments) if arguments.action == "check" else run_native(arguments)))


if __name__ == "__main__":
    main()
