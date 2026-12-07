"""Read an independently split whole native system with the frozen P12 weights."""

import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
import json
import os

import numpy as np
import torch

from scripts.amhf_p11.run_hybrid_b23 import EquilibratedPcg
from scripts.amhf_p12.native_bank import load_family, put, sha
from scripts.amhf_p12.selection import POLICY, TASK_COUNT, adjudicate, summarize_development
from scripts.amhf_p12.sparse_train import CSRAction, partition_global_action
from vkm_world.representations.world0.correction_contract import guarded_correction
from vkm_world.representations.world0.forecast_learning import (
    FixedPartitionSeed, LocalCorrectionReach, best_residual_line, best_residual_modes, measure_seed_gain,
)
from vkm_world.representations.world0.pse_full_domain import build_full_domain
from vkm_world.representations.world0.pse_schema import load_schema_checkpoint
from vkm_world.representations.world0.structured_pse import ODD_GATED_ARCHITECTURE, UnifiedPhysicsPSE


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def same_structure(left, right):
    return left["signature"] == right["signature"] and left["schema"] == right["schema"]


def exact_weight_copy(source, wrapper):
    return (same_structure(source, wrapper) and source["model"].keys() == wrapper["model"].keys() and
            all(source_tensor.dtype == wrapper["model"][key].dtype and
                torch.equal(source_tensor, wrapper["model"][key]) for key, source_tensor in source["model"].items()))


def verify_incumbent_wrapper(path, weights, bank_sha256):
    """Bind a step-zero selection to immutable weights and full-bank development evidence."""
    report = weights.get("report", {})
    run_config = weights.get("run_config", {})
    record = report.get("incumbent", {})
    original_path = path.with_name("incumbent.pt")
    receipt_path = path.with_name("incumbent.json")
    if (run_config.get("selection_metric") != POLICY or
            not original_path.is_file() or sha(original_path) != record.get("checkpoint_sha256") or
            not receipt_path.is_file() or sha(receipt_path) != record.get("receipt_sha256")):
        raise ValueError("Step-zero assessment requires the exact immutable P12 incumbent and receipt")
    receipt = json.loads(receipt_path.read_bytes())
    if (receipt.get("status") != "FROZEN_P12_INCUMBENT" or receipt.get("policy") != POLICY or
            receipt.get("bank_sha256") != bank_sha256 or receipt.get("plan_sha256") != weights.get("plan_sha256") or
            receipt.get("development", {}).get("task_count") != TASK_COUNT or
            receipt.get("development") != record.get("development")):
        raise ValueError("Step-zero assessment receipt differs from the frozen full development evaluation")
    original = torch.load(original_path, map_location="cpu", weights_only=True)
    if original["cursor"]["completed_steps"] != record.get("source_optimizer_step"):
        raise ValueError("Step-zero assessment changed the frozen incumbent source step")
    if run_config.get("initial_selection_revision") == "qualified_warm_v1":
        if not same_structure(original, weights):
            raise ValueError("Step-zero assessment changed the frozen incumbent architecture")
        verify_warm_wrapper(path, weights, receipt)
    elif report.get("selection_origin") == "qualified_warm_initialization" or not exact_weight_copy(original, weights):
        raise ValueError("Step-zero assessment changed the frozen incumbent weights")


def verify_warm_wrapper(path, weights, incumbent_receipt):
    report = weights["report"]
    warm = report.get("warm_initialization", {})
    reference = report["incumbent"]
    archive_path = path.with_name("warm_initialization.pt")
    receipt_path = path.with_name("warm_initialization.json")
    if (report.get("selection_origin") != "qualified_warm_initialization" or
            warm.get("checkpoint_sha256") == reference["checkpoint_sha256"] or
            not archive_path.is_file() or sha(archive_path) != warm.get("checkpoint_sha256") or
            not receipt_path.is_file() or sha(receipt_path) != report.get("warm_development_receipt_sha256")):
        raise ValueError("Step-zero assessment requires the exact immutable P12 warm initialization and receipt")
    document = json.loads(receipt_path.read_bytes())
    expected = dict(status="QUALIFIED_P12_WARM_START", policy=POLICY,
                    bank_sha256=incumbent_receipt["bank_sha256"], plan_sha256=weights["plan_sha256"],
                    incumbent_checkpoint_sha256=reference["checkpoint_sha256"],
                    incumbent_receipt_sha256=reference["receipt_sha256"],
                    checkpoint_sha256=warm["checkpoint_sha256"], source_optimizer_step=warm["source_optimizer_step"],
                    development=report.get("initial"), selection=report.get("warm_development_selection"))
    if document != expected:
        raise ValueError("Step-zero assessment changed the full-development warm receipt")
    baseline = summarize_development(incumbent_receipt["development"]["families"])
    candidate = summarize_development(document["development"]["families"])
    decision = adjudicate(candidate, baseline, 1.)
    if (baseline != incumbent_receipt["development"] or candidate != document["development"] or
            decision != document["selection"] or not decision["improved"] or weights.get("best") != decision["score"]):
        raise ValueError("Step-zero warm initialization did not improve the full-development incumbent")
    original = torch.load(archive_path, map_location="cpu", weights_only=True)
    if original["cursor"]["completed_steps"] != warm["source_optimizer_step"] or not exact_weight_copy(original, weights):
        raise ValueError("Step-zero assessment changed the qualified warm weights")


def run(args):
    if args.device == "cuda" and os.getenv("P12_CUDA_LEASE") != "ACTIVE":
        raise ValueError("Native CUDA audit must use the existing GPU lease")
    if sha(args.bank) != args.bank_sha256 or sha(args.checkpoint) != args.checkpoint_sha256:
        raise ValueError("Frozen native numerical inputs changed")
    torch.set_num_threads(2)
    device = torch.device(args.device)
    weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    signature = weights["signature"]
    step = weights["cursor"]["completed_steps"]
    if step < 0 or weights["run_config"]["bank_sha256"] != args.bank_sha256:
        raise ValueError("A selected native checkpoint bound to this bank is required")
    if step == 0:
        verify_incumbent_wrapper(args.checkpoint, weights, args.bank_sha256)
    model = UnifiedPhysicsPSE(residual_conditioned=True, full_domain=True, width=signature["width"],
                              processor_size=signature["processor_size"], levels=signature["levels"],
                              odd_gated=signature["architecture"] == ODD_GATED_ARCHITECTURE).to(device).eval()
    load_schema_checkpoint(model, weights)
    precision = weights["run_config"].get("execution_policy", "reference")
    if args.native_library or args.native_library_sha256:
        from scripts.amhf_p11.train_residual_pse import load_training_library

        load_training_library(args.native_library, args.native_library_sha256, device)
        if weights["run_config"].get("native_library_sha256") != args.native_library_sha256:
            raise ValueError("Frozen weights are bound to different native runtime bytes")
    args.output.mkdir(parents=True, exist_ok=False)
    output = []
    for family in load_family(args.bank, args.split):
        begin = perf_counter()
        material = getattr(family, "material_context", None)
        context = {} if material is None else {"material_context": material}
        case = build_full_domain(family.matrix, family.raw_addresses, protected=family.protected,
                                 coordinate_scale=family.coordinate_scale, xyz=family.xyz,
                                 history_mask=getattr(family, "history_mask", None) if material is None else None,
                                 partition_size=weights["run_config"].get("partition_size", 48),
                                 levels=model.signature["levels"], carrier_id=family.record["family"], **context)
        resident = case.resident(model, device=device, capability=family.capability)
        frame = case.frame(family.U, family.Q, dt_s=family.dt_s)
        bind_s = perf_counter() - begin
        decoder = case.binding.decoder
        a = decoder.matrix
        gpu_operator = CSRAction(a, device)
        global_action = getattr(family, "global_action", None)
        if global_action is None and weights["run_config"].get("selection_metric") == POLICY:
            global_action = partition_global_action(case.mechanics, family.capability)
        anchor = FixedPartitionSeed(case.mechanics, global_action)
        reach = LocalCorrectionReach(decoder)
        pcg = EquilibratedPcg(a, family.capability, args.maxiter, partition_mechanics=case.mechanics,
                              diagnostic_interval=8)

        def correction(rhs, base, direction, target):
            report = guarded_correction(a, rhs, base, direction, goal_rows=family.goals,
                reference=target, protected_basis=decoder.protected, relative_tolerance=1e-10,
                goal_absolute_tolerance=1e-4, energy_relative_tolerance=1e-6,
                iterative_solve=pcg, prefer_original_seed=True)
            status = None if report.selected is None else report.selected.route
            measured = report.selected or report.iterative
            check = None if measured is None or measured.assessment is None else asdict(measured.assessment)
            trace = (pcg.last_run or {}).get("diagnostic_original_residual", {})
            thresholds = {str(level): next((key for key, value in trace.items() if value <= level), None)
                          for level in (1e-2, 1e-3, 1e-4)}
            return dict(route=status, iterative=pcg.last_run, strict_assessment=check,
                        posthoc_diagnostic_first_sampled_iteration=thresholds)

        def proposal(rhs, *, local=False, ablate=False, separate=False):
            return model.propose(resident, frame, rhs, operator_sha256=decoder.operator_sha256,
                                 time_step_s=family.dt_s, global_action=anchor if local else None,
                                 ablate_overlap=ablate, separate_overlap=separate,
                                 resident_inference=precision != "reference",
                                 neural_precision={"resident-bf16": "bf16", "resident-bf16-static": "bf16-static",
                                                   "resident-bf16-static-hp": "bf16-static"}.get(precision, "fp32"),
                                 fast_graph=precision.endswith("-hp"))

        rows = []
        base_frame = frame
        for index in range(min(args.count, family.task_count)):
            rhs, target = family.sample(index)
            if hasattr(family, "sample_state"):
                u, q = family.sample_state(index)
                frame = base_frame if u is family.U and q is family.Q else case.frame(u, q, dt_s=family.dt_s)
            oracle_action = a @ target
            native_action = gpu_operator(torch.as_tensor(target[None, :], dtype=torch.float64, device=device))
            sparse_parity = float(np.linalg.norm(native_action[0].cpu().numpy() - oracle_action)
                                  / np.linalg.norm(oracle_action))
            if not np.isfinite(sparse_parity) or sparse_parity > 1e-12:
                raise ValueError("FP64 sparse training action differs from the original carrier")
            sync(device)
            started = perf_counter()
            raw = proposal(rhs)
            sync(device)
            inference_s = perf_counter() - started
            protected = raw.global_seed + raw.protected_bypass
            full = proposal(rhs, local=True, separate=True)
            ablated = proposal(rhs, local=True, ablate=True)
            local = full.global_seed + full.protected_bypass
            direction, modes = best_residual_modes(a, rhs, local, full.learned_modes)
            corrected = local + direction
            no_overlap = best_residual_line(a, rhs, local, ablated.learned_complement)
            load_error = lambda vector: float(np.linalg.norm(rhs - a @ vector) / np.linalg.norm(rhs))
            cold = correction(rhs, local, None, target)
            warm = correction(rhs, local, corrected - local, target)
            rows.append(dict(index=index, neuron_s=inference_s, raw=load_error(raw.value),
                original_fp64_sparse_action_relative_difference=sparse_parity,
                protected_base=load_error(protected), deterministic_partition=load_error(local),
                learned_plus_partition=load_error(corrected), ablated_overlap=load_error(no_overlap),
                original_residual_mode_step=modes,
                learned_original_gain=measure_seed_gain(a, rhs, local, corrected, min_gain=1e-8),
                protected_residual_defect=full.protected_defect,
                native_reach=reach(rhs, local), surface_raw_error_m=float(np.max(np.abs(family.goals @ (raw.value-target)))),
                surface_corrected_error_m=float(np.max(np.abs(family.goals @ (corrected-target)))),
                cold_corrector=cold, warm_corrector=warm))
        zero = proposal(np.zeros(a.shape[0])).value
        if np.any(zero):
            raise ValueError("The native operator produces a nonzero response to a zero load")
        output.append(dict(family=family.record["family"], rows=a.shape[0], nnz=a.nnz, graph_nodes=resident.level_sizes,
                           learned_lift_columns=decoder.lift.shape[1], protected=decoder.protected.shape[1],
                           bind_s=bind_s, results=rows))
    if not output:
        raise ValueError("There are no audited native families for this split")
    put(args.output / "NATIVE_NUMERICAL_READBACK.json", dict(
        status="SCOPED_NUMERICAL_CONTROL", scope="Whole operator, fixed original state, no physical calendar commit",
        split=args.split, device=str(device), bank_sha256=args.bank_sha256, checkpoint_sha256=args.checkpoint_sha256,
        optimizer_step=step, families=output, execution_policy=precision,
        cuda_peak_reserved_bytes=None if device.type != "cuda" else torch.cuda.max_memory_reserved(device)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("bank", "checkpoint", "output"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("bank", "checkpoint"):
        cli.add_argument(f"--{name}-sha256", required=True)
    cli.add_argument("--split", choices=("train", "dev", "independent"), default="independent")
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    cli.add_argument("--native-library", type=Path)
    cli.add_argument("--native-library-sha256")
    cli.add_argument("--count", type=int, choices=range(1, 9), default=3)
    cli.add_argument("--maxiter", type=int, choices=range(4, 257), default=64)
    run(cli.parse_args())
