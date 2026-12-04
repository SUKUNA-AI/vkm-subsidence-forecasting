"""Measure equal-accuracy solve costs on the frozen manufactured evaluation systems."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from scipy.sparse.linalg import splu
import torch

from .p03_neural import OperatorCorrection, solve_corrected
from .p03_neural_training import (
    _json, _prepare_device, _records, _relative_metrics, _runtime_fields, _sha, case_set,
)


def _rss():
    try:
        import psutil
    except ImportError:
        return None, None
    memory = psutil.Process().memory_info()
    return int(memory.rss), getattr(memory, "peak_wset", None)


def _measure_case(case, model, device, repeats):
    tolerance = 1e-10
    graph = case.graph
    rows = []
    started = perf_counter()
    direct = splu(graph.system.tocsc())
    factor_elapsed = perf_counter() - started
    started = perf_counter()
    graph.tensors(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    graph_setup = perf_counter() - started

    for repeat in range(repeats):
        # Rotate order to avoid a fixed systematic position in each repeated timing sample.
        routes = ("direct", "classical", "hybrid")
        for route in routes[repeat % len(routes):] + routes[:repeat % len(routes)]:
            model_elapsed = None
            iterations = 0
            fallback = False
            warm_start_accepted = False
            if route == "direct":
                started = perf_counter()
                solution = direct.solve(case.rhs)
                total = perf_counter() - started
            elif route == "classical":
                result = solve_corrected(graph, case.rhs, rtol=tolerance)
                solution, total, iterations = result.value, result.elapsed_s, result.iterations
            else:
                def proposal(residual):
                    nonlocal model_elapsed
                    started = perf_counter()
                    candidate = model.propose(graph, residual)
                    model_elapsed = perf_counter() - started
                    return candidate
                result = solve_corrected(graph, case.rhs, propose=proposal, rtol=tolerance)
                solution, total = result.value, result.elapsed_s
                iterations, fallback = result.iterations, result.fallback
                warm_start_accepted = result.warm_start.accepted
            accuracy = _relative_metrics(case, solution)
            if (accuracy["relative_residual"] > tolerance or accuracy["relative_solution_error"] > 1e-7
                    or accuracy["relative_energy_error"] > 1e-7 or accuracy["goal_error"] > 1e-7):
                raise RuntimeError(f"Route {route} missed equal-accuracy criteria in {case.operator_id}")
            setup_elapsed = factor_elapsed if route == "direct" else (
                graph_setup if route == "hybrid" else 0.0)
            rows.append({
                "operator_id": case.operator_id, "rhs_id": case.rhs_id,
                "family": case.family, "dofs": len(case.rhs), "nnz": graph.system.nnz,
                "route": route, "repeat": repeat, "setup_s": setup_elapsed,
                "warm_s": total, "cold_system_s": setup_elapsed + total,
                "proposal_and_transfer_s": model_elapsed, "iterations": iterations,
                "fallback": fallback, "warm_start_accepted": warm_start_accepted,
                **accuracy,
            })
    return rows


def benchmark(root, output, device, max_vram_gib, repeats):
    if repeats < 1:
        raise ValueError("Positive repeat count required")
    if output.exists():
        raise FileExistsError("Use a new benchmark output to avoid replacing evidence")
    load_started = perf_counter()
    _prepare_device(device, max_vram_gib)
    artifacts = {}
    for name in ("TRAINING_MANIFEST.json", "TRAINING_METRICS.json", "BEST.pt",
                 "FROZEN_MODEL.json", "EVALUATION_METRICS.json"):
        artifacts[name] = _sha(root / name)
    freeze = json.loads((root / "FROZEN_MODEL.json").read_text(encoding="utf-8"))
    evaluation = json.loads((root / "EVALUATION_METRICS.json").read_text(encoding="utf-8"))
    if (artifacts["BEST.pt"] != freeze["sha256"]
            or artifacts["TRAINING_MANIFEST.json"] != freeze["training_manifest_sha256"]
            or freeze["sha256"] != evaluation["model_sha256"]):
        raise RuntimeError("Independent evaluation, manifest and frozen checkpoint disagree")
    checkpoint = torch.load(root / "BEST.pt", map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    model = OperatorCorrection(config["width"], config["processor_size"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    load_elapsed = perf_counter() - load_started
    started = perf_counter()
    cases = case_set("evaluation", config["evaluation_cases"], config["seed"],
                     config["min_side"], config["max_side"])
    dataset_elapsed = perf_counter() - started
    if _records(cases) != evaluation["evaluation"]:
        raise RuntimeError("Benchmark operator and RHS IDs must match the independent evaluation")
    training = json.loads((root / "TRAINING_METRICS.json").read_text(encoding="utf-8"))
    training_s = sum(row["elapsed_s"] for row in training)
    rss_before, peak_before = _rss()
    rows = []
    for case in cases:
        rows.extend(_measure_case(case, model, device, repeats))
    rss_after, peak_after = _rss()
    totals = {
        route: {
            "median_warm_s": median(row["warm_s"] for row in rows if row["route"] == route),
            "median_cold_system_s": median(row["cold_system_s"] for row in rows if row["route"] == route),
            "median_steps": median(row["iterations"] for row in rows if row["route"] == route),
            "maximum_relative_residual": max(row["relative_residual"] for row in rows if row["route"] == route),
        } for route in ("direct", "classical", "hybrid")
    }
    hybrid = [row for row in rows if row["route"] == "hybrid"]
    totals["hybrid"]["fallback_samples"] = sum(row["fallback"] for row in hybrid)
    totals["hybrid"]["accepted_warm_starts"] = sum(row["warm_start_accepted"] for row in hybrid)
    totals["hybrid"]["median_proposal_and_transfer_s"] = median(
        row["proposal_and_transfer_s"] for row in hybrid if row["proposal_and_transfer_s"] is not None)
    break_even = {}
    for baseline in ("direct", "classical"):
        difference = totals[baseline]["median_warm_s"] - totals["hybrid"]["median_warm_s"]
        setup_difference = totals["hybrid"]["median_cold_system_s"] - totals["hybrid"]["median_warm_s"]
        setup_difference -= totals[baseline]["median_cold_system_s"] - totals[baseline]["median_warm_s"]
        break_even[baseline] = {
            "median_warm_seconds_saved_per_rhs": difference,
            "illustrative_rhs_count": float(max(0.0, training_s + load_elapsed + setup_difference) / difference)
            if difference > 0 else None,
        }
    receipt = {
        "scope": "frozen manufactured SPD springs; benchmark repeats, no model selection",
        "inputs_sha256": artifacts, "device": str(device), "runtime": _runtime_fields(),
        "cases": len(cases), "repeats_per_case": repeats, "rows": rows, "by_route": totals,
        "training_elapsed_s": training_s, "frozen_model_startup_s": load_elapsed,
        "evaluation_inputs_reconstruction_s": dataset_elapsed,
        "illustrative_amortization_by_baseline": break_even,
        "rss_before_bytes": rss_before, "rss_after_bytes": rss_after,
        "peak_process_rss_bytes": max(peak_before, peak_after) if peak_before is not None
        and peak_after is not None else None,
        "peak_vram_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "peak_vram_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
        "limits": [
            "All solves use the CPU FP64 sparse reference mechanics; the hybrid proposal uses the stated device.",
            "Cold system timing excludes process launch and data reconstruction, which are reported separately.",
            "No whole-mine native or field acceleration claim is made from these small operator families.",
        ],
    }
    _json(output, receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-vram-gib", type=float)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    receipt = benchmark(args.campaign, args.output, torch.device(args.device),
                        args.max_vram_gib, args.repeats)
    print(json.dumps({key: receipt[key] for key in ("cases", "repeats_per_case", "by_route")}), flush=True)


if __name__ == "__main__":
    main()
