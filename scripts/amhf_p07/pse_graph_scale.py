"""Measure the actual untrained structured PhysicsNeMo path on declared spring carriers."""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter, time

import numpy as np
import torch

from pse_manufactured import case_state, signed_chain
from vkm_world.representations.world0.global_mechanics import GlobalAction
from vkm_world.representations.world0.solver_capability import classify
from vkm_world.representations.world0.structured_pse import PhysicsStructuredEncoder


def write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def run_case(nodes, depth, seed, device, repeats, deadline):
    started = perf_counter()
    bound, specs, features = signed_chain(nodes, seed, "layered", carrier_id=f"scale-{nodes}", depth=depth)
    decoder = bound.decoder
    matrix = decoder.matrix
    position = np.linspace(0., np.pi, matrix.shape[0])
    global_basis = np.column_stack(tuple(np.cos(k * position) for k in range(4)))
    global_action = GlobalAction(matrix, classify(matrix), global_basis)
    frame, residual, _ = case_state(bound, features, seed + 1)
    torch.manual_seed(seed + 2)
    model = PhysicsStructuredEncoder(specs, edge_kind_names=("shared_physical_port",),
                                     coarse_levels=depth, width=8, processor_size=1).to(device).eval()
    synchronize = torch.cuda.synchronize if device == "cuda" else lambda: None
    setup_s = perf_counter() - started
    measurements = {}
    for label, action in (("local", None), ("local_plus_exact_identity_global", global_action)):
        samples = []
        for repeat in range(repeats + 1):
            if time() >= deadline:
                raise TimeoutError("Registered scale window elapsed")
            synchronize()
            start = perf_counter()
            result = model.propose(bound, frame, residual, operator_sha256=decoder.operator_sha256,
                                   global_action=action)
            synchronize()
            duration = perf_counter() - start
            if repeat:
                samples.append(duration)
        relative = np.linalg.norm(residual - matrix @ result.value) / np.linalg.norm(residual)
        if not np.isfinite(relative) or result.protected_defect > 1e-10:
            raise RuntimeError("Scale proposal violated the original coordinate checks")
        measurements[label] = dict(raw_relative_residual=float(relative),
                                   protected_defect=result.protected_defect, seconds=samples,
                                   median_s=median(samples))
    return dict(graph_nodes=nodes, native_dofs=matrix.shape[0], matrix_nnz=matrix.nnz,
                message_edges=bound.graph.tensors(device, torch.float32).edges.shape[1],
                port_incidences=len(bound.ports.incidences), port_rows=bound.ports.trace.shape[0],
                mechanical_rows=decoder.lift.shape[1], memory_rows=int(decoder.layout.m_ptr[-1]),
                coarse_level_nodes=[level.prolongation.shape[1] for level in bound.graph.levels],
                global_rank=global_action.rank, setup_s=setup_s, arms=measurements,
                peak_reserved_bytes=torch.cuda.max_memory_reserved() if device == "cuda" else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", nargs="+", required=True, help="NODE_COUNT:COARSE_LEVEL_COUNT")
    p.add_argument("--repeats", type=int, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if not 1 <= args.repeats <= 10:
        p.error("Expected 1–10 measured repetitions")
    cases = [tuple(map(int, item.split(":"))) for item in args.cases]
    if any(not (1000 <= size <= 250000 and 2 <= depth <= 5) for size, depth in cases):
        p.error("Scale outside enrolled sizes and depths")
    deadline = float("inf")
    if args.device == "cuda":
        if not os.environ.get("P05_JOB_DEADLINE_UNIX_S") or not torch.cuda.is_available():
            p.error("The sole authorized CUDA queue is required")
        deadline = float(os.environ["P05_JOB_DEADLINE_UNIX_S"])
        cap = 4 * 2**30
        free, total = torch.cuda.mem_get_info()
        if free < cap + 2**30:
            p.error("Insufficient GPU memory with the 1 GiB reserve")
        torch.cuda.set_per_process_memory_fraction(cap / total)
    args.out.mkdir(parents=True, exist_ok=False)
    receipt = dict(status="RUNNING", scope="manufactured untrained graph forward", training=False,
                   actual_device=args.device, torch=torch.__version__, physicsnemo=version("nvidia-physicsnemo"),
                   warm_repeats=args.repeats, cases=[], raw_is_authoritative=False)
    for size, depth in cases:
        if args.device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        receipt["cases"].append(run_case(size, depth, 7003 + size, args.device, args.repeats, deadline))
        write(args.out / "D03_SCALE_RECEIPT.json", receipt)
        print(f"Completed {size} nodes, {depth} coarse levels", flush=True)
    receipt["status"] = "SCOPED_PASS"
    write(args.out / "D03_SCALE_RECEIPT.json", receipt)


if __name__ == "__main__":
    main()
