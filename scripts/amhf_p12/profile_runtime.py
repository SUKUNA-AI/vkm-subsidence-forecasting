"""Profile resident AMHF on matched full native batches and frozen weights."""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from hashlib import file_digest
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "amhf_p11"))
from train_residual_pse import EXECUTION_POLICIES, build_groups, load_training_library
from vkm_world.representations.world0.structured_pse import UnifiedPhysicsPSE


TASKS = (2849, 3651, 847, 2026, 1056, 4098, 4102, 2811)


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def put(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def pcie():
    rows = []
    for bytes_ in (4096, 4 * 1024**2, 32 * 1024**2):
        for pinned in (False, True):
            host = torch.zeros(bytes_, dtype=torch.uint8, pin_memory=pinned)
            target = torch.empty_like(host, device="cuda")
            for direction in ("H2D", "D2H"):
                src, dst = (host, target) if direction == "H2D" else (target, host)
                events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                for _ in range(4):
                    dst.copy_(src, non_blocking=pinned)
                torch.cuda.synchronize()
                start = perf_counter()
                events[0].record()
                for _ in range(32):
                    dst.copy_(src, non_blocking=pinned)
                events[1].record()
                events[1].synchronize()
                per_copy = events[0].elapsed_time(events[1]) / 32
                rows.append(dict(direction=direction, pinned=pinned, bytes=bytes_,
                                 event_ms=per_copy, end_to_end_ms=(perf_counter()-start)*1000/32,
                                 device_event_GB_s=bytes_ / per_copy / 1e6))
    return rows


def gradient(model):
    return torch.cat([p.grad.detach().reshape(-1).cpu().double() for p in model.parameters() if p.grad is not None])


@contextmanager
def phase(name, annotate):
    with torch.profiler.record_function(name), (torch.cuda.nvtx.range(name) if annotate else nullcontext()):
        yield


def profile(args):
    if os.getenv("P12_CUDA_LEASE") != "ACTIVE":
        raise RuntimeError("The AMHF profiling run requires its bound GPU lease")
    if sha(args.bank) != args.bank_sha256 or sha(args.checkpoint) != args.checkpoint_sha256:
        raise ValueError("The profile is tied to exact bank and starting weights")
    torch.set_num_threads(2)
    torch.manual_seed(261211)
    device = torch.device("cuda")
    if args.native_library or args.native_library_sha256:
        load_training_library(args.native_library, args.native_library_sha256, device)
    if args.kernel_tests:
        if not args.native_library:
            raise ValueError("Kernel qualification requires the bound library")
        import pytest

        os.environ.update(AMHF_NATIVE_RESIDENT_LIBRARY=str(args.native_library), AMHF_NATIVE_GPU_TESTS="1")
        if pytest.main(["-q", "tests/world/test_p12_cuda_native.py"]) != 0:
            raise RuntimeError("The AMHF native CPU/CUDA primitive tests did not pass")
    data = json.loads(args.plan.read_bytes())
    original = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(status="RUNNING", torch=str(torch.__version__), cuda=torch.version.cuda,
                  device_capability=list(torch.cuda.get_device_capability()), pcie=[] if args.skip_pcie else pcie(),
                  capture_step=args.capture_step, nvtx=args.nvtx,
                  selected_checkpoint=sha(args.checkpoint), operator_bank=sha(args.bank), cases=[],
                  native_library_sha256=args.native_library_sha256, kernel_tests="PASS" if args.kernel_tests else "NOT_RUN")
    output = args.output / "PROFILE.json"
    put(output, report)
    references = {}
    arms = [arm.split(":") for arm in args.arms]
    for family, (route, batch_size) in ((family, arm) for family in args.operators for arm in arms):
        batch_size = int(batch_size)
        if route not in EXECUTION_POLICIES or not 1 <= batch_size <= len(TASKS):
            raise ValueError("Unsupported profile arm")
        model = UnifiedPhysicsPSE(**data["model"]).to(device).train()
        model.load_state_dict(original["model"])
        args.execution_policy = route
        args.selection_policy = "p12-full-dev"
        args.partition_size = 48
        args.cache_bytes = 3_800_000_000
        with phase("AMHF.carrier_bind", args.nvtx):
            groups = build_groups(data, model, device, ("train",), args=args)
            selected = next((group for group in groups["train"] if group.scope["carrier"] == family), None)
            if selected is None or batch_size > selected.n:
                raise ValueError(f"No qualified '{family}' native arm with {batch_size} tasks")
            ids = torch.tensor([index % selected.n for index in TASKS[:batch_size]])
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.00075, fused=route != "reference")
        cases = dict(route=route, batch_size=batch_size, family=family, operator=selected.scope["operator_sha256"],
                     task_indices=ids.tolist(),
                     n=selected.scope["dofs"], nnz=selected.scope["nnz"])
        report["cases"].append(cases)
        try:
            def trial(update=False, diagnostics=False, *, preload=None):
                optimizer.zero_grad(set_to_none=True)
                with phase("AMHF.forward_and_objective", args.nvtx):
                    loss = selected.loss(model, ids, epoch=1, host_rows=preload)
                with phase("AMHF.backward", args.nvtx):
                    loss.backward()
                if diagnostics:
                    result = (float(loss.detach()), gradient(model))
                if update:
                    with phase("AMHF.optimizer_step", args.nvtx):
                        optimizer.step()
                return result if diagnostics else None

            t0 = perf_counter()
            torch.cuda.reset_peak_memory_stats()
            loss, grad = trial(diagnostics=True)
            torch.cuda.synchronize()
            cases.update(cold_s=perf_counter()-t0, loss=loss, gradient_l2=float(torch.linalg.vector_norm(grad)),
                         n_finite_gradient=int(torch.isfinite(grad).sum()), n_parameters=grad.numel())
            if not torch.isfinite(grad).all() or not np.isfinite(loss) or cases["gradient_l2"] <= 0.:
                raise ArithmeticError("Nonfinite or absent gradient on the full native batch")
            if batch_size == 1:
                reference = references.get(family)
                if route == "reference" or reference is None and route == "resident-fp32":
                    references[family] = (loss, grad, route)
                elif reference is not None:
                    cases["same_input_parity"] = dict(reference=reference[2],
                        loss_relative=abs(loss-reference[0])/abs(reference[0]),
                        gradient_relative_l2=float(torch.linalg.vector_norm(grad-reference[1])
                                                   / torch.linalg.vector_norm(reference[1])),
                        gradient_cosine=float(torch.nn.functional.cosine_similarity(grad,reference[1],dim=0)))
            host_times, complete, kernels = [], [], []
            for _ in range(args.repeats):
                torch.cuda.synchronize()
                start = perf_counter()
                if route == "reference":
                    host_rows = None
                else:
                    with phase("AMHF.host_rows", args.nvtx):
                        host_rows = selected.host_rows(ids.tolist())
                host_times.append(perf_counter()-start)
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                trial(update=True, preload=host_rows)
                b.record()
                b.synchronize()
                complete.append(perf_counter()-start)
                kernels.append(a.elapsed_time(b)/1000)
            if args.capture_step:
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStart()
                try:
                    trial(update=True)
                    torch.cuda.synchronize()
                finally:
                    torch.cuda.cudart().cudaProfilerStop()
            cases.update(status="MEASURED", median_complete_s=median(complete), samples_s=batch_size/median(complete),
                         cuda_stream_s=median(kernels), host_rows_s=median(host_times),
                         peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                         peak_reserved_bytes=torch.cuda.max_memory_reserved())
            if args.trace and batch_size == 1 and route != "resident-bf16":
                try:
                    supported = torch.profiler.supported_activities()
                    with torch.profiler.profile(activities=list(supported)) as capture:
                        trial()
                        torch.cuda.synchronize()
                    capture.export_chrome_trace(str(args.output/f"{family}-{route}.json"))
                    cases["trace"] = "CAPTURED"
                except (RuntimeError, ValueError) as error:
                    cases["trace"] = f"HOLD {error}"
        except (torch.OutOfMemoryError, ArithmeticError, RuntimeError) as error:
            cases.update(status="HOLD", error=str(error))
        finally:
            del optimizer, selected, groups, model
            torch.cuda.empty_cache()
        put(output, report)
        print(json.dumps(cases, allow_nan=False), flush=True)
    report["status"] = "FINISHED"
    put(output, report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "bank", "checkpoint", "output"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--bank-sha256", required=True)
    cli.add_argument("--checkpoint-sha256", required=True)
    cli.add_argument("--repeats", type=int, default=5)
    cli.add_argument("--operators", nargs="+", default=["B18"], help="Train-only native operator carrier labels")
    cli.add_argument("--skip-pcie", action="store_true", help="Exclude standalone PCIe probes")
    cli.add_argument("--nvtx", action="store_true")
    cli.add_argument("--capture-step", action="store_true", help="Mark one post-warmup iteration for CUDA profilers")
    cli.add_argument("--arms", nargs="+", default=["reference:1","resident-fp32:1","resident-fp32:2",
                                                    "resident-fp32:4","resident-fp32:8","resident-bf16:1"])
    cli.add_argument("--trace", action="store_true")
    cli.add_argument("--native-library", type=Path)
    cli.add_argument("--native-library-sha256")
    cli.add_argument("--kernel-tests", action="store_true")
    profile(cli.parse_args())
