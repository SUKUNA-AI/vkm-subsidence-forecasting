"""Read-only paired runtime probe over intact, pinned R2 FIT accumulations."""

import math
import os
from statistics import median
from time import perf_counter

import torch

from scripts.amhf_p12.hp_gradient_route import production_gradient_route
from scripts.amhf_p12.hp_objective import C1_REVISION
from scripts.amhf_p12.hp_r2_gradient_calibration import (
    _digest_object, _fit_rows, _norm, _ratios, _require_sha,
)
from scripts.amhf_p12.hp_r2_monitor import _stage_metadata
from scripts.amhf_p12.hp_residuals import _digest_model
from scripts.amhf_p12.hp_runtime_benchmark import peak_rss_bytes


SCHEMA = "amhf.cold-r2.fit-runtime-benchmark/1"
SOURCE_INDEX_SHA256 = "bfd8f012997ddd89f9e69ab4776aea8cb1756810b5fb0a348f477b0283caaac6"
# Spread 8 full groups over early/middle/late schedule, then include both
# partial-group sizes. Each of the 10 groups touches a different operator link.
FIT_GROUPS = (8, 128, 205, 312, 316, 397, 560, 803, 990, 1495)
THREAD_VARIABLES = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")


def _runtime_selection(batches, plan, monitor, indices):
    if (len(indices) != 64 or any(type(i) is not int or not 0 <= i < len(plan.order) for i in indices)
            or tuple(sorted(set(indices))) != indices or not set(FIT_GROUPS) <= set(indices)):
        raise ValueError("The runtime probe needs its exact sorted 64-group FIT source")
    scoped, _ = _fit_rows(batches, tuple(plan.order[i] for i in indices), monitor)
    selected = []
    operators = set()
    for index, micros in zip(indices, scoped, strict=True):
        if index not in FIT_GROUPS:
            continue
        physical_counts = [len(native) for _, native, _ in micros]
        links = {batches[g].family.record["operator_id"] for g, _, _ in micros}
        expected = 1 if index == 990 else 2 if index == 312 else 4
        if physical_counts != [2] * expected or len(links) != 1 or operators & links:
            raise ValueError("A runtime group changed size or operator locality")
        operator = links.pop()
        operators.add(operator)
        max_closure = max(
            _stage_metadata(batches[g].family, i)["stage_certificate"]["original_closure_stage_relative"]
            for g, native, _ in micros for i in native
        )
        selected.append((index, micros, operator, max_closure))
    return selected


def _memory(device):
    return dict(process_peak_rss_bytes=peak_rss_bytes(),
                cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None)


def _observe_group(model, batches, parameters, micros, device, should_stop):
    count = sum(len(indices) for _, indices, _ in micros)
    is_cuda = device.type == "cuda"
    start_event = end_event = None
    if is_cuda:
        torch.cuda.synchronize(device)
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
    records = []
    try:
        started = perf_counter()
        if start_event is not None:
            start_event.record(torch.cuda.current_stream(device))
        for group, indices, selected in micros:
            if should_stop():
                return None
            observed = []
            loss = batches[group].loss(model, indices, epoch=1, reuse_actions=True, hp_config=C1_REVISION,
                                       hp_observer=lambda step, result: observed.append((step, result)))
            if (len(observed) != 1 or observed[0][0] != 0 or observed[0][1].loss is not loss
                    or observed[0][1].revision != C1_REVISION or loss.ndim != 0 or loss.dtype != torch.float64):
                raise ValueError("The runtime probe requires one FP64 C1 action per FIT microbatch")
            weighted = loss * (len(indices) / count)
            weighted.backward()
            records.append((observed[0][1], weighted.detach(), selected))
        if end_event is not None:
            end_event.record(torch.cuda.current_stream(device))
            torch.cuda.synchronize(device)
        seconds = perf_counter() - started
        cuda_ms = start_event.elapsed_time(end_event) if start_event is not None else None

        # Inspect the exact C1 outputs after the elapsed interval.
        loss = math.fsum(weighted.item() for _, weighted, _ in records)
        norm = _norm(tuple(p.grad for p in parameters))
        ratios = [row for objective, _, selected in records for row in _ratios(objective, selected)]
        if (not math.isfinite(loss) or not math.isfinite(norm) or norm <= 0.
                or not any(row["eligible"] for row in ratios) or not math.isfinite(seconds) or seconds <= 0.):
            raise FloatingPointError("A runtime group has invalid loss, gradients, or timing")
        return dict(physical_count=count, eligible_count=sum(row["eligible"] for row in ratios),
                    seconds=seconds, samples_per_second=count / seconds, cuda_stream_interval_ms=cuda_ms,
                    loss=loss, unclipped_gradient_norm_fp64=norm, measurements=ratios, **_memory(device))
    finally:
        if is_cuda:
            torch.cuda.synchronize(device)
        model.zero_grad(set_to_none=True)


def _summarize(rows):
    if not rows:
        return None
    count = sum(r["physical_count"] for r in rows)
    seconds = math.fsum(r["seconds"] for r in rows)
    rates = [r["samples_per_second"] for r in rows]
    return dict(groups=len(rows), physical_count=count, group_wall_seconds=seconds,
                aggregate_samples_per_second=count / seconds,
                per_group_samples_per_second=dict(min=min(rates), median=median(rates), max=max(rates)))


def run_r2_runtime_benchmark(model, batches, bound_plan, bound_monitor, *,
                             group_indices, expected_plan_sha256, group_index_sha256,
                             initialization_tensor_sha256, should_stop=None, on_group=None):
    """Call after the CLI has verified the pinned index bytes and whole group hashes."""
    for pin, name in ((expected_plan_sha256, "FIT plan"), (group_index_sha256, "FIT index"),
                      (initialization_tensor_sha256, "Cold initialization"), (bound_plan.schedule_sha256, "Schedule"),
                      (bound_monitor.document.monitor_sha256, "Monitor separation")):
        _require_sha(pin, name)
    if (group_index_sha256 != SOURCE_INDEX_SHA256
            or not expected_plan_sha256 == bound_plan.plan_sha256 == bound_monitor.plan_sha256):
        raise ValueError("The runtime probe must use the declared R2 FIT source, with the original monitor separation")
    threads = {name: os.environ.get(name) for name in THREAD_VARIABLES}
    if set(threads.values()) != {"1"} or torch.get_num_threads() != 1:
        raise ValueError("The runtime probe requires publisher-compatible CPU thread limits")
    if any(callback is not None and not callable(callback) for callback in (should_stop, on_group)):
        raise ValueError("Runtime benchmark callbacks must be callable")

    stop = should_stop if should_stop is not None else lambda: False
    selected = _runtime_selection(batches, bound_plan, bound_monitor, tuple(group_indices))
    sequence = [[index, operator, micros, ("operator_first_touch", "immediate_repeat")]
                for index, micros, operator, _ in selected]
    sequence_sha = _digest_object(sequence)
    parameters = tuple(model.parameters())
    if not parameters or any(not p.requires_grad or p.grad is not None for p in parameters):
        raise ValueError("The runtime probe requires the intact cold model with no transient gradients")
    device = parameters[0].device
    if device.type not in ("cpu", "cuda") or any(p.device != device for p in parameters):
        raise ValueError("The runtime probe requires one CPU or CUDA device")
    device_alias = torch.device("cuda") if device.type == "cuda" and device.index == torch.cuda.current_device() else device
    if any(batches[g].device not in (device, device_alias) for _, micros, _, _ in selected for g, _, _ in micros):
        raise ValueError("The model and native FIT batches must use the same device")
    if _digest_model(model) != initialization_tensor_sha256:
        raise ValueError("The runtime model differs from its pinned cold initialization")

    rows = []
    identity = None
    module_modes = tuple((module, module.training) for module in model.modules())
    start_memory = _memory(device)
    try:
        model.eval()  # Match read-only C1 gradient calibration.
        with production_gradient_route(model) as route:
            identity = route["identity"]
            for index, micros, operator, closure in selected:
                if stop():
                    break
                first = _observe_group(model, batches, parameters, micros, device, stop)
                if first is None or stop():
                    break
                repeated = _observe_group(model, batches, parameters, micros, device, stop)
                if repeated is None:
                    break
                record = dict(plan_group_index=index, operator_id=operator,
                              max_certified_stage_closure_relative=closure,
                              operator_first_touch=first, immediate_repeat=repeated)
                rows.append(record)
                if on_group is not None:
                    on_group(record)
    finally:
        for module, training in module_modes:
            module.training = training
        if _digest_model(model) != initialization_tensor_sha256:
            raise ValueError("Runtime benchmark mutated the pinned model tensors")
        if any(p.grad is not None for p in parameters):
            raise ValueError("Runtime benchmark left transient gradients attached")

    return dict(
        schema=SCHEMA, status="PASS_RUNTIME_PROBE" if len(rows) == len(selected) else "PARTIAL_INTERRUPTED",
        device=str(device), device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        optimizer_updates=0, developmental_presentations=0, term_vjp_calls=0,
        source_index_sha256=group_index_sha256, fit_plan_sha256=expected_plan_sha256,
        schedule_sha256=bound_plan.schedule_sha256, monitor_sha256=bound_monitor.document.monitor_sha256,
        initialization_tensor_sha256=initialization_tensor_sha256, init_tensors_unchanged=True,
        declared_group_indices=list(FIT_GROUPS), measurement_sequence_sha256=sequence_sha,
        thread_environment=threads, torch_threads=torch.get_num_threads(), torch_version=str(torch.__version__),
        objective=C1_REVISION, cold_definition="first touch per distinct operator with prior process cache state",
        warm_definition="immediate replay without an optimizer update",
        gradient_route=identity,
        timing_scope=("group wall including workset, data preparation, ingress, forward and the qualified "
                      "production gradient route backward"),
        extra_phase_timing={"cuda_stream_interval": "event interval can include idle enqueue gaps",
                            "exclusive_host_load_h2d_compute": "NOT_RUN"},
        memory_before=start_memory, memory_after=_memory(device),
        operator_first_touch=_summarize([row["operator_first_touch"] for row in rows]),
        immediate_repeat=_summarize([row["immediate_repeat"] for row in rows]), groups=rows,
    )
