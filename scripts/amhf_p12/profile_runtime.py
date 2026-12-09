"""Profile resident AMHF on matched full native batches and frozen weights."""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import replace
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
from train_residual_pse import EXECUTION_POLICIES, FULL_DEV_POLICY, build_groups, evaluate_full_development, load_training_library
from scripts.amhf_p12.sampling import load_teacher_admission
from scripts.amhf_p12.selection import adjudicate
from scripts.amhf_p12.sparse_train import _mode_scales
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


def module_gradients(model):
    groups = {}
    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            groups.setdefault(name.split(".", 1)[0], []).append(parameter.grad.detach().reshape(-1).cpu().double())
    return {name: torch.cat(parts) for name, parts in groups.items()}


def compare_gradients(value, reference):
    reference_norm = torch.linalg.vector_norm(reference)
    if not reference_norm:
        return {"relative_l2": None, "cosine": None}
    return {"relative_l2": float(torch.linalg.vector_norm(value - reference) / reference_norm),
            "cosine": float(torch.nn.functional.cosine_similarity(value, reference, dim=0))}


class FixedCarrierNeuralStep(torch.nn.Module):
    """Capture only the device graph and its backward. Original-force loss stays eager."""

    def __init__(self, model, carrier, prepared, precision, fast_graph):
        super().__init__()
        self.model, self.carrier, self.prepared = model, carrier, prepared
        self.precision, self.fast_graph = precision, fast_graph

    def forward(self, effort, amplitude, temporal, *fields):
        packed = replace(self.prepared, effort=effort, residual_amplitude=amplitude,
                         temporal=temporal, fields=fields)
        return self.model(self.carrier, packed, separate_overlap=True,
                          neural_precision=self.precision, fast_graph=self.fast_graph)


def neural_graph_readback(batch, model, ids, route):
    carrier, packed, target, _, base, residual, physics = batch.prepare(model, ids, epoch=1)
    if packed.temporal is None or packed.residual_amplitude is None:
        raise ValueError("Graph profiling requires the full native signed carrier")
    precision = "bf16-static" if "bf16-static" in route else "fp32"
    module = FixedCarrierNeuralStep(model, carrier, packed, precision, route.endswith("-hp"))
    inputs = tuple(value.contiguous() for value in (packed.effort, packed.residual_amplitude,
                                                   packed.temporal, *packed.fields))

    def step(forward, rows):
        model.zero_grad(set_to_none=True)
        fine, coarse = forward(*rows)
        direction = physics.correction(fine + coarse)
        loss = physics.loss(direction, residual, target - base)
        loss.backward()
        return loss

    step(module, inputs)
    reference = gradient(model)
    graph_module = FixedCarrierNeuralStep(model, carrier, packed, precision, route.endswith("-hp"))
    capture = torch.cuda.make_graphed_callables(graph_module, inputs, num_warmup_iters=3)
    normal = float(step(capture, inputs).detach())
    comparison = compare_gradients(gradient(model), reference)
    reversed_input = (-inputs[0], *inputs[1:])
    direct_reversed = float(step(module, reversed_input).detach())
    graph_reversed = float(step(capture, reversed_input).detach())
    if (not np.isfinite(normal) or not np.isclose(direct_reversed, graph_reversed, rtol=2e-5, atol=1e-12)
            or comparison["relative_l2"] is None or comparison["relative_l2"] > 5e-3):
        raise ArithmeticError("Fixed carrier graph did not preserve the eager numerical result")
    timings = {}
    for label, runner in (("eager", module), ("captured", capture)):
        torch.cuda.synchronize()
        start = perf_counter()
        for _ in range(4):
            step(runner, inputs)
        torch.cuda.synchronize()
        timings[label] = (perf_counter() - start) / 4.
    return dict(status="MEASURED", forward_backward_gradient=comparison,
                reversed_eager=direct_reversed, reversed_captured=graph_reversed,
                seconds_per_neural_and_original_loss=timings,
                scope="fixed carrier neural forward/backward, eager original FP64 mechanical loss")


@contextmanager
def phase(name, annotate):
    with torch.profiler.record_function(name), (torch.cuda.nvtx.range(name) if annotate else nullcontext()):
        yield



def native_profile_model(args, data, checkpoint):
    device = torch.device("cuda")
    if args.native_library or args.native_library_sha256:
        load_training_library(args.native_library, args.native_library_sha256, device)
    model = UnifiedPhysicsPSE(**data["model"]).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    args.execution_policy = "resident-fp32-hp"
    args.selection_policy = FULL_DEV_POLICY
    args.partition_size = 48
    args.cache_bytes = 3_800_000_000
    return model, device


def compare_development(args, data, original, report):
    if (args.compare_checkpoint_sha256 is None
            or sha(args.compare_development) != args.compare_checkpoint_sha256):
        raise ValueError("The second development checkpoint must have its exact SHA-256")
    if not 1 <= args.development_batch_size <= 8:
        raise ValueError("Unsupported full-development batch size")
    model, device = native_profile_model(args, data, original)
    development = build_groups(data, model, device, ("dev",), args=args)["dev"]
    if len(development) != 1 or development[0].scope["carrier"] != "B08" or development[0].n != 32:
        raise ValueError("P12 selection requires exactly the frozen 32 B08 development tasks")
    candidate = torch.load(args.compare_development, weights_only=True, map_location="cpu")
    if original["signature"] != candidate["signature"] or original["schema"] != candidate["schema"]:
        raise ValueError("Development comparison requires identical model structure")
    # Keep one physical operator, deterministic anchor, precision policy and cache.
    rows = []
    for path, state in ((args.checkpoint, original), (args.compare_development, candidate)):
        model.load_state_dict(state["model"], strict=True)
        started = perf_counter()
        snapshot = evaluate_full_development(development, model, args.development_batch_size)
        rows.append(dict(file=path.name, sha256=sha(path), seconds=perf_counter()-started,
                         training_step=state.get("cursor", {}).get("completed_steps"),
                         development=snapshot))
    decision = adjudicate(rows[1]["development"], rows[0]["development"], 1.)
    report.update(status="FINISHED", mode="MATCHED_B08_FULL_DEVELOPMENT",
                  population="B08 development, all 32 tasks", precision=args.execution_policy,
                  batch_size=args.development_batch_size, candidates=rows, decision=decision,
                  selected_sha256=rows[int(decision["improved"])]["sha256"])


def trace_development_repeat(args, data, original, report):
    from scripts.amhf_p12.hp_checkpoint import matches_selected_checkpoint
    if args.trace_b08_upstream:
        from scripts.amhf_p12.trace_b08_upstream import diagnose_upstream as diagnose
    else:
        from scripts.amhf_p12.trace_b08_repeat import diagnose_repeat as diagnose

    if not matches_selected_checkpoint(args.checkpoint_sha256):
        raise ValueError("The B08 repeat diagnostic requires the exact frozen selected checkpoint")
    model, device = native_profile_model(args, data, original)
    development = build_groups(data, model, device, ("dev",), args=args)["dev"]
    if len(development) != 1:
        raise ValueError("The B08 repeat diagnostic requires one frozen carrier")
    mode = "B08_FIXED_BATCH_UPSTREAM_TRACE" if args.trace_b08_upstream else "B08_FIXED_BATCH_REPEAT_TRACE"
    report.update(mode=mode, status="FINISHED", diagnostic=diagnose(development[0], model))


def select_matched_rows(selected, allowed, width):
    parent_count, eligible = allowed
    family = selected.family
    stages = family.record["solver_stages"]
    if family.record["parent_tasks"] != parent_count or not 1 <= width <= min(len(stages), len(eligible)):
        raise ValueError("Matched profile requires an admitted typed train carrier and supported batch size")
    # Test the protected route and a nontrivial intermediate residual at width=2.
    preferred = ("protected", 4, "local", 12, "global", 24, 0, 48)
    parents = np.asarray(sorted(eligible))[np.linspace(0, len(eligible)-1, width+2, dtype=int)[1:-1]]
    ids = [parent_count+int(parent)*len(stages)+stages.index(stage)
           for parent, stage in zip(parents, preferred[:width], strict=True)]
    return torch.tensor(ids)


@torch.no_grad()
def frozen_objective_inputs(selected, model, ids, host_rows, unroll_steps):
    """Freeze model directions once on the reference rollout for both FP64 arms."""
    carrier, packed, target, rhs, base, residual, physics, *staged = selected.prepare(
        model, ids, epoch=1, host_rows=host_rows, retain_staged_frames=bool(unroll_steps))
    inputs = []
    for step in range(unroll_steps + 1):
        fine, coarse = selected._decoded_modes(model, carrier, packed, physics)
        inputs.append((fine, coarse, residual, target - base))
        if step < unroll_steps:
            scales = _mode_scales(physics, residual, fine, coarse, packed=True)
            trial = fine * scales[:, 0, None] + coarse * scales[:, 1, None]
            base = base + trial
            residual = rhs - physics.operator(base)
            packed = carrier.pack_device(staged[0], residual)
    return physics, inputs


def fixed_objective_step(physics, inputs, reuse):
    fine, coarse, residual, target = (value.detach().clone() for value in inputs)
    fine.requires_grad_()
    coarse.requires_grad_()
    if reuse:
        loss, guarded = physics.protected_pair(fine, coarse, residual, target)
    else:
        scales = _mode_scales(physics, residual, fine, coarse, packed=True)
        guarded = fine * scales[:, 0, None] + coarse * scales[:, 1, None]
        loss = physics.paired_loss(fine + coarse, guarded, residual, target)
    derivatives = torch.autograd.grad(loss, (fine, coarse))
    return loss.detach(), guarded.detach(), derivatives


def l2_delta(candidate, reference):
    delta = torch.linalg.vector_norm(candidate-reference)
    scale = torch.linalg.vector_norm(reference)
    return float(delta/scale.clamp_min(torch.finfo(reference.dtype).tiny))


def check_frozen_objective(physics, inputs):
    results = []
    for step, stage in enumerate(inputs):
        baseline = fixed_objective_step(physics, stage, False)
        optimized = fixed_objective_step(physics, stage, True)
        if not all(torch.isfinite(value).all() for loss, guarded, grad in (baseline, optimized)
                   for value in (loss, guarded, *grad)):
            raise ArithmeticError("The fixed original-force comparison produced a nonfinite value")
        reference_loss, reference_guarded, reference_grad = baseline
        loss, guarded, grad = optimized
        results.append(dict(step=step, reference_loss=float(reference_loss), optimized_loss=float(loss),
                            loss_relative=l2_delta(loss, reference_loss),
                            guarded_relative_l2=l2_delta(guarded, reference_guarded),
                            gradient_relative_l2=[l2_delta(new, old)
                                                 for new, old in zip(grad, reference_grad, strict=True)]))
    # Both arms have identical FP64 input vectors. This guard is deliberately
    # tighter than the whole-network test, where FP32 accumulation order matters.
    tolerance = 1e-8
    passed = all(max(row["loss_relative"], row["guarded_relative_l2"], *row["gradient_relative_l2"]) <= tolerance
                 for row in results)
    return dict(status="PASS" if passed else "HOLD", relative_tolerance=tolerance, stages=results)


def profile_matched_reuse(args, data, original, report, output):
    if (not args.teacher_admission or not args.teacher_admission_sha256
            or args.matched_unroll_steps not in (0, 1, 2) or args.repeats < 1):
        raise ValueError("Matched reuse profiling requires a pinned strict teacher ledger and bounded rollout")
    model, device = native_profile_model(args, data, original)
    model.train()
    admissions = load_teacher_admission(args.teacher_admission, args.teacher_admission_sha256, args.bank_sha256)
    groups = build_groups(data, model, device, ("train",), args=args)["train"]
    report.update(mode="MATCHED_ORIGINAL_OPERATOR_REUSE", precision=args.execution_policy,
                  teacher_admission=args.teacher_admission_sha256, unroll_steps=args.matched_unroll_steps)
    for carrier in args.operators:
        label, _, dt = carrier.partition("@")
        selected = next((batch for batch in groups if batch.scope["carrier"] == label
                         and (not dt or batch.family.dt_s == int(dt))), None)
        if selected is None:
            raise ValueError(f"No qualified training carrier {carrier}")
        key = label, selected.family.dt_s, selected.scope["operator_sha256"]
        ids = select_matched_rows(selected, admissions[key], args.matched_batch_size)
        t0 = perf_counter()
        host_rows = selected.host_rows(ids.tolist())
        host_read_s = perf_counter()-t0
        loads, teachers = host_rows
        # Independently reapply original FP64 CSR to the fixed teacher in both arms.
        residual = (selected.family.matrix @ teachers.T).T-loads
        normed = np.linalg.norm(residual, axis=1)/np.linalg.norm(loads, axis=1)
        if not np.all(np.isfinite(normed)) or np.any(normed >= 1e-10):
            raise ArithmeticError("A matched profile teacher violated the frozen original CSR admission")

        def trial(reuse):
            route = "reused_actions" if reuse else "baseline_actions"
            model.zero_grad(set_to_none=True)
            with phase(f"AMHF.SpMM.{route}.forward_loss", args.nvtx):
                loss = selected.loss(model, ids, epoch=1, host_rows=host_rows,
                                     unroll_steps=args.matched_unroll_steps, reuse_actions=reuse)
            with phase(f"AMHF.SpMM.{route}.backward", args.nvtx):
                loss.backward()
            return loss

        # Do not let initializer or device-cache warmup affect the matched timings.
        diagnostics = {False: [], True: []}
        for reuse in (False, True, False, True):
            loss = float(trial(reuse).detach())
            named = module_gradients(model)
            vector = gradient(model)
            if not np.isfinite(loss) or not torch.isfinite(vector).all() or torch.linalg.vector_norm(vector) <= 0.:
                raise ArithmeticError("The matched route produced a nonfinite or zero gradient")
            diagnostics[reuse].append((loss, vector, named))
        base, accelerated = diagnostics[False][0], diagnostics[True][0]
        if set(base[2]) != set(accelerated[2]) or base[1].numel() != accelerated[1].numel():
            raise ArithmeticError("Matched routes reached different trainable parameter groups")
        loss_relative = abs(accelerated[0]-base[0])/max(abs(base[0]), np.finfo(float).tiny)
        comparison = compare_gradients(accelerated[1], base[1])
        case = dict(family=label, dt_s=selected.family.dt_s, matrix_digest=key[2],
                    dofs=selected.scope["dofs"], nnz=selected.scope["nnz"], indices=ids.tolist(),
                    stages=[selected.family.sample_solver_stage(i) for i in ids.tolist()],
                    parents=[selected.family.sample_parent_index(i) for i in ids.tolist()],
                    original_teacher_relative_residual=normed.tolist(), common_host_read_s=host_read_s,
                    loss={str(key): [value[0] for value in runs] for key, runs in diagnostics.items()},
                    loss_relative=loss_relative,
                    gradient_parity=comparison, parameter_groups={
                        name: compare_gradients(value, base[2][name]) for name, value in accelerated[2].items()})
        for reuse, arm in ((False, "reference"), (True, "reuse")):
            first, second = diagnostics[reuse]
            case[f"{arm}_repeat_noise"] = dict(
                loss_relative=abs(second[0]-first[0])/max(abs(first[0]), np.finfo(float).tiny),
                gradient_parity=compare_gradients(second[1], first[1]))
        physics, objective_inputs = frozen_objective_inputs(selected, model, ids, host_rows, args.matched_unroll_steps)
        case["fixed_objective_parity"] = check_frozen_objective(physics, objective_inputs)
        report["cases"].append(case)
        case["parity"] = ("PASS" if loss_relative <= 2e-5 and comparison["relative_l2"] <= 5e-3 else "HOLD")
        if case["fixed_objective_parity"]["status"] != "PASS" or (
                case["parity"] != "PASS" and not args.capture_fixed_objective):
            report["status"] = "HOLD"
            put(output, report)
            raise ArithmeticError(f"Original operator reuse parity failed on {carrier}")

        timed = {False: [], True: []}
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        for repeat in range(args.repeats):
            for reuse in ((False, True) if repeat % 2 == 0 else (True, False)):
                begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                started = perf_counter()
                begin.record()
                trial(reuse)
                end.record()
                end.synchronize()
                timed[reuse].append(dict(wall_s=perf_counter()-started, cuda_stream_s=begin.elapsed_time(end)/1000))
        case.update(timing_by_arm={label: dict(runs=timed[reuse],
                          median_wall_s=median(row["wall_s"] for row in timed[reuse]),
                          median_cuda_stream_s=median(row["cuda_stream_s"] for row in timed[reuse]))
                      for label, reuse in (("reference", False), ("reuse", True))},
                    scope="host teacher input cached, actual stage preparation, transfer, forward/loss, backward; no optimizer",
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved())
        if args.capture_step:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            try:
                capture = {"both": (False, True), "reference": (False,), "reuse": (True,)}[args.capture_reuse_arm]
                for reuse in capture:
                    if args.capture_fixed_objective:
                        label = "reuse" if reuse else "reference"
                        with phase(f"AMHF.SpMM.fixed_objective.{label}", args.nvtx):
                            for inputs in objective_inputs:
                                fixed_objective_step(physics, inputs, reuse)
                    else:
                        trial(reuse)
                torch.cuda.synchronize()
                case["capture_scope"] = ("isomorphic FP64 objective forward and backward"
                                         if args.capture_fixed_objective else "full train loss and backward")
            finally:
                torch.cuda.cudart().cudaProfilerStop()
        put(output, report)
        print(json.dumps(case, allow_nan=False), flush=True)
    report["status"] = ("FINISHED" if all(case["parity"] == "PASS" for case in report["cases"])
                        else "FIXED_OBJECTIVE_CAPTURED_WITH_END_TO_END_HOLD")


@contextmanager
def b08_graph_action(args, report):
    if not args.b08_fixed_graph_spmm:
        yield
        return
    from unittest.mock import patch

    from scripts.amhf_p12.hp_fixed_graph_action import FixedGraphAction
    from vkm_world.representations.world0 import structured_pse

    action = FixedGraphAction()
    with patch.object(structured_pse, "_graph_spmm", new=action):
        yield
    report["neural_sparse_action"] = dict(recipe="FP32_CANONICAL_ROW_PAIRWISE", product_limit=action.product_limit,
                                          operators=action.summary())


def profile(args):
    if os.getenv("P12_CUDA_LEASE") != "ACTIVE":
        raise RuntimeError("The AMHF profiling run requires its bound GPU lease")
    if sha(args.bank) != args.bank_sha256 or sha(args.checkpoint) != args.checkpoint_sha256:
        raise ValueError("The profile is tied to exact bank and starting weights")
    torch.set_num_threads(2)
    if args.deterministic_profile:
        if os.getenv("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
            raise ValueError("Set CUBLAS_WORKSPACE_CONFIG before starting the leased child")
        torch.use_deterministic_algorithms(True)
    if args.capture_fixed_objective and not (args.capture_step and args.matched_reuse):
        raise ValueError("Fixed FP64 objective capture requires matched reuse and an active capture step")
    if args.b08_fixed_graph_spmm:
        same_checkpoint = (args.compare_development and args.development_batch_size == 2 and
                           args.compare_checkpoint_sha256 == args.checkpoint_sha256)
        if not args.deterministic_profile or not (args.trace_b08_repeat or same_checkpoint):
            raise ValueError("The fixed graph action is limited to deterministic B08 repeat controls")
        from scripts.amhf_p12.hp_checkpoint import matches_selected_checkpoint

        if not matches_selected_checkpoint(args.checkpoint_sha256):
            raise ValueError("The fixed graph action requires the exact frozen selected checkpoint")
    if args.trace_b08_upstream and not args.trace_b08_repeat:
        raise ValueError("The upstream trace requires --trace-b08-repeat")
    if (args.trace_b08_repeat or args.b08_fixed_graph_spmm) and (args.trace_b08_plan_sha256 is None or
                                  sha(args.plan) != args.trace_b08_plan_sha256):
        raise ValueError("The B08 repeat diagnostic requires the exact development plan SHA-256")
    if args.compare_development or args.matched_reuse or args.trace_b08_repeat:
        data = json.loads(args.plan.read_bytes())
        original = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
        args.output.mkdir(parents=True, exist_ok=False)
        output = args.output / "PROFILE.json"
        report = dict(status="RUNNING", torch=str(torch.__version__), cuda=torch.version.cuda,
                      device_capability=list(torch.cuda.get_device_capability()),
                      plan_sha256=sha(args.plan), operator_bank=args.bank_sha256,
                      native_library_sha256=args.native_library_sha256,
                      checkpoint=args.checkpoint_sha256, deterministic=args.deterministic_profile, cases=[])
        put(output, report)
        with b08_graph_action(args, report):
            if args.compare_development:
                compare_development(args, data, original, report)
            elif args.trace_b08_repeat:
                trace_development_repeat(args, data, original, report)
            else:
                profile_matched_reuse(args, data, original, report, output)
        put(output, report)
        return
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
            def trial(update=False, diagnostics=False, *, preload=None, device_rows=None):
                optimizer.zero_grad(set_to_none=True)
                with phase("AMHF.forward_and_objective", args.nvtx):
                    loss = selected.loss(model, ids, epoch=1, host_rows=preload, device_rows=device_rows)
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
            key = family, tuple(ids.tolist())
            reference = references.get(key)
            if route == "reference" or reference is None and route == "resident-fp32":
                references[key] = (loss, grad, route, module_gradients(model))
            elif reference is not None:
                blocks = module_gradients(model)
                parity = compare_gradients(grad, reference[1])
                cases["same_input_parity"] = dict(reference=reference[2],
                    loss_relative=abs(loss-reference[0])/max(abs(reference[0]), np.finfo(float).tiny),
                    gradient_relative_l2=parity["relative_l2"], gradient_cosine=parity["cosine"],
                    parameter_groups={name: compare_gradients(value, reference[3][name])
                                      for name, value in blocks.items()})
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
                    if args.pipeline_capture:
                        from scripts.amhf_p12.sparse_train import NativeBatchPipeline

                        pipe = NativeBatchPipeline(device)
                        try:
                            queued = pipe.submit(selected, ids.tolist(), epoch=1)
                            for step in range(4):
                                current, queued = queued, (pipe.submit(selected, ids.tolist(), epoch=1)
                                                           if step < 3 else None)
                                with phase("AMHF.prefetched_iteration", args.nvtx), pipe.consume(current) as rows:
                                    trial(update=True, device_rows=rows)
                            cases["capture_ingress"] = dict(steps=4, transfer_bytes=pipe.transferred_bytes,
                                                            device_slot_reuses=pipe.reused_device_slots)
                        finally:
                            pipe.close()
                    else:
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
            if args.neural_graph:
                try:
                    cases["neural_cuda_graph"] = neural_graph_readback(selected, model, ids, route)
                except (ArithmeticError, RuntimeError, ValueError) as error:
                    cases["neural_cuda_graph"] = {"status": "HOLD", "reason": str(error)}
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
    cli.add_argument("--pipeline-capture", action="store_true", help="Trace four prefetched iterations in capture range")
    cli.add_argument("--neural-graph", action="store_true", help="Check fixed-carrier neural forward/backward capture")
    cli.add_argument("--arms", nargs="+", default=["reference:1","resident-fp32:1","resident-fp32:2",
                                                    "resident-fp32:4","resident-fp32:8","resident-bf16:1"])
    cli.add_argument("--trace", action="store_true")
    cli.add_argument("--native-library", type=Path)
    cli.add_argument("--native-library-sha256")
    cli.add_argument("--kernel-tests", action="store_true")
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--matched-reuse", action="store_true", help="Compare the original and reused FP64 actions")
    modes.add_argument("--compare-development", type=Path, help="Compare exact candidate weights on all 32 B08 tasks")
    modes.add_argument("--trace-b08-repeat", action="store_true", help="Trace frozen B08 development rows 24 and 25")
    cli.add_argument("--trace-b08-plan-sha256")
    cli.add_argument("--b08-fixed-graph-spmm", action="store_true",
                     help="Use fixed FP32 sparse neural row sums only for exact frozen B08 repeat controls")
    cli.add_argument("--trace-b08-upstream", action="store_true", help="Trace stages feeding the first B08 reduction")
    cli.add_argument("--compare-checkpoint-sha256")
    cli.add_argument("--development-batch-size", type=int, default=2)
    cli.add_argument("--teacher-admission", type=Path)
    cli.add_argument("--teacher-admission-sha256")
    cli.add_argument("--matched-batch-size", type=int, default=2)
    cli.add_argument("--matched-unroll-steps", type=int, default=1)
    cli.add_argument("--capture-fixed-objective", action="store_true",
                     help="Capture only the qualified FP64 objective with identical frozen vectors")
    cli.add_argument("--deterministic-profile", action="store_true",
                     help="Require deterministic PyTorch CUDA algorithms in this qualification process")
    cli.add_argument("--capture-reuse-arm", choices=("both", "reference", "reuse"), default="both")
    profile(cli.parse_args())
