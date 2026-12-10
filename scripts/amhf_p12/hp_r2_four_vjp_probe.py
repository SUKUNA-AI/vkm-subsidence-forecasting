"""Lease-only frozen CUDA diagnostic for four exact R2 FIT accumulation groups."""

from contextlib import contextmanager, nullcontext
from hashlib import sha256
import gc
import math
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import ModuleType
from unittest.mock import patch

import torch

from scripts.amhf_p12 import hp_r2_gradient_calibration as calibration
from scripts.amhf_p12.hp_gradient_preflight import PARAMETER_LIMIT, TERM_IDENTITY_LIMIT
from scripts.amhf_p12.hp_objective import C1_REVISION, _mean_nonnegative, c1_weights
from scripts.amhf_p12.hp_gradient_route import ROUTE as PRODUCTION_ROUTE, route_identity
from scripts.amhf_p12.hp_residuals import _digest_model


CASES = {316: "raw_tail", 990: "one_microbatch", 1221: "maximum_unclipped_norm", 1451: "worst_closure"}
REPEAT_WITNESS = 1451
PLAN = "f35b20037afaa215c691aa155a92e3f4f45c4a3fb5487457e239f7a6180e321d"
INDEX = "bfd8f012997ddd89f9e69ab4776aea8cb1756810b5fb0a348f477b0283caaac6"
MONITOR = "b7af1324a303706a7e493301f4c8a2565ddfe2fd499693df84081d8bf411f401"
MODEL = "06486d9b46edacd6c56da64ef5a1c3a91efc897d7400d52f714004113bab6f71"
ROUTE_REV = "16189fca485c878e8e7c074b9c9e4e20fbd9528e"


@contextmanager
def _candidate_code():
    original = {}
    imports = ("hp_parameter_vjp", "hp_parameter_vjp_probe")
    hashes = {}
    try:
        for basename in imports:
            path = f"scripts/amhf_p12/{basename}.py"
            source = subprocess.check_output(["git", "show", f"{ROUTE_REV}:{path}"])
            hashes[basename] = sha256(source).hexdigest()
            name = f"scripts.amhf_p12.{basename}"
            original[name] = sys.modules.get(name)
            module = ModuleType(name)
            sys.modules[name] = module
            exec(compile(source, f"{ROUTE_REV}:{path}", "exec"), module.__dict__)
        # The production route also imports the live files; they must be the pinned blobs.
        root = Path(__file__).resolve().parents[2]
        for basename, digest in hashes.items():
            if sha256((root / f"scripts/amhf_p12/{basename}.py").read_bytes()).hexdigest() != digest:
                raise ValueError(f"Live {basename} differs from the pinned route revision")
        yield module, hashes
    finally:
        for name, previous in original.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous


def _settings(device):
    settings = dict(matmul_precision=torch.get_float32_matmul_precision(),
                    autocast=torch.is_autocast_enabled(device.type),
                    deterministic_algorithms=torch.are_deterministic_algorithms_enabled())
    if device.type == "cuda":
        settings.update(gpu=torch.cuda.get_device_name(device),
                        cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                        cuda_matmul_fp32_precision=getattr(torch.backends.cuda.matmul, "fp32_precision", None),
                        cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
                        nvidia_tf32_override=os.environ.get("NVIDIA_TF32_OVERRIDE"),
                        torch_allow_tf32_override=os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"),
                        cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"))
    return settings


def _vector(rows, refs):
    return torch.cat(tuple(torch.zeros(ref.numel(), device=ref.device, dtype=torch.float64)
                           if row is None else row.detach().reshape(-1).double()
                           for row, ref in zip(rows, refs, strict=True)))


def _norm(vector):
    value = torch.linalg.vector_norm(vector).item()
    if not math.isfinite(value):
        raise FloatingPointError("Nonfinite frozen VJP norm")
    return value


def _relative(value, scale):
    return value / scale if scale else (0. if value == 0. else None)


def _sum_vectors(rows):
    return torch.stack(tuple(rows)).sum(0)


def _closure(direct, terms):
    scale = sum(_norm(term) for term in terms)
    absolute = _norm(direct - _sum_vectors(terms))
    return dict(relative=_relative(absolute, scale), absolute=absolute, term_norm_scale=scale)


def _roles(parameters, optimizer):
    offset = 0
    positions = {}
    for parameter in parameters:
        positions[id(parameter)] = (offset, offset + parameter.numel())
        offset += parameter.numel()
    roles = {}
    for group in optimizer.param_groups:
        role = group["r2_role"]
        roles.setdefault(role, []).extend(positions[id(p)] for p in group["params"])
    covered = sorted(interval for intervals in roles.values() for interval in intervals)
    if not covered or covered[0][0] != 0 or covered[-1][1] != offset or any(
        a[1] != b[0] for a, b in zip(covered[:-1], covered[1:], strict=True)
    ):
        raise ValueError("Frozen probe optimizer roles do not partition model parameters")
    return roles


def _projection(vector, intervals):
    return torch.cat(tuple(vector[a:b] for a, b in intervals))


def _micro(model, batch, indices, parameters, fraction, implementation):
    actions, observations = [], []
    runtime = sys.modules[batch.loss.__module__]
    if vars(runtime) is not batch.loss.__func__.__globals__:
        raise ValueError("The live native loss module does not own its imported runtime globals")
    objective_type = runtime.SparseObjective
    protect, solve = objective_type.protected_pair, runtime._scales_from_images

    def capture_action(physics, fine, coarse, *args, **kwargs):
        guards = []

        def capture_guard(rhs, images):
            coefficients = solve(rhs, images)
            guards.append(coefficients.detach())
            return coefficients

        with patch.object(runtime, "_scales_from_images", capture_guard):
            objective, guarded = protect(physics, fine, coarse, *args, **kwargs)
        actions.append(((fine, coarse), guards, objective, guarded.detach()))
        return objective, guarded

    with patch.object(objective_type, "protected_pair", capture_action):
        loss = batch.loss(model, indices, epoch=1, reuse_actions=True, hp_config=C1_REVISION,
                          hp_observer=lambda step, obj: observations.append((step, obj)))
    if len(actions) != 1 or len(observations) != 1:
        raise ValueError(f"{runtime.__name__}: expected one C1 action and observation, "
                         f"captured {len(actions)} and {len(observations)}")
    modes, guards, action_objective, guarded = actions[0]
    step, objective = observations[0]
    if (len(guards) != 1 or step != 0 or objective is not action_objective
            or objective.revision != C1_REVISION or loss is not objective.loss):
        raise ValueError("The probe requires the unchanged C1 one-action loss")
    if loss.dtype != torch.float64 or any(mode.dtype != torch.float64 for mode in modes):
        raise ValueError("The probe requires authoritative FP64 mechanics and modal gradients")
    components = {
        "loss": (loss,), "modes": tuple(modes), "guards": tuple(guards), "guarded": (guarded,),
        **{f"term:{name}": (value,) for name, value in objective.terms.items()},
        **{f"enabled:{name}": (value,) for name, value in objective.enabled.items()},
        "ratios": (objective.raw_stage.ratio, objective.guarded_stage.ratio,
                   objective.raw_parent.ratio, objective.guarded_parent.ratio,
                   objective.raw_absolute, objective.guarded_absolute),
    }
    signature = implementation._digest(tuple(value for group in components.values() for value in group))
    component_signatures = {name: implementation._digest(values) for name, values in components.items()}
    weighted = {name: weight * _mean_nonnegative(objective.terms[name])
                for name, weight in c1_weights().items() if bool(objective.enabled[name].any())}
    weighted_values = [value.detach().item() for value in weighted.values()]
    identity = _relative(abs(loss.detach().item() - sum(weighted_values)), sum(map(abs, weighted_values)))
    inputs = (*modes, *parameters)
    rows = {name: torch.autograd.grad(term * fraction, inputs, allow_unused=True, retain_graph=True)
            for name, term in weighted.items() if term.requires_grad}
    if not rows:
        raise ValueError("The frozen microbatch produced no eligible C1 term gradients")
    scalar = loss * fraction
    direct = torch.autograd.grad(scalar, inputs, retain_graph=True, allow_unused=True)
    # This is the unchanged trainer accumulation, audited against separate
    # per-microbatch total VJPs and weighted term VJPs.
    scalar.backward()
    term_vectors = {name: _vector(values[2:], parameters) for name, values in rows.items()}
    modal = {name: _closure(_vector((direct[i],), (modes[i],)),
                            tuple(_vector((values[i],), (modes[i],)) for values in rows.values()))
             for i, name in enumerate(("fine", "coarse"))}
    return dict(forward_sha256=signature, forward_components_sha256=component_signatures,
                identity=identity, modal_closure=modal, runtime_module=runtime.__name__,
                guarded_coefficients=guards[0].tolist()), _vector(direct[2:], parameters), term_vectors


def _group(model, batches, micros, optimizer, parameters, roles, implementation, stop):
    count = sum(len(indices) for _, indices, _ in micros)
    records, direct_micro, term_groups = [], [], {}
    for parameter in parameters:
        parameter.grad = None
    if count <= 0:
        raise ValueError("The fixed group is empty")
    for group, indices, _ in micros:
        if stop():
            return None
        row, direct, terms = _micro(model, batches[group], indices, parameters, len(indices) / count, implementation)
        records.append(dict(row, physical_count=len(indices),
                            parameter_closure=_closure(direct, tuple(terms.values()))))
        direct_micro.append(direct)
        for name, term in terms.items():
            term_groups.setdefault(name, []).append(term)
    actual = _vector(tuple(p.grad for p in parameters), parameters)
    recomposed = {name: _sum_vectors(rows) for name, rows in term_groups.items()}
    micro_sum = _sum_vectors(direct_micro)

    def diagnostics(ordinary, separated, terms):
        total = _closure(ordinary, terms)
        graph_error = _norm(separated - _sum_vectors(terms))
        accumulation_error = _norm(ordinary - separated)
        scale = total["term_norm_scale"]
        return dict(total, graph_absolute=graph_error, graph_relative=_relative(graph_error, scale),
                    accumulation_absolute=accumulation_error,
                    accumulation_relative=_relative(accumulation_error, scale))

    role_diagnostics = {role: diagnostics(_projection(actual, span), _projection(micro_sum, span),
                        tuple(_projection(term, span) for term in recomposed.values()))
                        for role, span in roles.items()}
    overall = diagnostics(actual, micro_sum, tuple(recomposed.values()))
    norm = calibration.measure_accumulated_gradient_norm(optimizer)
    return dict(micros=records, physical_count=count, parameter_closure=overall,
                group_closure=role_diagnostics, unclipped_gradient_norm_fp64=norm), actual


REPEAT = "#repeat"
STAGE_ROWS = 16384


@contextmanager
def _stage_capture(model, store):
    """Keep a fixed row sample of each module output (last call) for the odd/even stage audit."""
    modules = [(name, module) for name, module in model.named_children() if name != "fields"]
    network = getattr(model, "network", None)
    if network is not None:
        modules += [(f"network.{name}", module) for name, module in network.named_children()]
    hooks = []

    def hook(name):
        def capture(module, args, output):
            value = output if torch.is_tensor(output) else next((x for x in output if torch.is_tensor(x)), None)
            if value is None or value.dim() == 0 or value.shape[0] % 2 or not value.is_floating_point():
                return
            half = value.shape[0] // 2
            rows = torch.arange(0, half, max(1, half // STAGE_ROWS), device=value.device)
            pos, neg = value.detach()[:half][rows], value.detach()[half:][rows]
            store.setdefault("order", []).append(name) if name not in store else None
            store[name] = (pos.double().cpu(), neg.double().cpu())
        return capture

    try:
        for name, module in modules:
            hooks.append(module.register_forward_hook(hook(name)))
        yield store
    finally:
        for handle in hooks:
            handle.remove()


def _stage_table(captures, reference_route):
    reference = captures.get(reference_route, {})
    table = []
    for name in reference.get("order", ()):
        pos, neg = reference[name]
        odd_ref, even_ref = (pos - neg) * .5, (pos + neg) * .5
        odd_norm = odd_ref.norm().item()
        row = dict(stage=name, even_to_odd=even_ref.norm().item() / odd_norm if odd_norm else None)
        for route, store in captures.items():
            if route == reference_route or name not in store or store[name][0].shape != pos.shape:
                continue
            p, n = store[name]
            row[f"odd_error:{route}"] = ((p - n) * .5 - odd_ref).norm().item() / odd_norm if odd_norm else None
        table.append(row)
    return table


def _compare(reference, candidate):
    scale = _norm(reference)
    difference = _norm(candidate - reference)
    both_active = (reference != 0) & (candidate != 0)
    sign_conflicts = (both_active & (reference.sign() != candidate.sign())).sum().item()
    return dict(relative_to_native=_relative(difference, scale), absolute=difference,
                both_nonzero=both_active.sum().item(), sign_conflicts=sign_conflicts,
                changed_zero_status=((reference == 0) != (candidate == 0)).sum().item())


def run_four_vjp_probe(model, batches, bound_plan, bound_monitor, optimizer, *, group_indices,
                       expected_plan_sha256, group_index_sha256, initialization_tensor_sha256,
                       term_probe_groups=None, should_stop=None, on_group=None,
                       max_cpu_snapshot_bytes=None):
    """Drop-in read-only replacement in the leased calibration branch only."""
    named = tuple((name, p) for name, p in model.named_parameters() if p.requires_grad)
    parameters = tuple(p for _, p in named)
    if not parameters or len({p.device for p in parameters}) != 1:
        raise ValueError("This frozen probe expects one model device")
    device = parameters[0].device
    if device.type != "cuda" or os.environ.get("P12_CUDA_LEASE") != "ACTIVE":
        raise ValueError("The real four-group diagnostic requires the active CUDA lease")
    pins = (expected_plan_sha256, bound_plan.plan_sha256, bound_monitor.plan_sha256,
            group_index_sha256, bound_monitor.document.monitor_sha256, initialization_tensor_sha256)
    if pins != (PLAN, PLAN, PLAN, INDEX, MONITOR, MODEL):
        raise ValueError("The diagnostic must use the exact audited FIT plan, group index and cold model")
    indices = tuple(group_indices)
    if len(CASES) != 4 or REPEAT_WITNESS not in CASES:
        raise ValueError("The four-group probe requires a pinned repeat witness")
    if (len(indices) != 64 or tuple(sorted(set(indices))) != indices
            or any(type(i) is not int or not 0 <= i < len(bound_plan.order) for i in indices) or not CASES.keys() <= set(indices)):
        raise ValueError("The known 64-group pin must include the exact four frozen probes")
    model_digest = _digest_model(model)
    if (model_digest != MODEL or not isinstance(optimizer, torch.optim.AdamW) or optimizer.state
            or any(p.grad is not None for p in model.parameters())):
        raise ValueError("Expected cold weights and a fresh AdamW without gradients")
    roles = _roles(parameters, optimizer)
    full_order = tuple(bound_plan.order[i] for i in indices)
    scoped, _ = calibration._fit_rows(batches, full_order, bound_monitor)
    groups = {i: scoped[indices.index(i)] for i in CASES}
    original_modes = [(m, m.training) for m in model.modules()]
    stop = should_stop if should_stop is not None else lambda: False
    config = _settings(device)
    started = perf_counter()
    rows = []
    interrupted = False
    try:
        model.eval()
        with torch.enable_grad(), _candidate_code() as (implementation, hashes):
            for index, micros in groups.items():
                results = {}
                native = None
                # The production route is the full FP64 neural route; it is its own FP64 reference.
                reference_route = (PRODUCTION_ROUTE if PRODUCTION_ROUTE == implementation.FP64_FULL_ROUTE
                                   else implementation.FP64_REFERENCE_ROUTE)
                routes = ["native", "decoder", "linear-layernorm", implementation.FP64_HEAD_ROUTE,
                          implementation.FP64_SIGNED_ROUTE, PRODUCTION_ROUTE, PRODUCTION_ROUTE + REPEAT]
                if reference_route not in routes:
                    routes.append(reference_route)
                routes = list(dict.fromkeys(routes))
                if index == REPEAT_WITNESS:
                    routes.insert(1, "native-repeat")
                gradients, captures = {}, {}
                for route in routes:
                    if stop():
                        interrupted = True
                        break
                    # Diagnostic memory hygiene only: release cached blocks and measure each route's own peak.
                    gc.collect()
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
                    since = perf_counter()
                    scope = "native" if route == "native-repeat" else route.removesuffix(REPEAT)
                    audit = (index == REPEAT_WITNESS and route in ("native", "linear-layernorm", implementation.FP64_HEAD_ROUTE,
                                                         implementation.FP64_SIGNED_ROUTE, PRODUCTION_ROUTE,
                                                         reference_route))
                    with implementation._route(model, scope, implementation.DEFAULT_BLOCK_ROWS) as (selected, calls), \
                            (_stage_capture(model, captures.setdefault(route, {})) if audit else nullcontext()):
                        group = _group(model, batches, micros, optimizer, parameters, roles, implementation, stop)
                    if group is None:
                        interrupted = True
                        break
                    row, gradient = group
                    gradient = gradient.detach().cpu()
                    row.update(elapsed_s=perf_counter() - since, peak_cuda_bytes=torch.cuda.max_memory_allocated(device),
                               routed_modules=calls, selected_module_count=len(selected))
                    if route == "native":
                        native = gradient
                    gradients[route] = gradient
                    baseline = results.get("native", row)
                    row["forward_bitwise_equal"] = (tuple(r["forward_sha256"] for r in row["micros"])
                        == tuple(r["forward_sha256"] for r in baseline["micros"]))
                    if route.endswith(REPEAT):
                        # A higher-precision route must reproduce its own forward, not the FP32 one.
                        own = results[route.removesuffix(REPEAT)]
                        repeat_equal = (tuple(r["forward_sha256"] for r in row["micros"])
                                        == tuple(r["forward_sha256"] for r in own["micros"]))
                        own["forward_repeat_equal"] = row["forward_repeat_equal"] = repeat_equal
                        own["gradient_repeat_equal"] = bool(torch.equal(gradients[route.removesuffix(REPEAT)], gradient))
                    row["gradient_change"] = _compare(native, gradient)
                    angle = row["parameter_closure"]["relative"]
                    route_worked = route.startswith("native") or any(info["eligible"] for info in calls.values())
                    row["bounded_acceptance"] = (
                        route_worked and row["forward_bitwise_equal"] and angle is not None and angle <= PARAMETER_LIMIT
                        and all(micro["identity"] is not None and micro["identity"] <= TERM_IDENTITY_LIMIT
                                and all(value["relative"] is not None and value["relative"] <= 1e-10
                                        for value in micro["modal_closure"].values()) for micro in row["micros"]))
                    results[route] = row
                    if on_group is not None:
                        on_group(dict(row, plan_group_index=index, selection_position=indices.index(index)))
                production = results.get(PRODUCTION_ROUTE)
                if production is not None and PRODUCTION_ROUTE + REPEAT in results:
                    micros_ok = all(micro["identity"] is not None and micro["identity"] <= TERM_IDENTITY_LIMIT
                                    and all(value["relative"] is not None and value["relative"] <= 1e-10
                                            for value in micro["modal_closure"].values())
                                    for micro in production["micros"])
                    angle = production["parameter_closure"]["relative"]
                    production["bounded_acceptance"] = bool(
                        production["forward_repeat_equal"] and production["gradient_repeat_equal"]
                        and angle is not None and angle <= PARAMETER_LIMIT and micros_ok)
                reference = gradients.get(reference_route)
                if reference is not None:
                    for route, gradient in gradients.items():
                        results[route]["gradient_vs_fp64_reference"] = _compare(reference, gradient)
                group_row = dict(plan_group_index=index, probe_reason=CASES[index], routes=results)
                if captures:
                    group_row["stage_odd_audit"] = _stage_table(captures, reference_route)
                del gradients, captures
                rows.append(group_row)
                if interrupted:
                    break
    finally:
        for p in parameters:
            p.grad = None
        for m, was_training in original_modes:
            m.training = was_training
    after = _digest_model(model)
    if model_digest != after or optimizer.state or _settings(device) != config:
        raise ValueError("Frozen probe changed weights, initialized optimizer state, or changed precision policy")
    candidates = ("decoder", "linear-layernorm", "linear-layernorm-fp64head", "linear-layernorm-fp64signed",
                  PRODUCTION_ROUTE)
    witness = next((row["routes"].get("native-repeat") for row in rows
                    if row["plan_group_index"] == REPEAT_WITNESS), None)
    repeat_stable = (witness is not None and witness["forward_bitwise_equal"]
                     and witness["gradient_change"]["relative_to_native"] <= PARAMETER_LIMIT)
    passed = [name for name in candidates if repeat_stable and len(rows) == len(CASES) and
              all(row["routes"].get(name, {}).get("bounded_acceptance") for row in rows)]
    return dict(schema="amhf.cold-r2.four-group-vjp-probe/1",
                status=("PARTIAL_INTERRUPTED" if interrupted else
                        "BOUNDED_ROUTE_PASS" if passed else "FAIL_BOUNDED_ROUTES"),
                full_calibration=False, plan_sha256=PLAN, group_index_sha256=INDEX, monitor_sha256=MONITOR,
                model_before_sha256=model_digest, model_after_sha256=after, optimizer_updates=0,
                objective_revision=C1_REVISION, route_revision=ROUTE_REV, route_sources_sha256=hashes,
                route_identity=route_identity(),
                helper_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), settings=config,
                elapsed_s=perf_counter() - started, native_repeat_stable=repeat_stable,
                passed_bounded_routes=passed, groups=rows)


@contextmanager
def scoped_calibration_probe():
    """Bind the probe just for the existing verified calibration CLI entry."""
    with patch.object(calibration, "run_r2_gradient_calibration", run_four_vjp_probe):
        yield
