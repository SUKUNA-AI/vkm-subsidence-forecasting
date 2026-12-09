"""Read-only gradient calibration on an explicit 64-group cold R2 FIT selection."""

from copy import deepcopy
from hashlib import sha256
import json
import math
import re
from time import perf_counter

import torch

from scripts.amhf_p12.hp_gradient_preflight import (
    PARAMETER_LIMIT,
    R2_CALIBRATION_UPDATES,
    TERM_IDENTITY_LIMIT,
    calibrate_r2_q90,
    measure_accumulated_gradient_norm,
    predict_first_adamw_step,
)
from scripts.amhf_p12.hp_objective import C1_REVISION, _mean_nonnegative, c1_weights
from scripts.amhf_p12.hp_residuals import _digest_model
from scripts.amhf_p12.hp_r2_monitor import _record, _stage_metadata
from scripts.amhf_p12.hp_storage import _id


SCHEMA = "amhf.cold-r2.fit-gradient-calibration/1"
DEFAULT_TERM_PROBE_GROUPS = (0, 15, 31, 47, 63)
DEFAULT_SNAPSHOT_BYTES = 64 * 1024**2
RATIO_NAMES = ("raw_stage", "guarded_stage", "raw_parent", "guarded_parent")


def _digest_object(value):
    return sha256(json.dumps(value, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def _require_sha(value, name):
    if not isinstance(value, str) or re.fullmatch(r"[a-f0-9]{64}", value) is None:
        raise ValueError(f"{name} must be a SHA-256 pin")


def _fit_rows(batches, order, bound_monitor):
    document = bound_monitor.document
    expected_operators = set(document.fit_bindings)
    if not expected_operators:
        raise ValueError("The fixed FIT population needs its operator bindings")
    excluded = {parent for _, parent in document.excluded_parents}
    # The monitor pins the parent and stage separately. Resolve their native recipe ID.
    reserved = {_id(row["parent_id"], row["stage_id"]) for row in document.recipes}
    legal = {}
    seen_operators = set()
    scoped = []
    for update in order:
        if not update:
            raise ValueError("A calibration accumulation group is empty")
        micros = []
        for group, indices in update:
            if type(group) is not int or not 0 <= group < len(batches) or not indices:
                raise ValueError("A calibration group names an unknown or empty TRAIN microbatch")
            family = batches[group].family
            operator_id = _record(document, family)
            if operator_id not in expected_operators:
                raise ValueError("A calibration batch names an operator outside the FIT population")
            seen_operators.add(operator_id)
            if group not in legal:
                legal[group] = family.supervised_indices()
            measured = []
            for index in indices:
                if type(index) is not int or index not in legal[group]:
                    raise ValueError("Calibration was asked to read an ineligible native index")
                row = _stage_metadata(family, index)
                if row["parent_id"] in excluded or row["recipe_id"] in reserved:
                    raise ValueError("Calibration was asked to read a non-FIT or unqualified TRAIN recipe")
                measured.append((row["recipe_id"], row.get("origin") == "accepted_predictor"))
            micros.append((group, tuple(indices), tuple(measured)))
        scoped.append(tuple(micros))
    if seen_operators != expected_operators:
        raise ValueError("The pinned calibration selection misses FIT operator bindings")
    return tuple(scoped), tuple(sorted(seen_operators))


def _norm(rows):
    pieces = [torch.linalg.vector_norm(row, dtype=torch.float64) for row in rows if row is not None]
    return torch.linalg.vector_norm(torch.stack(pieces)).item() if pieces else 0.


def _flat(rows):
    return torch.cat(tuple(row.detach().double().flatten() for row in rows))


def _term_backward(objective, fraction, parameters, accumulated):
    values = {}
    for name, weight in c1_weights().items():
        if bool(objective.enabled[name].any()):
            scalar = weight * _mean_nonnegative(objective.terms[name])
            values[name] = scalar.detach().item()
            if name not in accumulated:
                accumulated[name] = [torch.zeros_like(p, dtype=torch.float64) for p in parameters]
            if scalar.requires_grad:
                gradients = torch.autograd.grad(scalar * fraction, parameters, retain_graph=True, allow_unused=True)
                for combined, gradient in zip(accumulated[name], gradients, strict=True):
                    if gradient is not None:
                        combined.add_(gradient.detach())
    scale = sum(abs(value) for value in values.values())
    difference = abs(objective.loss.detach().item() - sum(values.values()))
    return difference / scale if scale else (0. if difference == 0. else None)


def _term_evidence(parameters, accumulated, identity_errors, optimizer_groups):
    direct = _flat(tuple(torch.zeros_like(p) if p.grad is None else p.grad for p in parameters))
    terms = {name: _flat(rows) for name, rows in accumulated.items()}
    if not terms:
        raise ValueError("An audited accumulation did not produce any enabled C1 terms")
    if not bool(torch.isfinite(torch.stack(tuple(terms.values()))).all()):
        raise FloatingPointError("A C1 term gradient is nonfinite")
    norms = {name: torch.linalg.vector_norm(vector).item() for name, vector in terms.items()}
    scale = sum(norms.values())
    difference = torch.linalg.vector_norm(direct - torch.stack(tuple(terms.values())).sum(0)).item()
    if not math.isfinite(scale) or not math.isfinite(difference):
        raise FloatingPointError("A C1 term norm or closure is nonfinite")
    relative = difference / scale if scale else None
    cosines = {}
    for i, (first, left) in enumerate(terms.items()):
        for second, right in list(terms.items())[i+1:]:
            if norms[first] and norms[second]:
                cosine = (left / norms[first]).dot(right / norms[second]).item()
                cosines[f"{first}/{second}"] = min(1., max(-1., cosine))
            else:
                cosines[f"{first}/{second}"] = None
    identity = max(identity_errors) if all(value is not None for value in identity_errors) else None
    return dict(status="PASS" if (relative is not None and relative <= PARAMETER_LIMIT
                                  and identity is not None and identity <= TERM_IDENTITY_LIMIT) else "FAIL",
                parameter_closure_relative=relative, parameter_closure_absolute=difference,
                maximum_loss_identity_relative=identity, sum_of_term_gradient_norms=scale,
                weighted_term_gradient_norms={key: norms.get(key, 0.) for key in c1_weights()},
                weighted_term_group_norms={
                    term: {key: _norm(tuple(rows[i] for i in indices))
                           for key, indices in optimizer_groups.items()}
                    for term, rows in accumulated.items()
                },
                term_cosines=cosines, active_terms=list(terms))


def _ratios(objective, selected):
    raw_metrics = [getattr(objective, name) for name in RATIO_NAMES]
    ratios = [metric.ratio.detach().tolist() for metric in raw_metrics]
    eligible = raw_metrics[0].eligible.detach().tolist()
    if len(eligible) != len(selected):
        raise ValueError("C1 reported a different physical batch size")
    if any(not math.isfinite(value) for values in ratios for value in values):
        raise FloatingPointError("A C1 residual ratio is nonfinite")
    return [dict(recipe_id=recipe, predictor=predictor, eligible=allowed,
                 **{name: values[i] if allowed else None for name, values in zip(RATIO_NAMES, ratios, strict=True)})
            for i, ((recipe, predictor), allowed) in enumerate(zip(selected, eligible, strict=True))]


def _accumulation(model, batches, micros, optimizer, parameters, optimizer_groups, *, audit_terms, stop, count_forward):
    count = sum(len(indices) for _, indices, _ in micros)
    diagnostics, losses, identity_errors, term_gradients = [], [], [], {}
    started = perf_counter()
    for group, indices, selected in micros:
        if stop():
            return None, None
        observed = []
        loss = batches[group].loss(model, indices, epoch=1, reuse_actions=True, hp_config=C1_REVISION,
                                   hp_observer=lambda step, result: observed.append((step, result)))
        count_forward(len(indices))
        if (len(observed) != 1 or observed[0][0] != 0 or observed[0][1].loss is not loss
                or observed[0][1].revision != C1_REVISION):
            raise ValueError("Calibration requires one observed C1 action per FIT microbatch")
        if loss.ndim != 0 or loss.dtype != torch.float64 or not bool(torch.isfinite(loss)):
            raise FloatingPointError("The calibration C1 loss is invalid or nonfinite")
        objective = observed[0][1]
        fraction = len(indices) / count
        diagnostics.extend(_ratios(objective, selected))
        losses.append(fraction * loss.detach().item())
        if audit_terms:
            identity_errors.append(_term_backward(objective, fraction, parameters, term_gradients))
        (loss * fraction).backward()
    if not any(row["eligible"] for row in diagnostics) or not any(p.grad is not None for p in parameters):
        raise ValueError("A calibration accumulation has no supervised gradients")
    norm = measure_accumulated_gradient_norm(optimizer)
    if norm <= 0.:
        raise ValueError("The accumulated unclipped gradient norm is zero")
    result = dict(physical_count=count, eligible_count=sum(row["eligible"] for row in diagnostics),
                  predictor_count=sum(row["predictor"] for row in diagnostics), measurements=diagnostics,
                  loss=math.fsum(losses), unclipped_gradient_norm_fp64=norm,
                  parameter_group_norms={key: _norm(tuple(parameters[i].grad for i in indices))
                                         for key, indices in optimizer_groups.items()})
    result["term_diagnostics"] = (_term_evidence(parameters, term_gradients, identity_errors, optimizer_groups)
                                  if audit_terms else {"status": "NOT_RUN"})
    snapshot = tuple(None if p.grad is None else p.grad.detach().to(device="cpu", copy=True) for p in parameters)
    result["elapsed_s"] = perf_counter() - started
    return result, snapshot


def run_r2_gradient_calibration(model, batches, bound_plan, bound_monitor, optimizer, *, group_indices,
                                expected_plan_sha256, group_index_sha256, initialization_tensor_sha256,
                                term_probe_groups=DEFAULT_TERM_PROBE_GROUPS, should_stop=None, on_group=None,
                                max_cpu_snapshot_bytes=DEFAULT_SNAPSHOT_BYTES):
    """Measure an already bound FIT selection and predict AdamW without mutation.

    The caller verifies the immutable group-index artifact by its SHA-256 and
    passes its exact indices. The monitor binding is used for exclusion
    metadata only. Term probe positions are local positions in that selection.
    No data cursor advances and any transient optimizer gradients are cleared.
    The optimizer's current group rates define the first-step prediction.
    The default probes audit weighted C1 terms on five of the 64 groups.
    """
    started = perf_counter()
    for pin, name in ((expected_plan_sha256, "Expected plan"), (group_index_sha256, "Group-index evidence"),
                      (initialization_tensor_sha256, "Cold initialization"), (bound_plan.schedule_sha256, "Schedule"),
                      (bound_monitor.document.monitor_sha256, "Monitor separation")):
        _require_sha(pin, name)
    if not expected_plan_sha256 == bound_plan.plan_sha256 == bound_monitor.plan_sha256:
        raise ValueError("The calibration, bound plan and monitor plan SHA-256 differ")
    indices = tuple(group_indices)
    size = R2_CALIBRATION_UPDATES
    if (len(indices) != size or any(type(i) is not int or not 0 <= i < len(bound_plan.order) for i in indices)
            or any(a >= b for a, b in zip(indices[:-1], indices[1:], strict=True))):
        raise ValueError("Calibration requires 64 distinct increasing group indices in the pinned plan")
    term_positions = tuple(term_probe_groups)
    if (any(type(i) is not int or not 0 <= i < size for i in term_positions)
            or len(set(term_positions)) != len(term_positions)):
        raise ValueError("Term probes require distinct positions in the calibration selection")
    if ((should_stop is not None and not callable(should_stop))
            or (on_group is not None and not callable(on_group))):
        raise ValueError("Calibration callbacks must be callable")
    order = tuple(bound_plan.order[i] for i in indices)
    index_digest = _digest_object([indices, order])
    groups, operators = _fit_rows(batches, order, bound_monitor)
    parameters = tuple(p for p in model.parameters() if p.requires_grad)
    if not isinstance(optimizer, torch.optim.AdamW) or optimizer.state or not parameters:
        raise ValueError("Calibration requires a fresh cold AdamW on the intact trainable model")
    parameter_positions = {id(parameter): i for i, parameter in enumerate(parameters)}
    optimizer_groups = {}
    optimizer_parameters = []
    for i, group in enumerate(optimizer.param_groups):
        role = group.get("r2_role")
        if not isinstance(role, str) or not role or not group["params"] or any(
            id(parameter) not in parameter_positions for parameter in group["params"]
        ):
            raise ValueError("Calibration requires exactly the cold R2 optimizer parameter groups")
        optimizer_parameters.extend(group["params"])
        optimizer_groups[f"{i}:{role}"] = tuple(parameter_positions[id(p)] for p in group["params"])
    if len(optimizer_parameters) != len(parameters) or {id(p) for p in optimizer_parameters} != set(parameter_positions):
        raise ValueError("The cold R2 optimizer does not cover every trainable parameter exactly once")
    if any(p.grad is not None for p in model.parameters()):
        raise ValueError("Calibration will not overwrite existing gradients")
    snapshot_bound = size * sum(p.numel() * p.element_size() for p in parameters)
    if type(max_cpu_snapshot_bytes) is not int or snapshot_bound > max_cpu_snapshot_bytes:
        raise ValueError("Gradient snapshots exceed the calibration CPU buffer bound")
    before_model = _digest_model(model)
    if before_model != initialization_tensor_sha256:
        raise ValueError("The calibration model differs from its pinned cold initialization")
    mode = tuple((module, module.training) for module in model.modules())
    stop = should_stop if should_stop is not None else lambda: False
    completed, snapshots, forwarded = [], [], 0
    error, status, candidate = None, "PARTIAL_INTERRUPTED", None

    def count_forward(count):
        nonlocal forwarded
        forwarded += count

    try:
        model.eval()
        with torch.enable_grad():
            for position, (plan_index, group) in enumerate(zip(indices, groups, strict=True)):
                for parameter in parameters:
                    parameter.grad = None
                result, grad_snapshot = _accumulation(
                    model, batches, group, optimizer, parameters, optimizer_groups,
                    audit_terms=position in term_positions, stop=stop, count_forward=count_forward,
                )
                if result is None:
                    break
                result.update(selection_position=position, plan_group_index=plan_index)
                completed.append(result)
                snapshots.append(grad_snapshot)
                if on_group is not None:
                    on_group(deepcopy(result))
        if len(completed) == size:
            candidate = calibrate_r2_q90(row["unclipped_gradient_norm_fp64"] for row in completed)
            for row, values in zip(completed, snapshots, strict=True):
                for parameter, gradient in zip(parameters, values, strict=True):
                    parameter.grad = None if gradient is None else gradient.to(device=parameter.device)
                row["predicted_first_update"] = predict_first_adamw_step(optimizer, clip_norm=candidate["q90"])
            if any(row["term_diagnostics"]["status"] == "FAIL" for row in completed):
                status = "PARTIAL_GRADIENT_CLOSURE"
            elif len(term_positions) != size:
                status = "PARTIAL_TERM_DIAGNOSTICS"
            else:
                status = "PASS_R2_GRADIENT_CALIBRATION"
    except FloatingPointError as failure:
        candidate, error, status = None, str(failure), "FAIL_NONFINITE"
    finally:
        for parameter in parameters:
            parameter.grad = None
        for module, previous_mode in mode:
            module.training = previous_mode
    after_model = _digest_model(model)
    if (after_model != before_model or optimizer.state or bound_plan.plan_sha256 != expected_plan_sha256
            or _digest_object([indices, tuple(bound_plan.order[i] for i in indices)]) != index_digest):
        raise ValueError("Read-only calibration changed model, optimizer state or the selected plan order")
    return dict(schema=SCHEMA, status=status, error=error, objective_revision=C1_REVISION,
                execution_mode="eval_with_grad", global_norm_dtype="float64",
                plan_sha256=expected_plan_sha256, schedule_sha256=bound_plan.schedule_sha256,
                group_index_evidence_sha256=group_index_sha256, selection_order_sha256=index_digest,
                group_indices=list(indices), fit_operators=list(operators),
                monitor_sha256=bound_monitor.document.monitor_sha256,
                model_before_sha256=before_model, model_after_sha256=after_model,
                optimizer_updates=0, optimizer_state_empty=True, diagnostic_groups_completed=len(completed),
                evaluated_presentations=forwarded, complete_group_presentations=sum(row["physical_count"] for row in completed),
                predictor_presentations=sum(row["predictor_count"] for row in completed),
                term_probe_selection_positions=list(term_positions), parameter_vjp_relative_limit=PARAMETER_LIMIT,
                cpu_snapshot_tensor_byte_upper_bound=snapshot_bound, elapsed_s=perf_counter() - started,
                clip_candidate=candidate, groups=completed)
