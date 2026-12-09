"""Reproduce the read-only AMHF v4 CPU VJP closure on two pinned TRAIN recipes."""

import argparse
from hashlib import file_digest
from itertools import islice
import json
import math
from numbers import Real
from pathlib import Path
import sys

import torch


MODAL_LIMIT = 1e-10
PARAMETER_LIMIT = 5e-6
TERM_IDENTITY_LIMIT = 1e-15
SPLIT = "train"
PROBE_OPERATOR = ("B16", 3944700)
PROBE_STAGES = ((854, 48), (855, "model_1"))
BANK_SHA256 = "c68e3ed5ef78718a19039c060f7b5e6acdb774a50500ed72ae381faf9d7783ef"
R2_CALIBRATION_UPDATES = 64


def calibrate_r2_q90(gradient_norms):
    """Use one unweighted FP64 norm per completed gradient accumulation."""
    values = list(islice(gradient_norms, R2_CALIBRATION_UPDATES + 1))
    if (len(values) != R2_CALIBRATION_UPDATES
            or any(not isinstance(value, Real) or isinstance(value, bool)
                   or not math.isfinite(value) or value <= 0. for value in values)):
        raise ValueError("R2 clip calibration requires exactly 64 finite positive accumulated gradient norms")
    ranked = sorted(float(value) for value in values)
    # Type-7 sample quantile. The zero-based position is exactly 56 + 7/10.
    q90 = ranked[56] + .7 * (ranked[57] - ranked[56])
    return dict(sample_count=len(values), method="LINEAR_N_MINUS_ONE", quantile=.9, q90=q90,
                rank_zero_based=[56, 57], interpolation_fraction=.7, rank_values=ranked[56:58],
                minimum=ranked[0], maximum=ranked[-1], optimizer_updates=0)


@torch.no_grad()
def adamw_first_step_delta(parameter, clipped_gradient, *, lr, weight_decay, eps):
    """Evaluate the FP64 real-arithmetic first-step affine update of cold AdamW.

    None means PyTorch skips the parameter entirely. A gradient tensor of
    zeros still admits decoupled weight decay.
    """
    rates = (lr, weight_decay, eps)
    if (not all(isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value) for value in rates)
            or lr < 0. or weight_decay < 0. or eps <= 0.):
        raise ValueError("Cold AdamW requires finite nonnegative rates and positive epsilon")
    if (parameter.dtype not in (torch.float32, torch.float64) or parameter.layout != torch.strided
            or not bool(torch.isfinite(parameter).all())):
        raise ValueError("Cold AdamW requires finite dense FP32/FP64 parameters")
    weight = parameter.detach().double()
    if clipped_gradient is None:
        return torch.zeros_like(weight)
    if (clipped_gradient.shape != parameter.shape or clipped_gradient.device != parameter.device
            or clipped_gradient.dtype != parameter.dtype or clipped_gradient.layout != torch.strided
            or not bool(torch.isfinite(clipped_gradient).all())):
        raise ValueError("Cold AdamW requires a finite gradient matching the parameter")
    gradient = clipped_gradient.detach().double()
    delta = -lr * (weight_decay * weight + gradient / (gradient.abs() + eps))
    if not bool(torch.isfinite(delta).all()):
        raise FloatingPointError("The predicted first AdamW update is nonfinite")
    return delta


def _cold_gradient_order(groups):
    parameters = [p for group in groups for p in group["params"]]
    if len(parameters) != len({id(parameter) for parameter in parameters}):
        raise ValueError("Cold AdamW parameter groups overlap")
    if not any("r2_gradient_ordinals" in group for group in groups):
        return parameters
    ordered = []
    for group in groups:
        ordinals = group.get("r2_gradient_ordinals", ())
        if len(ordinals) != len(group["params"]) or any(type(value) is not int for value in ordinals):
            raise ValueError("Malformed R2 model gradient order")
        ordered.extend(zip(ordinals, group["params"], strict=True))
    ordered.sort(key=lambda pair: pair[0])
    if [ordinal for ordinal, _ in ordered] != list(range(len(parameters))):
        raise ValueError("The R2 gradient order must be a complete parameter permutation")
    return [parameter for _, parameter in ordered]


def _gradient_norm_fp64(gradients):
    if any(g.layout != torch.strided or g.dtype not in (torch.float32, torch.float64) for g in gradients):
        raise ValueError("The clip requires finite dense FP32/FP64 gradients")
    if len({g.device for g in gradients}) > 1:
        raise ValueError("The cold R2 clip expects gradients on one device")
    if not gradients:
        return 0.
    component_norms = torch.stack([torch.linalg.vector_norm(g, dtype=torch.float64) for g in gradients])
    result = torch.linalg.vector_norm(component_norms).item()
    if not math.isfinite(result):
        raise FloatingPointError("The FP64 global gradient norm is nonfinite")
    return result


@torch.no_grad()
def measure_accumulated_gradient_norm(optimizer):
    """Measure one raw, already-accumulated gradient without clipping or updating."""
    ordered = _cold_gradient_order(optimizer.param_groups)
    gradients = [p.grad.detach() for p in ordered if p.grad is not None]
    if not gradients:
        raise ValueError("The accumulated group did not produce any gradients")
    return _gradient_norm_fp64(gradients)


def _ratio(weight_l2, update_l2):
    if not all(math.isfinite(value) for value in (weight_l2, update_l2)):
        raise FloatingPointError("Cold AdamW diagnostic norms are nonfinite")
    if weight_l2 == 0.:
        status = "ZERO_WEIGHT_ZERO_UPDATE" if update_l2 == 0. else "ZERO_WEIGHT_NONZERO_UPDATE"
        return dict(weight_l2=weight_l2, update_l2=update_l2, update_to_weight=None, ratio_status=status)
    ratio = update_l2 / weight_l2
    if not math.isfinite(ratio):
        raise FloatingPointError("The predicted update-to-weight ratio overflowed")
    return dict(weight_l2=weight_l2, update_l2=update_l2, update_to_weight=ratio, ratio_status="DEFINED")


@torch.no_grad()
def predict_first_adamw_step(optimizer, *, clip_norm=None):
    """Read the exact groups and predict the first update without stepping.

    A requested clip uses the model's FP64 global norm and the same FP32
    multiplication policy as clip_fp64_gradients. Parameter updates are
    ideal FP64 deltas, before PyTorch rounds the stored update.
    """
    if not isinstance(optimizer, torch.optim.AdamW) or any(optimizer.state.values()):
        raise ValueError("The predictor requires cold AdamW with empty moments")
    groups = optimizer.param_groups
    if any(group.get("maximize") or group.get("differentiable") or group.get("amsgrad") for group in groups):
        raise ValueError("The predictor requires ordinary minimizing cold AdamW")
    if clip_norm is not None and (not isinstance(clip_norm, Real) or isinstance(clip_norm, bool)
                                  or not math.isfinite(clip_norm) or clip_norm <= 0.):
        raise ValueError("The gradient clip must be finite and positive")
    ordered = _cold_gradient_order(groups)
    gradients = [p.grad.detach() for p in ordered if p.grad is not None]
    if not gradients and clip_norm is not None:
        raise ValueError("The accumulated group did not produce any gradients")
    gradient_norm = _gradient_norm_fp64(gradients)
    factor = clip_norm / gradient_norm if clip_norm is not None and gradient_norm > clip_norm else 1.
    multipliers = (() if factor == 1. else
                   (factor**0.5,) * 2 if factor < torch.finfo(torch.float32).tiny else (factor,))

    results = []
    for group in groups:
        weight_norms, update_norms = [], []
        active = 0
        for parameter in group["params"]:
            gradient = parameter.grad
            if gradient is not None:
                active += 1
                for multiplier in multipliers:
                    gradient = gradient * multiplier
            delta = adamw_first_step_delta(parameter, gradient, lr=group["lr"],
                                           weight_decay=group["weight_decay"], eps=group["eps"])
            weight_norms.append(torch.linalg.vector_norm(parameter, dtype=torch.float64).item())
            update_norms.append(torch.linalg.vector_norm(delta).item())
        results.append(dict(role=group.get("r2_role"), lr=group["lr"],
                            lr_multiplier=group.get("r2_lr_multiplier"), betas=list(group["betas"]),
                            weight_decay=group["weight_decay"], gradient_parameters=active,
                            parameters=len(group["params"]),
                            **_ratio(math.hypot(*weight_norms), math.hypot(*update_norms))))
    return dict(status="PREDICTED_COLD_ADAMW", optimizer_updates=0, gradient_norm_fp64=gradient_norm,
                clip_norm=clip_norm, clip_multiplier=factor, applied_clip_multipliers=list(multipliers),
                groups=results, ratio=_ratio(math.hypot(*(row["weight_l2"] for row in results)),
                                             math.hypot(*(row["update_l2"] for row in results))))


def _norm(rows):
    return torch.linalg.vector_norm(torch.cat([row.double().reshape(-1) for row in rows])).item()


def _sum(rows):
    return tuple(torch.stack([value.double() for value in column]).sum(0)
                 for column in zip(*rows, strict=True))


def _subtract(lhs, rhs):
    return tuple(left.double() - right.double() for left, right in zip(lhs, rhs, strict=True))


def _grad(outputs, inputs, grad_outputs=None):
    gradients = torch.autograd.grad(outputs, inputs, grad_outputs=grad_outputs, allow_unused=True,
                                    retain_graph=True)
    if any(gradient is not None and not bool(torch.isfinite(gradient).all()) for gradient in gradients):
        raise FloatingPointError("A gradient replay produced nonfinite values")
    return tuple(torch.zeros_like(value) if gradient is None else gradient.detach()
                 for value, gradient in zip(inputs, gradients, strict=True))


def _scales(terms):
    return dict(sum_norms=sum(_norm(rows) for rows in terms.values()),
                norm_sum=_norm(_sum(tuple(terms.values()))))


def _reported_difference(difference, scale):
    distance = _norm(difference)
    return dict(absolute=distance, relative=(distance / scale if scale else None),
                exactly_equal=all(not bool(torch.count_nonzero(row)) for row in difference))


def _component_rows(named, roles, direct, summed, terms, unit_roundoff):
    absolute_terms = _sum(tuple(tuple(value.abs() for value in row) for row in terms.values()))
    differences = _subtract(direct, summed)
    rows = []
    for (name, _), role, error, absolute in zip(named, roles, differences, absolute_terms, strict=True):
        defect = error.abs().flatten()
        majorant = absolute.flatten()
        rank = int(defect.argmax())
        valid = majorant > 0.
        local = defect[valid] / majorant[valid] / unit_roundoff
        rows.append(dict(name=name, role=role, norm=defect.norm().item(), abs_max=defect[rank].item(),
                         flat_index=rank, absolute_term_sum_at_component=majorant[rank].item(),
                         max_in_unit_roundoff_factor=(local.max().item() if local.numel() else None),
                         outside_64_units=int((local > 64.).sum()),
                         zero_majorant_with_defect=int(((~valid) & (defect != 0.)).sum())))
    rows.sort(key=lambda row: row["norm"], reverse=True)
    return rows


def _linear_contraction(hidden, cotangent):
    features = hidden.detach().reshape(-1, hidden.shape[-1]).double()
    seeds = cotangent.reshape(len(features), -1).double()
    return seeds.T @ features, seeds.abs().T @ features.abs()


def _decoder_diagnostics(hidden, named, direct_head, term_heads, parameter_total, parameter_terms):
    position = next(i for i, (name, _) in enumerate(named) if name == "decode.2.weight")
    direct, absolute_products = _linear_contraction(hidden, direct_head)
    if direct.shape != parameter_total[position].shape:
        raise ValueError("The fixed decoder contraction no longer matches the trainable weight")
    reference_terms = {name: _linear_contraction(hidden, head)[0] for name, head in term_heads.items()}
    reference_sum = torch.stack(tuple(reference_terms.values())).sum(0)
    direct_terms = torch.stack([value[position].double() for value in parameter_terms.values()]).sum(0)
    direct_error = parameter_total[position].double() - direct
    terms_error = direct_terms - reference_sum
    actual_closure = parameter_total[position].double() - direct_terms
    reference_closure = direct - reference_sum
    active = direct != 0.
    cancellation = absolute_products[active] / direct[active].abs()
    return dict(
        weight="decode.2.weight", rows=hidden.numel() // hidden.shape[-1],
        direct_fp32_vs_fp64=_reported_difference((direct_error,), direct.norm().item()),
        term_sum_fp32_vs_fp64=_reported_difference((terms_error,), reference_sum.norm().item()),
        fp32_term_closure=actual_closure.norm().item(),
        fp64_contraction_closure_with_fp32_heads=reference_closure.norm().item(),
        fp64_reference_max_abs_product_condition=(cancellation.max().item() if cancellation.numel() else None),
        zero_gradient_with_nonzero_absolute_products=int(((~active) & (absolute_products > 0.)).sum()),
    )


def audit_vjp(loss, terms, modal, neural, named, roles, *, decoder_input=None):
    """Split one fixed graph into FP64 modal, neural-boundary and model VJPs."""
    modal, neural, named, roles = tuple(modal), tuple(neural), tuple(named), tuple(roles)
    if (len(modal) != 2 or len(neural) != 2 or not named or len(named) != len(roles)
            or not terms or any(value.dtype != torch.float64 for value in modal)
            or len({value.dtype for value in neural}) != 1
            or neural[0].dtype not in (torch.float32, torch.float64)):
        raise ValueError("Expected paired FP64 modes, one FP32/64 neural boundary, and named parameters")
    parameters = tuple(parameter for _, parameter in named)
    inputs = modal + neural + parameters
    modal_terms, neural_terms, parameter_terms = {}, {}, {}
    for name, value in terms.items():
        grads = _grad(value, inputs)
        modal_terms[name], neural_terms[name], parameter_terms[name] = grads[:2], grads[2:4], grads[4:]
    total = _grad(loss, inputs)
    modal_total, neural_total, parameter_total = total[:2], total[2:4], total[4:]
    modal_scale = _scales(modal_terms)
    neural_scale = _scales(neural_terms)
    parameter_scale = _scales(parameter_terms)
    modal_difference = _reported_difference(_subtract(modal_total, _sum(tuple(modal_terms.values()))),
                                            modal_scale["sum_norms"])
    neural_sum = _sum(tuple(neural_terms.values()))
    parameter_sum = _sum(tuple(parameter_terms.values()))
    replay = _grad(neural, parameters, neural_total)
    repeated = _grad(neural, parameters, neural_total)
    fixed_rounded_sum = tuple(value.to(head.dtype) for value, head in zip(neural_sum, neural, strict=True))
    summed_replay = _grad(neural, parameters, fixed_rounded_sum)
    unit_roundoff = torch.finfo(neural[0].dtype).eps / 2.
    components = _component_rows(named, roles, parameter_total, parameter_sum, parameter_terms, unit_roundoff)
    by_role = {}
    for role in sorted(set(roles)):
        positions = [position for position, current in enumerate(roles) if current == role]
        selected = lambda values: tuple(values[position] for position in positions)
        by_role[role] = dict(direct_norm=_norm(selected(parameter_total)),
                             term_closure_absolute=_norm(selected(_subtract(parameter_total, parameter_sum))),
                             direct_to_replay=_norm(selected(_subtract(parameter_total, replay))),
                             boundary_effect=_norm(selected(_subtract(replay, summed_replay))),
                             downstream_effect=_norm(selected(_subtract(summed_replay, parameter_sum))))
    scale = parameter_scale["sum_norms"]
    parameter_difference = _reported_difference(_subtract(parameter_total, parameter_sum), scale)
    replay_noise = _reported_difference(_subtract(replay, repeated), scale)
    graph_agreement = _reported_difference(_subtract(parameter_total, replay), scale)
    term_values = tuple(value.detach().item() for value in terms.values())
    recomposed = sum(term_values)
    identity_error = abs(loss.detach().item() - recomposed)
    term_scale = sum(map(abs, term_values))
    result = dict(
        loss=loss.detach().item(), term_identity_absolute=identity_error,
        term_identity_relative=identity_error / term_scale if term_scale else None,
        neural_dtype=str(neural[0].dtype), modal_closure=modal_difference, modal_scale=modal_scale,
        neural_closure=_reported_difference(_subtract(neural_total, neural_sum), neural_scale["sum_norms"]),
        neural_sum_cast=_reported_difference(_subtract(fixed_rounded_sum, neural_sum), neural_scale["sum_norms"]),
        neural_scale=neural_scale, parameter_closure=parameter_difference, parameter_scale=parameter_scale,
        full_graph_to_head_replay=graph_agreement, head_replay_repeat=replay_noise,
        boundary_effect=_reported_difference(_subtract(replay, summed_replay), scale),
        downstream_effect=_reported_difference(_subtract(summed_replay, parameter_sum), scale),
        role_diagnostics=by_role, worst_parameters=components[:12],
        components_outside_64_units=sum(row["outside_64_units"] for row in components),
        zero_majorant_with_defect=sum(row["zero_majorant_with_defect"] for row in components),
    )
    if decoder_input is not None:
        result["decoder_contraction"] = _decoder_diagnostics(
            decoder_input, named, neural_total[0], {name: row[0] for name, row in neural_terms.items()},
            parameter_total, parameter_terms,
        )
    return result


def _sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def run(bank_path, plan_path, checkpoint_path, *, threads):
    from scripts.amhf_p12 import native_bank
    from scripts.amhf_p12.hp_objective import HPObjectiveConfig, _mean_nonnegative
    from scripts.amhf_p12.hp_residuals import _digest_model, load_frozen_model
    from scripts.amhf_p12.optimizer import _role
    from scripts.amhf_p12.sparse_train import NATIVE_CURRICULUM, NativeSparseBatch, ResidentCache

    if _sha(bank_path) != BANK_SHA256:
        raise ValueError("Expected the pinned combined DATA-R1 TRAIN manifest")
    plan_sha = _sha(plan_path)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    frozen = load_frozen_model(checkpoint_path, plan_path, "cpu")
    frozen.verify()
    before = _digest_model(frozen.model)
    model = frozen.model.requires_grad_(True)
    named = tuple(model.named_parameters())
    roles = tuple(_role(name, parameter) for name, parameter in named)
    families = list(native_bank.load_family(bank_path, SPLIT, operator_keys={PROBE_OPERATOR}))
    if len(families) != 1:
        raise ValueError("The fixed TRAIN probe requires exactly one B16 operator")
    family, = families
    cache = ResidentCache(1_500_000_000)
    batch = NativeSparseBatch(
        family, model, torch.device("cpu"), native_bank.read(plan_path), cache,
        partition_size=frozen.run_config["partition_size"], goal_floor_m=1e-4,
        native_curriculum=NATIVE_CURRICULUM, execution_policy="resident-fp32-hp",
    )
    config = HPObjectiveConfig()
    modal, neural, decoder_inputs = [], [], []
    decode, coordinates = batch._decoded_modes, model._coordinates

    def capture_modal(*args, **kwargs):
        modes = decode(*args, **kwargs)
        modal.extend(modes)
        return modes

    def capture_neural(*args, **kwargs):
        heads = coordinates(*args, **kwargs)
        neural.extend(heads)
        return heads

    batch._decoded_modes = capture_modal
    model._coordinates = capture_neural
    decoder_hook = model.decode[2].register_forward_pre_hook(
        lambda layer, args: decoder_inputs.append(args[0].detach()))
    records = []
    try:
        for index, stage in PROBE_STAGES:
            if family.sample_solver_stage(index) != stage:
                raise ValueError("The fixed TRAIN recipe no longer matches the probe")
            observed = []
            loss = batch.loss(model, [index], epoch=1, hp_config=config, reuse_actions=True,
                              hp_observer=lambda step, result: observed.append(result))
            objective, = observed
            terms = {
                name: _mean_nonnegative(values) * config.weights()[name]
                for name, values in objective.terms.items()
                if bool(objective.enabled[name].any()) and values.requires_grad
            }
            if (len(modal) != 2 or len(neural) != 2 or any(head.dtype != torch.float32 for head in neural)
                    or len(decoder_inputs) != 1):
                raise ValueError("The FP32 graph or FP64 modal boundary changed")
            report = audit_vjp(loss, terms, modal, neural, named, roles, decoder_input=decoder_inputs[0])
            records.append(dict(index=index, stage=stage, **report))
            modal.clear()
            neural.clear()
            decoder_inputs.clear()
    finally:
        decoder_hook.remove()
        model._coordinates = coordinates
        batch._decoded_modes = decode
        model.requires_grad_(False)
    frozen.verify()
    if before != _digest_model(model) or _sha(bank_path) != BANK_SHA256 or _sha(plan_path) != plan_sha:
        raise ValueError("The pinned model or manifest changed during diagnostic replay")
    accepted = all(
        row["modal_closure"]["relative"] is not None and row["modal_closure"]["relative"] <= MODAL_LIMIT
        and row["parameter_closure"]["relative"] is not None
        and row["parameter_closure"]["relative"] <= PARAMETER_LIMIT
        and row["term_identity_relative"] is not None and row["term_identity_relative"] <= TERM_IDENTITY_LIMIT
        and row["full_graph_to_head_replay"]["exactly_equal"]
        and row["head_replay_repeat"]["exactly_equal"]
        for row in records
    )
    return dict(status="PASS" if accepted else "PARTIAL_NUMERICAL_GRADIENT_CLOSURE",
                modal_relative_tolerance=MODAL_LIMIT, parameter_relative_tolerance=PARAMETER_LIMIT,
                term_identity_relative_tolerance=TERM_IDENTITY_LIMIT,
                split=SPLIT.upper(), operator=dict(family=PROBE_OPERATOR[0], dt_s=PROBE_OPERATOR[1]),
                device="cpu", torch_version=str(torch.__version__), threads=threads, optimizer_updates=0,
                cpu_matmul_precision=torch.get_float32_matmul_precision(), bank_sha256=BANK_SHA256,
                plan_sha256=plan_sha, checkpoint_sha256=frozen.checkpoint_sha256, model_tensor_sha256=before,
                cases=records)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bank", "plan", "checkpoint", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    args = parser.parse_args(argv)
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root / "src"), str(root / "scripts" / "amhf_p11")]
    result = run(args.bank, args.plan, args.checkpoint, threads=args.threads)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
