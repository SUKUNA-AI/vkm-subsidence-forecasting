"""One execution of the bound R3 group. Calibration has no optimizer step."""
from collections import Counter
import math
import time

import numpy as np
import torch

from scripts.amhf_p12.hp_r2_initialization import tensor_digest
from scripts.amhf_p12.hp_r3_objective import r3_derivative
from scripts.amhf_p12.hp_r3_steps import ordered_inputs, prepare_stage, screen_stage, loss_components
from scripts.amhf_p12.hp_r32_gates import SCHEMA, check_update, session_amplitude
from scripts.amhf_p12.sparse_train import clip_fp64_gradients, partition_unity_basis


def _relative(test, reference):
    delta = torch.linalg.vector_norm(test.double() - reference.double()).item()
    norm = torch.linalg.vector_norm(reference.double()).item()
    if not math.isfinite(norm + delta) or (not norm and delta):
        raise FloatingPointError("Invalid derivative or unmatched null direction")
    return delta / norm if norm else 0.


def _component_stats(components):
    """Unweighted group-mean parameter VJPs, aligned before flattening."""
    if len(components) not in (2, 3):
        raise ValueError("Expected two or three R3 components")
    for column in zip(*components, strict=True):
        if len({None if g is None else g.shape for g in column}) != 1:
            raise ValueError("Inconsistent R3 component support")
    if all(g is None for g in components[0]):
        raise ValueError("Missing R3 component gradients")
    vectors = [torch.cat([g.detach().reshape(-1).double() for g in grads if g is not None])
               for grads in components]
    norms = torch.stack([torch.linalg.vector_norm(v) for v in vectors]).tolist()
    if not all(map(math.isfinite, norms)):
        raise FloatingPointError("Invalid R3 component VJP")

    def cosine(i, j):
        if not norms[i] or not norms[j]:
            return None
        value = float(vectors[i] @ vectors[j] / norms[i] / norms[j])
        if not math.isfinite(value):
            raise FloatingPointError("Invalid R3 component cosine")
        return value if len(components) == 2 else max(-1., min(1., value))

    if len(components) == 2:
        return dict(raw_log_norm=norms[0], trial_norm=norms[1], cosine=cosine(0, 1))
    return dict(orientation_norm=norms[0], certified_norm=norms[1], amp_norm=norms[2],
                cosine=cosine(0, 1), cosine_orientation_amp=cosine(0, 2), cosine_certified_amp=cosine(1, 2))


def _accumulate(target, gradients):
    for k, grad in enumerate(gradients):
        if grad is not None:
            target[k] = grad if target[k] is None else target[k] + grad


def _component_vjps(stage, fine, output, parameters, weight, components):
    """One independent VJP per term. Reuse the forward ray even outside the witness set."""
    if stage.r32:
        from scripts.amhf_p12.hp_r32_objective import r32_derivative
        terms = r32_derivative(stage, fine, decisions=stage.decisions, amplitude=stage.amplitude)
    else:
        from scripts.amhf_p12.hp_r31_objective import r31_derivative
        terms = r31_derivative(stage.physics.operator, stage.residual, *output[1:])
    for grads, term in zip(components, terms, strict=True):
        part = torch.autograd.grad(fine, parameters, grad_outputs=term * weight,
                                   allow_unused=True, retain_graph=True)
        _accumulate(grads, part)
    return terms


def _reference(stage, batch, fine, output, delta, parameters, weight, components):
    """Fixed-face envelope VJP against autograd and independent host mechanics."""
    from vkm_world.representations.world0.r3_mechanics import R3Mechanics

    loss, raw, guard, scales = output
    if stage.seed is None:
        gf, _ = r3_derivative(stage.physics.operator, stage.residual, raw, guard, scales)
    else:
        terms = _component_vjps(stage, fine, output, parameters, weight, components)
        gf = .5 * (terms[0] + terms[1])
        if stage.amplitude is not None:
            gf = gf + stage.amplitude[1] * terms[2]
    direct, = torch.autograd.grad(loss.sum(), fine, retain_graph=True)
    modal_error = _relative(direct, gf)
    if stage.r32:
        for value, analytical in zip(stage.objective_terms, terms, strict=True):
            actual, = torch.autograd.grad(value.sum(), fine, retain_graph=True)
            modal_error = max(modal_error, _relative(actual, analytical))
    refs = torch.autograd.grad(fine, parameters, grad_outputs=gf * weight,
                               allow_unused=True, retain_graph=True)
    blocks = stage.carrier.blocks
    mechanics = R3Mechanics(blocks, batch.family.capability, partition_unity_basis(blocks))
    cpu_errors = []
    for j, r in enumerate(stage.residual.cpu().numpy()):
        addition = delta[j].detach().cpu().numpy()
        if stage.seed is None:
            cpu = mechanics.decompose(r, np.zeros_like(r), addition)
        else:
            cpu = mechanics.decompose31(stage.load[j].cpu().numpy(), stage.start[j].cpu().numpy(),
                                        addition, residual=r)
            cpu_errors.append(_relative(stage.seed.displacement[j].cpu(), torch.from_numpy(cpu.anchor.copy())))
            cpu_errors.append(_relative(stage.seed.remaining[j].cpu(), torch.from_numpy(cpu.remaining.copy())))
        reference_guard = cpu.guard
        if stage.r32:
            from vkm_world.representations.world0.r32_ray import is_fatal_ray_reason, select_ray
            ray = select_ray(stage.matrix, stage.load[j].cpu().numpy(), stage.start[j].cpu().numpy(),
                             r, cpu.anchor, cpu.remaining, cpu.h_delta)
            if is_fatal_ray_reason(ray.reason):
                raise ArithmeticError(f"Unresolved R3.2 host witness: {ray.reason}")
            if (ray.alpha > 0) != bool(scales[j, 0] > 0):
                raise ArithmeticError("R3.2 host/device active set mismatch")
            reference_guard = ray.guard
        for test, ref in ((raw[j], cpu.raw), (guard[j], reference_guard)):
            cpu_errors.append(_relative(test.detach().cpu(), torch.from_numpy(ref.copy())))
    return refs, modal_error, max(cpu_errors)


def groups(session, offsets, *, clip_norm, projection=None, witnesses=(), permit=None,
           component_gradients=False):
    """Measure all R3.2 component gradients on request, with host replay only at witnesses."""
    directional = getattr(session, "identity", {}).get("schema") == SCHEMA
    amplitude = session_amplitude(session)
    step = clip_norm is not None
    if directional and step:
        from scripts.amhf_p12.hp_r32_launch import require_permit
        require_permit(permit, session)
    if not directional and (permit is not None or any(getattr(b, "r32_enabled", False)
                                                    for b in getattr(session, "batches", ()))):
        raise PermissionError("R3.2 workset and route disagree")
    if step and (not math.isfinite(clip_norm) or clip_norm <= 0 or projection is None):
        raise ValueError("An optimizer update needs calibrated clipping and an actual ledger")
    if component_gradients and not directional:
        raise ValueError("All-group component gradients require R3.2")
    if step and (witnesses or component_gradients):
        raise ValueError("Gradient witnesses are restricted to calibration")
    model, optimizer = session.model, session.optimizer
    model.train()
    params = tuple(p for p in model.parameters() if p.requires_grad)
    order = session.bound.order
    stream = ((i, order[i]) for i in offsets)
    with ordered_inputs(session.batches, stream, session.device) as batches:
        for i, j, batch, group, indices, rows in batches:
            if directional and step:
                permit.check_micro(session, i, j, group, indices, batch)
            if j == 0:
                if directional and session_amplitude(session) != amplitude:
                    raise PermissionError("R3.2 amplitude changed between groups")
                started = time.monotonic()
                optimizer.zero_grad(set_to_none=True)
                count = sum(len(ix) for _, ix in order[i])
                actual, metrics, decisions = [], [], []
                analytic = [None] * len(params)
                components = None
                if i in witnesses or component_gradients:
                    components = [[None] * len(params) for _ in range(3 if amplitude else 2)]
                modal, mechanical = 0., 0.
            if projection is not None:
                actual.append(projection.observe_microbatch(i, j, group, list(indices), batch.family))
            stage = prepare_stage(batch, model, indices, rows)
            if bool(getattr(stage, "r32", False)) != directional:
                raise PermissionError("Stage and solver identity disagree")
            if getattr(stage, "amplitude", None) != amplitude:
                raise PermissionError("Stage and amplitude identity disagree")
            screen_stage(stage)
            fine, output, delta = stage.evaluate(model, return_delta=True)
            loss, raw, guard, scales = output
            if len(loss) != len(indices):
                raise ValueError("Unexpected R3 microbatch size")
            if directional:
                from vkm_world.representations.world0.r32_ray import is_fatal_ray_reason
                if (stage.objective_terms is None or len(stage.objective_terms) != (3 if amplitude else 2)
                        or any(term.shape != loss.shape for term in stage.objective_terms)):
                    raise RuntimeError("Missing or unexpected R3.2 objective components")
                if len(stage.decisions) != len(indices):
                    raise ValueError("Incomplete R3.2 direction diagnostics")
                if any(is_fatal_ray_reason(row.reason) for row in stage.decisions):
                    raise ArithmeticError("Fatal R3.2 direction failure")
                decisions.append(dict(micro=j, reasons=dict(Counter(d.reason for d in stage.decisions)),
                                      policies=dict(Counter(d.policy for d in stage.decisions))))
            if i in witnesses:
                refs, em, ec = _reference(stage, batch, fine, output, delta, params, 1./count, components)
                _accumulate(analytic, refs)
                modal, mechanical = max(modal, em), max(mechanical, ec)
            elif component_gradients:
                _component_vjps(stage, fine, output, params, 1./count, components)
            (loss.sum()/count).backward()
            with torch.no_grad():
                # Do not keep activations alive across microbatches.
                parts = loss_components(stage, output)
                revised = stage.seed is not None
                if directional:
                    parts = torch.column_stack((parts, *stage.objective_terms, scales[:, 0]))
                elif revised:
                    # log1p is applied before taking the mean over the group.
                    parts = torch.column_stack((parts, torch.log1p(parts[:, 1]), scales[:, 0]))
                metrics.append(parts)
            del stage, fine, output, loss, raw, guard, scales, delta, parts
            if j + 1 < len(order[i]):
                continue
            all_values = torch.cat(metrics)
            if len(all_values) != count or not bool(torch.isfinite(all_values).all()):
                raise FloatingPointError("Incomplete R3 loss data")
            total, raw2, guarded2, *extra = all_values.mean(0).tolist()
            norm = clip_fp64_gradients(model, clip_norm if step else math.inf)
            details = {}
            if directional:
                details.update(ray_microbatches=decisions,
                               ray_reasons=dict(sum((Counter(d["reasons"]) for d in decisions), Counter())),
                               ray_policies=dict(sum((Counter(d["policies"]) for d in decisions), Counter())))
                details.update(orientation=extra[0], certified=extra[1], alpha_mean=extra[-1],
                               alpha_positive=int(torch.count_nonzero(all_values[:, -1])))
                expected = .5 * (all_values[:, 3] + all_values[:, 4])
                if amplitude is not None:
                    s0, lambda_amp = amplitude
                    if bool((all_values[:, 5] < 0).any()):
                        raise FloatingPointError("Negative R3.2 amplitude loss")
                    details.update(amp=extra[2], lambda_amp=lambda_amp, s0=s0)
                    expected = expected + lambda_amp * all_values[:, 5]
                if not torch.allclose(all_values[:, 0], expected, rtol=1e-12, atol=0.):
                    raise ArithmeticError("Inconsistent R3.2 group loss")
            elif revised:
                details.update(raw_log=extra[0], alpha_mean=extra[1],
                               alpha_positive=int(torch.count_nonzero(all_values[:, 4])))
                if not math.isclose(total, .5 * (extra[0] + guarded2), rel_tol=1e-10):
                    raise ArithmeticError("Inconsistent R3.1 group loss")
            if not step:
                if optimizer.state or norm <= 0:
                    raise RuntimeError("Calibration changed optimizer state or lost its gradient")
                grads = {k: v.grad for k, v in model.named_parameters() if v.grad is not None}
                details.update(gradient_sha256=tensor_digest(grads), losses_sha256=tensor_digest({"rows": all_values}),
                               live_blocks=sorted({key.split(".")[0] for key, nz in zip(grads, torch.stack(
                                   [g.count_nonzero() for g in grads.values()]).tolist(), strict=True) if nz}))
                if i in witnesses:
                    if any((p.grad is None) != (a is None) for p, a in zip(params, analytic, strict=True)):
                        raise ValueError("R3 gradient support differs from analytic VJP")
                    live = [(p.grad, a) for p, a in zip(params, analytic, strict=True) if a is not None]
                    relative = _relative(*(torch.cat([pair[k].reshape(-1) for pair in live]) for k in (0, 1)))
                    details.update(vjp_error=relative, modal_error=modal, mechanical_error=mechanical)
                if revised and components is not None:
                    report = _component_stats(components)
                    if directional and amplitude is None:
                        report["orientation_norm"] = report.pop("raw_log_norm")
                        report["certified_norm"] = report.pop("trial_norm")
                    details["components"] = report
            else:
                if directional:
                    if session_amplitude(session) != amplitude:
                        raise PermissionError("R3.2 amplitude changed during update")
                    check_update(dict(grad_norm=norm, clipped=norm > clip_norm, loss=total, raw_q2=raw2,
                                      guard_q2=guarded2, elapsed_s=time.monotonic()-started, **details),
                                 clip_norm, amplitude=amplitude)
                    require_permit(permit, session)
                    permit.check_step(session, i, actual)
                optimizer.step()
                if not bool(torch.stack([torch.isfinite(p).all() for p in params]).all()):
                    raise FloatingPointError("Nonfinite AdamW parameter")
                details["observed_microbatches"] = actual
            yield i, dict(grad_norm=norm, clipped=bool(step and norm > clip_norm), loss=total, raw_q2=raw2,
                          guard_q2=guarded2, elapsed_s=time.monotonic()-started, **details)
