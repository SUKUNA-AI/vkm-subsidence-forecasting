"""One execution of the bound R3 group. Calibration has no optimizer step."""
import math
import time

import numpy as np
import torch

from scripts.amhf_p12.hp_r2_initialization import tensor_digest
from scripts.amhf_p12.hp_r3_objective import r3_derivative
from scripts.amhf_p12.hp_r3_steps import ordered_inputs, prepare_stage, screen_stage, loss_components
from scripts.amhf_p12.sparse_train import clip_fp64_gradients, partition_unity_basis


def _relative(test, reference):
    delta = torch.linalg.vector_norm(test.double() - reference.double()).item()
    norm = torch.linalg.vector_norm(reference.double()).item()
    if not math.isfinite(norm + delta) or (not norm and delta):
        raise FloatingPointError("Invalid derivative or unmatched null direction")
    return delta / norm if norm else 0.


def _reference(stage, batch, fine, output, delta, parameters, weight):
    """Fixed-face envelope VJP against autograd and independent host mechanics."""
    from vkm_world.representations.world0.r3_mechanics import R3Mechanics

    loss, raw, guard, scales = output
    gf, _ = r3_derivative(stage.physics.operator, stage.residual, raw, guard, scales)
    direct, = torch.autograd.grad(loss.sum(), fine, retain_graph=True)
    modal_error = _relative(direct, gf)
    refs = torch.autograd.grad(fine, parameters, grad_outputs=gf * weight,
                               allow_unused=True, retain_graph=True)
    blocks = stage.carrier.blocks
    mechanics = R3Mechanics(blocks, batch.family.capability, partition_unity_basis(blocks))
    cpu_errors = []
    for j, r in enumerate(stage.residual.cpu().numpy()):
        cpu = mechanics.decompose(r, np.zeros_like(r), delta[j].detach().cpu().numpy())
        for test, ref in ((raw[j], cpu.raw), (guard[j], cpu.guard)):
            cpu_errors.append(_relative(test.detach().cpu(), torch.from_numpy(ref.copy())))
    return refs, modal_error, max(cpu_errors)


def groups(session, offsets, *, clip_norm, projection=None, witnesses=()):
    """Yield only complete groups. With clip_norm=None no parameter is modified."""
    step = clip_norm is not None
    if step and (not math.isfinite(clip_norm) or clip_norm <= 0 or projection is None):
        raise ValueError("An optimizer update needs calibrated clipping and an actual ledger")
    if step and witnesses:
        raise ValueError("Gradient witnesses are restricted to calibration")
    model, optimizer = session.model, session.optimizer
    model.train()
    params = tuple(p for p in model.parameters() if p.requires_grad)
    order = session.bound.order
    stream = ((i, order[i]) for i in offsets)
    with ordered_inputs(session.batches, stream, session.device) as batches:
        for i, j, batch, group, indices, rows in batches:
            if j == 0:
                started = time.monotonic()
                optimizer.zero_grad(set_to_none=True)
                count = sum(len(ix) for _, ix in order[i])
                actual, metrics = [], []
                analytic = [None] * len(params)
                modal, mechanical = 0., 0.
            if projection is not None:
                actual.append(projection.observe_microbatch(i, j, group, list(indices), batch.family))
            stage = prepare_stage(batch, model, indices, rows)
            screen_stage(stage)
            fine, output, delta = stage.evaluate(model, return_delta=True)
            loss, raw, guard, scales = output
            if len(loss) != len(indices):
                raise ValueError("Unexpected R3 microbatch size")
            if i in witnesses:
                refs, em, ec = _reference(stage, batch, fine, output, delta, params, 1./count)
                for k, grad in enumerate(refs):
                    if grad is not None:
                        analytic[k] = grad if analytic[k] is None else analytic[k] + grad
                modal, mechanical = max(modal, em), max(mechanical, ec)
            (loss.sum()/count).backward()
            with torch.no_grad():
                # Do not keep activations alive across microbatches.
                metrics.append(loss_components(stage, output))
            del stage, fine, output, loss, raw, guard, scales, delta
            if j + 1 < len(order[i]):
                continue
            all_values = torch.cat(metrics)
            if len(all_values) != count or not bool(torch.isfinite(all_values).all()):
                raise FloatingPointError("Incomplete R3 loss data")
            total, raw2, guarded2 = all_values.mean(0).tolist()
            norm = clip_fp64_gradients(model, clip_norm if step else math.inf)
            details = {}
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
            else:
                optimizer.step()
                if not bool(torch.stack([torch.isfinite(p).all() for p in params]).all()):
                    raise FloatingPointError("Nonfinite AdamW parameter")
                details["observed_microbatches"] = actual
            yield i, dict(grad_norm=norm, clipped=bool(step and norm > clip_norm), loss=total, raw_q2=raw2,
                          guard_q2=guarded2, elapsed_s=time.monotonic()-started, **details)
