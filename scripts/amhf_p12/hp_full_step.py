"""One full-campaign R3.2 group. No changes to the pilot or to the mechanical route."""
from collections import Counter
import math
from time import perf_counter

import torch

from scripts.amhf_p12 import hp_coverage, hp_r32_gates as gates, hp_r3_campaign as c
from scripts.amhf_p12.hp_r3_steps import ordered_inputs, prepare_stage, loss_components
from scripts.amhf_p12.hp_storage import STRICT_LIMIT
from scripts.amhf_p12.hp_focus import recipe_from_metadata
from scripts.amhf_p12.sparse_train import clip_fp64_gradients
from vkm_world.representations.world0.r32_ray import is_fatal_ray_reason


def stamp():
    torch.cuda.synchronize()
    return perf_counter()


def rows_for(batch, micro, excluded):
    actual = []
    for index, recipe, parent in zip(micro['indices'], micro['recipes'], micro['parents'], strict=True):
        row = batch.family.sample_metadata(index)
        if (row['recipe_id'] != recipe or row['parent_id'] != parent or parent in excluded
                or row['split'] != 'train' or not row['eligible_for_training']
                or not row['stage_certificate']['resolved']):
            raise ValueError('Unbound, held out or unresolved TRAIN recipe')
        tags = recipe_from_metadata(micro['loader'], index, row).tags
        actual.append(hp_coverage._presentation(dict(row, operator_id=batch.family.record['operator_id'],
                                                     focus_tags=[tag for tag in tags if tag != 'goal'])))
    if len(actual) != 2:
        raise ValueError('Incomplete pair')
    return actual


def stamp_transfer(batch, indices):
    """Separate synchronized sample of the same host FP64 arrays and pinned H2D copy."""
    start = stamp()
    arrays = batch.prepare_host(indices, epoch=0)
    host = stamp()
    pinned = torch.stack([torch.from_numpy(a) for a in arrays]).pin_memory()
    device = torch.empty_like(pinned, device='cuda')
    start_dma = stamp()
    device.copy_(pinned, non_blocking=True)
    end = stamp()
    if not torch.equal(device.cpu(), pinned):
        raise ArithmeticError('Transfer readback failed')
    return dict(host_s=host-start, staging_s=start_dma-host, h2d_s=end-start_dma,
                bytes=device.numel()*device.element_size(), d2h_and_check_s=stamp()-end)


def qualified_teacher(bounds):
    if (bounds.shape != (2, 2) or not torch.isfinite(bounds).all() or bool((bounds < 0).any())):
        raise FloatingPointError('Nonfinite verifier or incorrect certification shape')
    good = bounds < STRICT_LIMIT
    if bool((good[:, 0] & ~good[:, 1]).any()):
        raise ArithmeticError('Re-anchoring violated closure')
    return bool(good.all())


def measure(session, plan, excluded, tick):
    """Compute one candidate gradient. Caller alone may commit, after all checks."""
    amplitude = gates.session_amplitude(session)
    if not amplitude or session.identity['objective'] != gates.AMPLITUDE_OBJECTIVE:
        raise PermissionError('Missing amplitude objective')
    if len(plan) != 4 or len({m['loader'] for m in plan}) != 1:
        raise ValueError('Expected four homogeneous microbatches')
    session.model.train()
    session.optimizer.zero_grad(set_to_none=True)
    order = [(m['loader'], tuple(m['indices'])) for m in plan]
    metrics, rays, actual = [], [], []
    times = Counter()
    worst = 0.
    started = t = stamp()
    with ordered_inputs(session.batches, [(0, order)], session.device) as stream:
        for _, j, batch, group, indices, device_rows in stream:
            tick(group)
            if not (batch.r32_enabled and batch.r31_enabled and batch.r3_enabled):
                raise ValueError('Different coordinate route')
            actual.extend(rows_for(batch, plan[j], excluded))
            t0 = stamp()
            times['ingress_wait_s'] += t0-t
            stage = prepare_stage(batch, session.model, indices, device_rows)
            if not stage.r32 or stage.amplitude != amplitude or stage.verifier is None:
                raise PermissionError('Unbound native stage')
            t1 = stamp()
            times['prepare_anchor_s'] += t1-t0
            with torch.no_grad():
                bounds = stage.closure()
                if not qualified_teacher(bounds):
                    session.optimizer.zero_grad(set_to_none=True)
                    return None, dict(reason='unresolved_original_teacher', micro=j,
                                      recipes=plan[j]['recipes'], bounds=bounds.tolist())
                worst = max(worst, bounds.max().item())
            t2 = stamp()
            times['closure_s'] += t2-t1
            fine, output, delta = stage.evaluate(session.model, return_delta=True)
            loss, _, _, scales = output
            t3 = stamp()
            times['forward_and_objective_s'] += t3-t2
            if (loss.shape != (2,) or len(stage.decisions) != 2 or len(stage.objective_terms) != 3
                    or any(is_fatal_ray_reason(r.reason) for r in stage.decisions)):
                raise ArithmeticError('Fatal R3.2 direction or incomplete terms')
            rays.append(dict(micro=j, reasons=dict(Counter(r.reason for r in stage.decisions)),
                             policies=dict(Counter(r.policy for r in stage.decisions))))
            (loss.sum()/8).backward()
            t4 = stamp()
            times['backward_s'] += t4-t3
            with torch.no_grad():
                metrics.append(torch.column_stack((loss_components(stage, output),
                                                   *stage.objective_terms, scales[:, 0])))
            del stage, fine, output, delta, loss, scales
            t = stamp()
            times['mechanical_metrics_s'] += t-t4
    values = torch.cat(metrics)
    if (values.shape != (8, 7) or len({r['recipe_id'] for r in actual}) != 8
            or not torch.isfinite(values).all() or bool((values[:, 5] < 0).any())
            or not torch.allclose(values[:, 0], .5*(values[:, 3]+values[:, 4])+amplitude[1]*values[:, 5],
                                  rtol=1e-12, atol=0.)):
        raise ArithmeticError('Corrupt R3.2 accumulation')
    total, raw, guard, orient, cert, amp, alpha = values.mean(0).tolist()
    norm = clip_fp64_gradients(session.model, math.inf)
    return actual, dict(loss=total, raw_q2=raw, guard_q2=guard, orientation=orient, certified=cert,
                        amp=amp, s0=amplitude[0], lambda_amp=amplitude[1], alpha_mean=alpha,
                        alpha_positive=int(torch.count_nonzero(values[:, -1])), grad_norm=norm,
                        ray_microbatches=rays, closure_max=worst, timing=dict(times),
                        elapsed_s=stamp()-started, **{'ray_'+key: dict(sum(
                            (Counter(r[key]) for r in rays), Counter())) for key in ('policies', 'reasons')})


def clip(session, stats, limit):
    before = clip_fp64_gradients(session.model, limit)
    if before != stats['grad_norm'] or before <= 0:
        raise FloatingPointError('Missing or changed gradient')
    stats.update(clipped=before > limit, grad_after=clip_fp64_gradients(session.model, math.inf))
    gates.check_update(stats, limit, amplitude=gates.session_amplitude(session))
    if not 0 < stats['grad_after'] <= limit*(1+1e-6):
        raise ArithmeticError('Invalid clipped norm')


def qualify(session, schedule, excluded, tick):
    """Require bit-identical production gradients and per-group components, without stepping."""
    from scripts.amhf_p12.hp_r3_update import groups
    from types import SimpleNamespace
    from copy import copy
    offsets = (0, 8, 16, 32)
    sample = [schedule[i] for i in offsets]
    if len({u[0]['loader'] for u in sample}) != 4:
        raise ValueError('Expected four distinct calibration operators')
    probe = copy(session)
    probe.bound = SimpleNamespace(order=[[(m['loader'], tuple(m['indices'])) for m in update]
                                        for update in sample])
    transfer = stamp_transfer(session.batches[schedule[0][0]['loader']], schedule[0][0]['indices'])
    checks = []
    for i, ref in groups(probe, range(4), clip_norm=None):
        rows, stats = measure(session, sample[i], excluded, tick)
        if rows is None:
            raise ArithmeticError('Historical qualified group lost closure')
        digest = c.tensor_digest({k: p.grad for k, p in session.model.named_parameters() if p.grad is not None})
        if digest != ref['gradient_sha256'] or any(stats[k] != ref[k] for k in (
                'loss', 'grad_norm', 'raw_q2', 'guard_q2', 'orientation', 'amp', 'certified', 'ray_reasons')):
            raise ArithmeticError('Full campaign differs from reference backward')
        clip(session, stats, session.optimizer_config['clip_norm'])
        checks.append(dict(stats, gradient_sha256=digest, reference_s=ref['elapsed_s'],
                           cursor=offsets[i], loader=sample[i][0]['loader']))
    # Isolated optimizer timing. No model parameters or AdamW state are shared.
    p = next(p for p in session.model.parameters() if p.grad is not None)
    clone = torch.nn.Parameter(p.detach().clone())
    clone.grad = p.grad.clone()
    probe_opt = torch.optim.AdamW([clone], lr=1e-5, betas=(.9, .995), weight_decay=.001)
    begin = stamp()
    probe_opt.step()
    elapsed = stamp()-begin
    if not torch.isfinite(clone).all() or session.optimizer.state:
        raise ArithmeticError('Invalid AdamW probe')
    session.optimizer.zero_grad(set_to_none=True)
    return dict(transfer=transfer, gradient_equivalence=checks, isolated_tensor_step_s=elapsed,
                campaign_updates=0, clip=session.optimizer_config['clip_norm'])
