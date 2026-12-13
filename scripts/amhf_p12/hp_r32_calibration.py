"""Read-only R3.2 gradient calibration and first-step AdamW estimates.

The active model is a diagnostic copy. A future short pilot would start
from the untrained model, with new moments. No optimizer step is taken.
"""
import math
import time

import numpy as np
import torch

from scripts.amhf_p12.hp_r2_initialization import tensor_digest
from scripts.amhf_p12.hp_r3_campaign import log_event, record
from scripts.amhf_p12.hp_r3_fit import _check, calibration_groups
from scripts.amhf_p12.hp_r3_update import groups
from scripts.amhf_p12.hp_r32_verify import restore512


@torch.no_grad()
def snapshot(optimizer):
    """Small CPU copies of parameters and gradients, grouped by the real AdamW config."""
    if optimizer.state:
        raise ValueError("First-step estimate requires empty AdamW state")
    result = []
    for group in optimizer.param_groups:
        active = [p for p in group["params"] if p.grad is not None]
        if not active:
            raise ValueError("Missing gradient group")
        p = torch.cat([x.detach().flatten() for x in active]).double().cpu().numpy()
        g = torch.cat([x.grad.detach().flatten() for x in active]).double().cpu().numpy()
        if not (np.isfinite(p).all() and np.isfinite(g).all()):
            raise FloatingPointError("Nonfinite AdamW inputs")
        result.append((group["r2_role"], group["r2_lr_multiplier"], group["weight_decay"],
                       group["eps"], p, g))
    return result


def estimate_step(snap, norm, limit, base_lr):
    """FP64 mathematical first step with bias correction, no tensor or moment writes."""
    if not all(math.isfinite(x) and x > 0 for x in (norm, limit, base_lr)):
        raise ValueError("Expected finite positive calibration inputs")
    scale = min(1., limit / norm)
    rows = []
    for name, multiplier, decay, eps, p, gradient in snap:
        g = gradient * scale
        lr = base_lr * multiplier
        step = -lr * (g / (np.abs(g) + eps) + decay * p)
        delta, size = map(float, (np.linalg.norm(step), np.linalg.norm(p)))
        if not math.isfinite(delta + size):
            raise FloatingPointError("Unresolved AdamW estimate")
        rows.append(dict(role=name, lr=lr, parameters=p.size, weight_decay=decay,
                         gradient_norm=float(np.linalg.norm(gradient)), clip_factor=scale,
                         step_norm=delta, parameter_norm=size, relative_step=delta/size if size else None))
    return rows


def _witness(stats, *, cold):
    _check(stats)
    comp = stats["components"]
    a, b = comp["orientation_norm"], comp["certified_norm"]
    if not (0 < a < math.inf and 0 <= b < math.inf):
        raise FloatingPointError("Invalid pair of direction gradients")
    if cold and (stats["alpha_positive"] or b):
        raise ArithmeticError("Unexpected active ray at zero initialization")
    if not cold and not set(stats["live_blocks"]) - {"decode", "overlap_decoder"}:
        raise ArithmeticError("No internal parameter gradients on active model")
    if (b and (comp["cosine"] is None or not math.isfinite(comp["cosine"]))) or (
            not b and comp["cosine"] is not None):
        raise ArithmeticError("Invalid component angle")


def calibrate(session, job, checkpoint, expected, old_identity):
    """Use the same 64 offsets on the 20 TRAIN links, but measure the active scale."""
    if session.identity["schema"] != "amhf.r32.solver/1" or session.optimizer.state:
        raise ValueError("Expected a fresh R3.2 session")
    offsets, witnesses = calibration_groups(session.bound.order)
    if len({session.bound.order[i][0][0] for i in offsets}) != 20:
        raise ValueError("Calibration coverage changed")
    model = session.model
    cold_hash = tensor_digest(model.state_dict())
    if cold_hash != session.identity["model_hash"]:
        raise ValueError("Changed initial weights")
    started = time.monotonic()
    cold, captures = {}, {}
    for i, stats in groups(session, witnesses, clip_norm=None, witnesses=witnesses):
        _witness(stats, cold=True)
        cold[i] = stats
        captures[("cold", i)] = snapshot(session.optimizer)
        log_event(phase="cold", offset=i, grad=stats["grad_norm"])
    if tensor_digest(model.state_dict()) != cold_hash or len(cold) != 4:
        raise ArithmeticError("Incomplete or stateful zero-start probe")
    record(job/"COLD.json", cold)
    restore512(model, checkpoint, expected, old_identity)
    active_hash = tensor_digest(model.state_dict())
    active = {}
    for i, stats in groups(session, offsets, clip_norm=None, witnesses=witnesses):
        if i in witnesses:
            _witness(stats, cold=False)
        active[i] = stats
        captures[("active", i)] = snapshot(session.optimizer)
        log_event(phase="active", offset=i, count=len(active), grad=stats["grad_norm"],
                  positive=stats["alpha_positive"], elapsed=time.monotonic()-started)
    for i, stats in groups(session, witnesses, clip_norm=None, witnesses=witnesses):
        _witness(stats, cold=False)
        def signature(item):
            return {k: v for k, v in item.items() if k != "elapsed_s"}
        if signature(stats) != signature(active[i]):
            raise ArithmeticError(f"Nondeterministic R3.2 witness {i}")
    if tensor_digest(model.state_dict()) != active_hash or session.optimizer.state:
        raise ArithmeticError("Optimizer or weights changed")
    if len(active) != 64 or not all(0 < x["grad_norm"] < math.inf for x in active.values()):
        raise ArithmeticError("Incomplete active gradient measurement")
    if not any(active[i]["components"]["certified_norm"] > 0 for i in witnesses):
        raise ArithmeticError("Missing active gradient witness")
    norms = [x["grad_norm"] for x in active.values()]
    clip = float(np.quantile(norms, .9, method="linear"))
    preview = {}
    for (state, i), snap in captures.items():
        norm = (cold if state == "cold" else active)[i]["grad_norm"]
        preview[f"{state}:{i}"] = {name: estimate_step(snap, norm, clip, lr)
                                    for name, lr in (("initial", 1e-5), ("peak", session.optimizer_config["base_lr"]))}
    record(job/"ADAMW_ESTIMATES.json", preview)
    record(job/"ACTIVE.json", active)
    return dict(status="CALIBRATED_NO_TRAINING", optimizer_updates=0, optimizer_state_empty=True,
                active_groups=len(active), active_rows=sum(v["alpha_positive"] for v in active.values()),
                rows=8*len(active), links=20, witnesses=witnesses, repeat_exact=True,
                initial_model=cold_hash, diagnostic_model=active_hash, clip_q90=clip,
                would_clip=sum(x > clip for x in norms), elapsed_s=time.monotonic()-started)
