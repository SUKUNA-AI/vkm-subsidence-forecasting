"""Evaluate a pinned additive model through the physical forecast operator.

The history owner supplies the causal material frame at the current substep,
never a sampled teacher. Only the linear mechanical factors are reusable.
"""
from contextlib import contextmanager, nullcontext
import time

import numpy as np
import torch

from scripts.amhf_p12.hp_gradient_route import production_gradient_route
from scripts.amhf_p12.hp_r3_graph import cached_graph_evaluation
from scripts.amhf_p12.sparse_train import partition_unity_basis
from vkm_world.representations.world0.r3_mechanics import R3_CONTRACT, R31_CONTRACT, R3Mechanics
from vkm_world.representations.world0.r3_physical_interval import build_r3_interval


def _restore(model, checkpoint, expected, identity):
    # Load through the same file descriptor that supplied the pinned bytes.
    import hashlib
    with checkpoint.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError("Forecast checkpoint pin mismatch")
        stream.seek(0)
        state = torch.load(stream, weights_only=True, map_location="cpu")
    if (state["signature"] != model.signature or state["schema"] != model.schema.manifest()
            or state["run_config"]["identity"] != identity or state["cursor"]["completed_steps"] <= 0):
        raise ValueError("Incompatible R3 solver or untrained checkpoint")
    weights = state["model"]
    if not all(bool(torch.isfinite(v).all()) for v in weights.values()):
        raise FloatingPointError("Nonfinite R3 weights")
    model.load_state_dict(weights, strict=True)
    model.eval()
    return state["cursor"]["completed_steps"]


@contextmanager
def forecast_interval(session, *, checkpoint, checkpoint_sha256, batches_by_duration, physical_frame,
                      operator_digest, **physical):
    """Use a fresh non-training session, without modifying an optimizer in flight.

    physical_frame(context, domain) must use that context's accepted or trial
    state. Native mechanics and trial state remain owned by the caller.
    """
    from scripts.amhf_p12.hp_r2_initialization import tensor_digest
    if session.optimizer.state or session.model.training is False:
        raise ValueError("R3 prediction requires a separate unused solver session")
    model = session.model
    if tensor_digest(model.state_dict()) != session.identity["model_hash"]:
        raise ValueError("Forecast must start from a fresh architecture")
    step = _restore(model, checkpoint, checkpoint_sha256, session.identity)
    actions, timings = {}, []
    active = True

    def binding(dt):
        if not active:
            raise ValueError("Expired solver session")
        batch = batches_by_duration[dt]
        if batch.family.dt_s != dt or not batch.r3_enabled or batch.r3_verifier is None:
            raise ValueError("Unbound physical duration")
        carrier, _, physics, _, domain, _ = batch.workset(model)
        if carrier.blocks.decoder.operator_sha256 != operator_digest(dt):
            raise ValueError("Wrong constrained substep operator")
        return batch, carrier, physics, domain

    def mechanics(dt):
        batch, carrier, _, _ = binding(dt)
        key = dt, operator_digest(dt)
        if key not in actions:
            actions[key] = R3Mechanics(carrier.blocks, batch.family.capability,
                                       partition_unity_basis(carrier.blocks))
        return actions[key]

    @torch.no_grad()
    def propose(residual, context):
        if not active:
            raise RuntimeError("Expired proposal")
        start = time.monotonic()
        _, carrier, physics, domain = binding(context.dt_s)
        if context.operator_sha256 != operator_digest(context.dt_s):
            raise ValueError("Mismatched mechanical context")
        frame = physical_frame(context, domain)
        stage = carrier.stage_frame(frame, time_step_s=context.dt_s)
        r = torch.tensor(np.asarray(residual)[None, :], dtype=torch.float64, device=session.device)
        packed = carrier.pack_device((stage,), r)
        value = model.r3_addition(carrier, packed, lift_action=physics.lift_action, fast_graph=True)
        delta = value[0].cpu().numpy().copy()
        if not np.isfinite(delta).all():
            raise FloatingPointError("Nonfinite R3 proposal")
        timings.append(dict(duration=context.dt_s, phase=context.phase, step=step,
                            proposal_s=time.monotonic()-start))
        return delta

    from scripts.amhf_p12.hp_r3_fused_graph import fused_graph_evaluation
    context = {"fixed": nullcontext, "cached": cached_graph_evaluation, "fused": fused_graph_evaluation}
    contract = R31_CONTRACT if session.identity.get("schema") == "amhf.r31.solver/1" else R3_CONTRACT
    try:
        with production_gradient_route(model), context[session.identity["route"]["graph"]]():
            yield build_r3_interval(contract=contract, operator_digest=operator_digest,
                                    mechanics=mechanics, propose=propose, **physical), timings
    finally:
        active = False
        actions.clear()
