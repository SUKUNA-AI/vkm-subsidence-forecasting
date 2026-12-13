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
from vkm_world.representations.world0 import r3_mechanics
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
def forecast_interval(session, *, batches_by_duration, operator_digest, checkpoint=None,
                      checkpoint_sha256=None, physical_frame=None, mode=None, old_identity=None,
                      pcg_options=None, **physical):
    """Use a fresh non-training session, without modifying an optimizer in flight.

    physical_frame(context, domain) must use that context's accepted or trial
    state. Native mechanics and trial state remain owned by the caller.
    Use r32_neural or r32_classical with ForecastMode.HYBRID and r32_schur with
    ForecastMode.REFERENCE. Only r32_neural takes the historical R3.1 identity
    and restores the diagnostic checkpoint.
    """
    if mode not in (None, "r32_neural", "r32_classical", "r32_schur"):
        raise ValueError("Unknown physical forecast mode")
    if mode is None and (old_identity is not None or pcg_options is not None
                         or session.identity.get("schema") == "amhf.r32.solver/1"):
        raise ValueError("Select an explicit R3.2 physical forecast mode")
    r32 = mode is not None
    if r32 and session.identity.get("schema") != "amhf.r32.solver/1":
        raise ValueError("R3.2 physical forecast requires a R3.2 session")
    learned = mode in (None, "r32_neural")
    model = session.model
    if learned:
        from scripts.amhf_p12.hp_r2_initialization import tensor_digest

        if checkpoint is None or checkpoint_sha256 is None or physical_frame is None:
            raise ValueError("Missing checkpoint, its pin or the native proposal frame")
        if session.optimizer.state or model.training is False:
            raise ValueError("R3 prediction requires a separate unused solver session")
        if tensor_digest(model.state_dict()) != session.identity["model_hash"]:
            raise ValueError("Forecast must start from a fresh architecture")
        if r32:
            from scripts.amhf_p12.hp_r32_verify import restore512

            if old_identity is None or old_identity.get("schema") != "amhf.r31.solver/1":
                raise ValueError("R3.2 diagnostic requires the original R3.1 identity")
            step = restore512(model, checkpoint, checkpoint_sha256, old_identity)
            if step != 512:
                raise ValueError("R3.2 diagnostic requires R3.1 step 512")
            model.eval()
        else:
            step = _restore(model, checkpoint, checkpoint_sha256, session.identity)
    elif any(value is not None for value in (checkpoint, checkpoint_sha256, old_identity)):
        raise ValueError("Classical forecast modes do not take a checkpoint")
    actions, timings = {}, []
    active = True

    def batch_for(dt):
        if not active:
            raise ValueError("Expired solver session")
        batch = batches_by_duration[dt]
        if batch.family.dt_s != dt or not batch.r3_enabled or batch.r3_verifier is None:
            raise ValueError("Unbound physical duration")
        return batch

    def binding(dt):
        batch = batch_for(dt)
        carrier, _, physics, _, domain, _ = batch.workset(model)
        if carrier.blocks.decoder.operator_sha256 != operator_digest(dt):
            raise ValueError("Wrong constrained substep operator")
        return batch, carrier, physics, domain

    def mechanics(dt):
        key = dt, operator_digest(dt)
        if key not in actions:
            batch = batch_for(dt)
            # Charge resident inference preparation to the neural arm alone.
            if r32:
                domain, _, _ = batch._host_workset()
                blocks = domain.mechanics
            else:
                _, carrier, _, _ = binding(dt)
                blocks = carrier.blocks
            if blocks.decoder.operator_sha256 != key[1]:
                raise ValueError("Wrong constrained substep operator")
            actions[key] = R3Mechanics(blocks, batch.family.capability, partition_unity_basis(blocks))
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

    def schur_system(dt):
        family = batch_for(dt).family
        return family.matrix, family.protected

    if r32:
        contract = r3_mechanics.R32_CONTRACT
        physical.update(pcg_capability=lambda dt: batch_for(dt).family.capability,
                        pcg_options=pcg_options, schur_system=schur_system,
                        schur_only=mode == "r32_schur")
    else:
        contract = R31_CONTRACT if session.identity.get("schema") == "amhf.r31.solver/1" else R3_CONTRACT

    try:
        operator = build_r3_interval(contract=contract, operator_digest=operator_digest,
                                     mechanics=mechanics, propose=propose if learned else None, **physical)
        if learned:
            from scripts.amhf_p12.hp_r3_fused_graph import fused_graph_evaluation

            graph = {"fixed": nullcontext, "cached": cached_graph_evaluation, "fused": fused_graph_evaluation}
            with production_gradient_route(model), graph[session.identity["route"]["graph"]]():
                yield operator, timings
        else:
            yield operator, timings
    finally:
        active = False
        actions.clear()
