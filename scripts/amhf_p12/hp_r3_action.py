"""One fixed two-level mechanical anchor per resident carrier.

Rows in this module denote vectors in original constrained coordinates.
No model activations, labels, or mutable training state enter the workset.
"""
from dataclasses import dataclass

import numpy as np
import torch

from scripts.amhf_p12.sparse_train import CSRAction, partition_unity_basis


@dataclass(frozen=True)
class Anchor:
    protected: torch.Tensor
    local: torch.Tensor
    global_extra: torch.Tensor

    @property
    def total(self):
        return self.protected + self.global_extra + self.local


class DeviceBalance:
    """Apply Q and the balanced correction with original FP64 partition inverses."""

    def __init__(self, physics, mechanics, global_action, device):
        decoder = mechanics.decoder
        if global_action.operator_sha256 != decoder.operator_sha256:
            raise ValueError("R3 operator binding differs from the native decoder")
        lift = decoder.lift.tocsc()
        n = lift.shape[0]
        if (lift.shape != (n, n) or np.any(np.diff(lift.indptr) != 1)
                or np.unique(lift.indices).size != n or not np.isfinite(lift.data).all()
                or not np.all(lift.data != 0)):
            raise ValueError("R3 needs a full-rank native lift with one entry per column")
        groups = mechanics.two_level.local_groups
        ownership = np.concatenate([ids.ravel() for ids, _ in groups])
        if not np.array_equal(np.sort(ownership), np.arange(n)):
            raise ValueError("R3 local inverse must cover each coordinate exactly once")
        self.partition = []
        for ids, inverse in groups:
            if inverse.dtype != np.float64 or not np.isfinite(inverse).all():
                raise ValueError("R3 needs finite FP64 local inverses")
            symmetric = .5 * (inverse + inverse.transpose(0, 2, 1))
            np.linalg.cholesky(symmetric)
            self.partition.append((torch.tensor(ids, device=device),
                                   torch.tensor(symmetric, device=device)))
        self.root = torch.tensor(mechanics.inverse_stiffness_root, dtype=torch.float64, device=device)
        self.operator = physics.operator
        self.lift = physics.lift_action
        self.protected = physics.protected_base
        self.z = CSRAction(global_action.basis, device)
        self.lower = torch.tensor(global_action.lower, dtype=torch.float64, device=device)
        self.rank = global_action.rank
        self.condition = global_action.gram_condition

    def coarse(self, load):
        restricted = self.z.transpose(load)
        solved = torch.cholesky_solve(restricted.T.contiguous(), self.lower)
        return self.z(solved.T.contiguous())

    def complement(self, motion):
        return motion - self.coarse(self.operator(motion))

    def local(self, load):
        effort = self.lift.transpose(load) * self.root
        output = torch.empty_like(effort)
        for indices, inverse in self.partition:
            solution = torch.bmm(inverse, effort.T[indices])
            output.index_copy_(1, indices.flatten(), solution.flatten(0, 1).T)
        return self.lift(output * self.root)

    @torch.no_grad()
    def anchor(self, residual):
        p = self.protected(residual)
        q = self.coarse(residual)
        local = self.complement(self.local(residual - self.operator(q)))
        return Anchor(p, local, q - p)


def _host_action(batch, mechanics):
    """Keep the R3.1 Galerkin factor on its immutable host workset only.

    Device evictions are more frequent than host evictions. Keep no tensors,
    stage frames, activations or batch references in the factor cache.
    """
    from vkm_world.representations.world0.r3_mechanics import build_r3_global
    capability = batch.family.capability
    reuse = getattr(batch, "r31_enabled", False)
    if reuse:
        action = getattr(mechanics, "_r31_global", None)
        if action is not None:
            if (action.capability is not capability or
                    action.operator_sha256 != mechanics.decoder.operator_sha256):
                raise ValueError("A different R3.1 mechanical binding cannot reuse these factors")
            batch.r31_factor_hits = getattr(batch, "r31_factor_hits", 0) + 1
            return action
    action = build_r3_global(mechanics, capability, partition_unity_basis(mechanics))
    if reuse:
        mechanics._r31_global = action
        batch.r31_factor_builds = getattr(batch, "r31_factor_builds", 0) + 1
    return action


def bind_balance(batch, carrier, physics):
    """Retain the device copy only for the lifetime of the existing resident entry."""

    if not hasattr(carrier, "_r3_balance"):
        mechanics = carrier.blocks
        coarse = _host_action(batch, mechanics)
        carrier._r3_balance = DeviceBalance(physics, mechanics, coarse, batch.device)
    return carrier._r3_balance


def correction_energy(operator, residual, motion):
    """Signed change in squared A error, relative to the supplied starting point."""
    return ((operator(motion) - 2 * residual) * motion).sum(dim=-1)


def relative_norm(value, reference):
    """Scale both operands by the peak reference component, rejecting undefined ratios."""
    if value.dtype != torch.float64 or reference.dtype != torch.float64 or value.shape != reference.shape:
        raise ValueError("R3 relative norms need aligned FP64 rows")
    scale = reference.abs().amax(dim=1, keepdim=True)
    if not bool(torch.all(torch.isfinite(scale) & (scale > 0))):
        raise ValueError("No relative metric for an absent or zero reference")
    return torch.linalg.vector_norm(value / scale, dim=1) / torch.linalg.vector_norm(reference / scale, dim=1)
