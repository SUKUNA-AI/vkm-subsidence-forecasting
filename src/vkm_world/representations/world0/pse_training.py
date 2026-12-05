"""Original-coordinate loss for the one qualified structured model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .p03_neural import _torch_sparse
from .pse_decoder import finite_vector


@dataclass(frozen=True)
class LossReadback:
    value: torch.Tensor
    residual: torch.Tensor
    energy: torch.Tensor
    protected_goals: torch.Tensor
    total: torch.Tensor


class OriginalMechanicalObjective:
    """Keep A, protected modes and the deterministic seed outside the learned parameters."""

    def __init__(self, decoder, goals, *, device, residual_floor, energy_floor, goal_scale):
        require = (residual_floor, energy_floor, goal_scale)
        if not np.isfinite(require).all() or min(require) <= 0.:
            raise ValueError("Fixed positive floors and goal scale are required")
        n = decoder.matrix.shape[0]
        goals = np.asarray(goals, dtype=np.float64)
        if goals.ndim != 2 or goals.shape[1] != n or goals.shape[0] == 0 or not np.isfinite(goals).all():
            raise ValueError("Numerical goal rows must use the original constrained carrier")
        self.decoder = decoder
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.residual_floor = residual_floor
        self.energy_floor = energy_floor
        self.goal_scale = goal_scale
        diagonal = decoder.matrix.diagonal()
        if np.any(diagonal <= 0.):
            raise ValueError("Original mechanical loss requires positive scaling")
        self.inverse_scale = self.tensor(1. / np.sqrt(diagonal))
        self.goals = self.tensor(goals)
        self.matrix = _torch_sparse(decoder.matrix, device=self.device, dtype=torch.float64)
        self.lift = _torch_sparse(decoder.lift, device=self.device, dtype=torch.float64)
        self.protected = _torch_sparse(decoder.protected, device=self.device, dtype=torch.float64)
        self.lower = self.tensor(decoder.lower)
        self.cross = self.tensor((decoder.protected.T @ (decoder.matrix @ decoder.lift)).toarray())

    def tensor(self, values):
        return torch.tensor(values, dtype=torch.float64, device=self.device)

    def correction(self, coefficients, residual, global_seed=None):
        n, width = self.decoder.lift.shape
        if coefficients.shape != (width,) or coefficients.device != self.device:
            raise ValueError("Learned coefficients must use the bound packed coordinate carrier")
        r = finite_vector(residual, n, "Original numerical teacher residual")
        deterministic = self.decoder.components(r, np.zeros(width), global_seed=global_seed).value
        if not np.any(r):
            return self.tensor(deterministic)
        coefficient = coefficients.to(torch.float64)[:, None]
        nominal = torch.sparse.mm(self.lift, coefficient)
        response = torch.cholesky_solve(self.cross @ coefficient, self.lower)
        learned = nominal - torch.sparse.mm(self.protected, response)
        return self.tensor(deterministic) + learned[:, 0]

    def __call__(self, coefficients, residual, teacher, *, global_seed=None):
        n = self.decoder.matrix.shape[0]
        r = finite_vector(residual, n, "Original teacher right hand side")
        reference = finite_vector(teacher, n, "Certified original operator teacher")
        a_reference = self.decoder.matrix @ reference
        if np.linalg.norm(a_reference - r) > 1e-10 * max(1., np.linalg.norm(r)):
            raise ValueError("Teacher failed its original-operator residual gate")
        reference_energy = float(reference @ a_reference)
        if reference_energy < 0.:
            raise ValueError("Expected SPD mechanical energy on the realized teacher")
        value = self.correction(coefficients, r, global_seed=global_seed)
        r_scaled = self.tensor(r) * self.inverse_scale
        defect = torch.sparse.mm(self.matrix, value[:, None])[:, 0] * self.inverse_scale - r_scaled
        residual_loss = (defect @ defect) / (r_scaled @ r_scaled).clamp_min(self.residual_floor**2)
        error = value - self.tensor(reference)
        energy_loss = (error @ torch.sparse.mm(self.matrix, error[:, None])[:, 0]).clamp_min(0.) / max(
            reference_energy, self.energy_floor**2,
        )
        goals = (self.goals @ error).square().mean() / self.goal_scale**2
        total = residual_loss + 0.1 * energy_loss + 0.1 * goals
        return LossReadback(value, residual_loss, energy_loss, goals, total)
