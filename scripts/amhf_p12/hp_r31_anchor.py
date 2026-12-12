"""R3.1 classical seed and post-seed force in native constrained coordinates.

Keep the material frame fixed. Neither the teacher nor a learned parameter is
allowed to participate in selecting the seed. The zero seed is the fallback
when the rounded classical displacement fails the R3 energy certificate.
"""
from dataclasses import dataclass

import torch

from scripts.amhf_p12.deterministic_csr import csr_rows
from scripts.amhf_p12.hp_r3_objective import _fit, _rows


@dataclass(frozen=True)
class ClassicalSeed:
    displacement: torch.Tensor
    image: torch.Tensor
    remaining: torch.Tensor
    weights: torch.Tensor
    energy_ok: torch.Tensor


class EnergyCheck:
    """One |A| per immutable resident operator. Reuse indices and row pointers."""

    def __init__(self, matrix):
        if (matrix.layout != torch.sparse_csr or matrix.dtype != torch.float64
                or matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]):
            raise ValueError("Expected the original square FP64 CSR operator")
        self.matrix = matrix
        indptr = matrix.crow_indices()
        self.absolute = torch.sparse_csr_tensor(
            indptr, matrix.col_indices(), matrix.values().abs(), size=matrix.shape,
            device=matrix.device, dtype=matrix.dtype)
        width = int((indptr[1:] - indptr[:-1]).max())
        self.k = 2 * (matrix.shape[0] + width + 4)
        scale = self.k * torch.finfo(torch.float64).eps
        if scale >= .25:
            raise ArithmeticError("Unresolved R3.1 energy reduction")
        self.gamma = scale / (1. - scale)

    def accepted(self, residual, motion, image):
        # Same conservative serial-depth bound as r3_mechanics.energy_certificate.
        mag = motion.abs()
        val = (motion * image).sum(1) - 2. * (residual * motion).sum(1)
        major = (mag * (csr_rows(self.absolute, mag) + 2. * residual.abs())).sum(1)
        floor = (4. * self.k * float.fromhex("0x1p-1074")) * (1. + mag.sum(1))
        bound = 2. * self.gamma * major + floor
        if not bool((torch.isfinite(val) & torch.isfinite(bound)).all()):
            raise ArithmeticError("Nonfinite R3.1 anchor energy")
        return (motion == 0.).all(1) | (torch.nextafter(val + bound, torch.full_like(val, torch.inf)) < 0.)


@torch.no_grad()
def classical_seed(balance, residual, start, anchor):
    _rows(residual, start, anchor.protected, anchor.local, anchor.global_extra)
    operator = balance.operator
    check = getattr(balance, "_r31_energy", None)
    if check is None:
        check = balance._r31_energy = EnergyCheck(operator.matrix)
    if check.matrix is not operator.matrix:
        raise ValueError("The fixed energy action belongs to a different operator")
    weights = _fit(operator, residual, anchor.protected, anchor.local, anchor.global_extra)
    # Match the proven R3 order, including rounding at the stage displacement.
    trial = anchor.protected + weights[:, :1] * anchor.local + weights[:, 1:] * anchor.global_extra
    d = (start + trial) - start
    ad = operator(d)
    passed = check.accepted(residual, d, ad)
    d = torch.where(passed[:, None], d, 0.)
    ad = torch.where(passed[:, None], ad, 0.)
    remaining = residual - ad
    if not bool(torch.isfinite(remaining).all() & torch.isfinite(weights).all()):
        raise FloatingPointError("Nonfinite R3.1 seed")
    return ClassicalSeed(d, ad, remaining, weights, passed)
