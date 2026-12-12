"""Opt-in R3 step on the original SPD operator. No teacher or safety veto in the loss."""

import torch

from scripts.amhf_p12.deterministic_csr import csr_rows


def _rows(rhs, *motions):
    if (rhs.ndim != 2 or not rhs.numel() or any(
            x.shape != rhs.shape or x.dtype != torch.float64 or x.device != rhs.device
            for x in (rhs, *motions))):
        raise ValueError("Expected matching nonempty native FP64 rows")


def _apply(operator, rows):
    result = operator(rows) if callable(operator) else rows @ operator.T
    _rows(rows, result)
    return result


def _normalization(rhs):
    # Dividing first avoids overflow/underflow of squared physical forces.
    peak = rhs.abs().amax(1, keepdim=True)
    if not bool((torch.isfinite(peak) & (peak > 0)).all()):
        raise ValueError("A relative residual requires finite nonzero RHS rows. Handle solved rows separately")
    return peak, (rhs / peak).square().sum(1, keepdim=True)


@torch.no_grad()
def _fit(operator, rhs, protected, fine, coarse):
    from scripts.amhf_p12.sparse_train import _scales_from_images

    def shift(peak):
        # Exact binary rescaling only outside the ordinary range. Leave
        # headroom for norms and the rank-two solve. Zero rays stay zero.
        exponent = torch.frexp(peak).exponent
        return exponent - exponent.clamp(-128, 128)

    ap, af, ag = _apply(operator, torch.cat((protected, fine, coarse))).chunk(3)
    residual = rhs - ap
    images = torch.stack((af, ag), 1)
    force = shift(residual.abs().amax(1, keepdim=True))
    magnitude = shift(images.abs().amax(2))
    fit = _scales_from_images(torch.ldexp(residual, -force), torch.ldexp(images, -magnitude[..., None]))
    return torch.ldexp(torch.ldexp(fit, force), -magnitude)


def r3_objective(operator, rhs, protected, fine, coarse):
    """Return row losses, raw and NNLS motions, and [fine, coarse] multipliers.

    rhs is the stage residual r. fine already contains l + H delta. Only the
    minimized Euclidean residual has the envelope derivative with fixed scales.
    At a rank or support transition use the selected face, without claiming
    differentiability of the optimizer or of other metrics there.
    """
    _rows(rhs, protected, fine, coarse)
    peak, norm2 = _normalization(rhs)
    scales = _fit(operator, rhs, protected, fine, coarse)
    raw = protected + coarse + fine
    guarded = protected + scales[:, :1] * fine + scales[:, 1:] * coarse
    # Reapply A to the actual summed motions, including the protected part.
    errors = (_apply(operator, torch.cat((raw, guarded))).view(2, *rhs.shape) - rhs) / peak
    loss = .5 * errors.square().sum((0, 2)) / norm2[:, 0]
    if not bool(torch.isfinite(loss).all() & torch.isfinite(scales).all()):
        raise FloatingPointError("Nonfinite R3 motion or residual")
    return loss, raw, guarded, scales


@torch.no_grad()
def r3_derivative(operator, rhs, raw, guarded, scales):
    """Independent FP64 d(loss.sum())/d(fine, coarse) for a fixed SPD operator."""
    _rows(rhs, raw, guarded)
    if (scales.shape != (len(rhs), 2) or scales.dtype != rhs.dtype or scales.device != rhs.device
            or not bool((torch.isfinite(scales) & (scales >= 0)).all())):
        raise ValueError("Expected two finite nonnegative FP64 scales per row")
    peak, norm2 = _normalization(rhs)
    raw_force, guard_force = _apply(operator, torch.cat((raw, guarded))).chunk(2)
    raw_error = (raw_force - rhs) / peak
    guard_error = (guard_force - rhs) / peak
    dual = (raw_error[:, None] + scales[..., None] * guard_error[:, None]) / norm2[:, None]
    gradients = _apply(operator, (dual / peak[:, None]).flatten(0, 1)).reshape_as(dual)
    if not bool(torch.isfinite(gradients).all()):
        raise FloatingPointError("Nonfinite R3 derivative")
    return gradients.unbind(1)


def _absolute_action(operator, motions):
    """Bound dot-product cancellation using |A| |d| on the same support."""
    matrix = getattr(operator, "matrix", operator)
    if not isinstance(matrix, torch.Tensor):
        raise ValueError("Provide the original matrix or abs_operator for the energy certificate")
    if matrix.layout == torch.sparse_csr:
        return csr_rows(matrix.abs(), motions)
    return motions @ matrix.abs().T


def _energy_interval(motions, forces, rhs, absolute_forces):
    # For represented FP64 inputs, each term traverses at most n products
    # and additions in SpMV, then a dot product and the work subtraction.
    # Bound both the signed evaluation and rounding of the absolute majorant.
    # Extra margin covers rounding interval endpoints and gradual underflow.
    n = rhs.shape[1]
    eps = torch.finfo(rhs.dtype)
    k = 4 * n + 8
    gamma = k * eps.eps / (1 - k * eps.eps)
    energy = (motions * forces).sum(1) - 2 * (motions * rhs).sum(1)
    majorant = (motions.abs() * (absolute_forces + 2 * rhs.abs())).sum(1)
    radius = 2 * gamma * majorant + k * eps.tiny * (1 + motions.abs().sum(1))
    radius = torch.where((motions == 0).all(1), 0., radius)
    return energy, radius


@torch.no_grad()
def r3_diagnostics(operator, rhs, motion, *, parent_rhs):
    """Measure any final step against stage and parent forces, without invoking a veto."""
    _rows(rhs, motion, parent_rhs)
    peak, norm2 = _normalization(rhs)
    parent_peak, parent_norm2 = _normalization(parent_rhs)
    residual = rhs - _apply(operator, motion)
    q = torch.linalg.vector_norm(residual / peak, dim=1) / norm2[:, 0].sqrt()
    parent_ratio = torch.linalg.vector_norm(residual / parent_peak, dim=1) / parent_norm2[:, 0].sqrt()
    return dict(q=q, R=parent_ratio)


@torch.no_grad()
def r3_mechanical_choice(operator, rhs, guarded, anchor, *, parent_rhs, guarded_ok, anchor_ok,
                         abs_operator=None):
    """Choose a certified final motion after external physical checks, row by row.

    guarded_ok and anchor_ok are mandatory physical verdicts on these exact
    motions. An unresolved comparison keeps the certified anchor. A fallback
    row returns a zero placeholder and REQUIRES a classical solve by the caller.
    q and R measure the returned step only. Pass a cached |A| row action as
    abs_operator to avoid making a temporary copy of a sparse matrix.
    """
    _rows(rhs, guarded, anchor, parent_rhs)
    for mask in (guarded_ok, anchor_ok):
        if mask.shape != (len(rhs),) or mask.dtype != torch.bool or mask.device != rhs.device:
            raise ValueError("Physical checks require Boolean row masks on the operator device")
    motions = torch.cat((guarded, anchor))
    forces = _apply(operator, motions)
    absolute = (_absolute_action(operator, motions.abs()) if abs_operator is None
                else _apply(abs_operator, motions.abs()))
    energy, radius = _energy_interval(motions, forces, torch.cat((rhs, rhs)), absolute)
    finite = (torch.isfinite(energy) & torch.isfinite(radius) & (absolute >= 0).all(1)
              & torch.isfinite(forces).all(1) & torch.isfinite(motions).all(1))
    candidate_valid, anchor_valid = finite.chunk(2)
    eg, ea = energy.chunk(2)
    rg, ra = radius.chunk(2)
    certified = anchor_ok & anchor_valid & (ea + ra <= 0)
    use_guarded = certified & guarded_ok & candidate_valid & (eg + rg <= 0) & (eg + rg <= ea - ra)
    use_anchor = certified & ~use_guarded
    selected = torch.where(use_guarded[:, None], guarded, torch.where(use_anchor[:, None], anchor, 0.))
    diagnostics = r3_diagnostics(operator, rhs, selected, parent_rhs=parent_rhs)
    diagnostics.update(use_guarded=use_guarded, use_anchor=use_anchor, fallback=~certified,
                       guarded_energy=eg, anchor_energy=ea, guarded_radius=rg, anchor_radius=ra)
    return selected, diagnostics
