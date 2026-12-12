"""R3.1 single-ray TRAIN objective on a fixed SPD operator, before any safety veto."""

import torch

from scripts.amhf_p12.hp_r3_objective import _apply, _normalization, _rows


def _binary_rows(rows):
    # Bound the individual forces before either dot product, including subnormals.
    exponent = torch.frexp(rows.abs().amax(dim=1, keepdim=True)).exponent
    return torch.ldexp(rows, -exponent), exponent


@torch.no_grad()
def _fit(image, remaining):
    """Minimize ||remaining - alpha * image|| on the nonnegative ray."""
    if not bool(torch.isfinite(image).all() & torch.isfinite(remaining).all()):
        raise FloatingPointError("Nonfinite R3.1 image or anchor residual")
    v, ve = _binary_rows(image)
    rc, re = _binary_rows(remaining)
    dot = (rc * v).sum(1, keepdim=True)
    square = v.square().sum(1, keepdim=True)
    # A positive numerator implies a nonzero image. Never divide on the
    # inactive face, including the zero direction at initialization.
    active, = torch.nonzero(dot[:, 0] > 0, as_tuple=True)
    alpha = torch.zeros_like(dot)
    fit = torch.ldexp(dot.index_select(0, active) / square.index_select(0, active),
                      (re - ve).index_select(0, active))
    if not bool((torch.isfinite(fit) & (fit > 0)).all()):
        raise FloatingPointError("Unrepresentable positive R3.1 ray coefficient")
    alpha.index_copy_(0, active, fit)
    return torch.cat((alpha, torch.ones_like(alpha)), dim=1)


def _log_relative_square(error, peak, norm2):
    # A common unit keeps the log finite even when q_raw**2 would overflow.
    # Treat the unit as fixed: the identity holds for any positive unit.
    unit = torch.maximum(peak, error.detach().abs().amax(1, keepdim=True))
    square = (error / unit).square().sum(1, keepdim=True)
    relative = square / norm2
    return torch.where(unit == peak, torch.log1p(relative),
                       ((peak / unit).square() + relative).log() + 2 * (unit.log() - peak.log()))


def r31_objective(operator, rhs, anchor, fine, remaining):
    """Return row losses, raw, trial and detached [alpha, 1] for native FP64 rows.

    rhs is the nonzero stage residual r. The caller supplies the fixed anchor dc
    and remaining = r - A dc. Only the ray fit uses remaining as its target.
    Reapply A to the summed displacements for both terms of the loss.
    """
    _rows(rhs, anchor, fine, remaining)
    peak, norm2 = _normalization(rhs)
    scales = _fit(_apply(operator, fine.detach()), remaining)
    raw = anchor + fine
    alpha = scales[:, :1]
    # Mask before backpropagating through multiplication: for subnormal r
    # the incoming dual may overflow even though this branch is constant.
    trial = anchor + torch.where(alpha > 0, alpha * fine, 0.)
    raw_force, trial_force = _apply(operator, torch.cat((raw, trial))).chunk(2)
    log_raw = _log_relative_square(raw_force - rhs, peak, norm2)
    trial2 = ((trial_force - rhs) / peak).square().sum(1, keepdim=True) / norm2
    loss = .5 * (log_raw + trial2)
    if not bool(torch.isfinite(loss).all() & torch.isfinite(raw).all() & torch.isfinite(trial).all()):
        raise FloatingPointError("Nonfinite R3.1 motion or objective")
    return loss[:, 0], raw, trial, scales


@torch.no_grad()
def r31_derivative(operator, rhs, raw, guard, scales):
    """Return separate d(log1p(qraw²))/dh and d(qtrial²)/dh, without the halves.

    On a regular active ray the optimized residual is orthogonal to A h,
    so the derivative through alpha vanishes. At h=0 we choose the inactive
    branch with zero second contribution; no differentiability is implied.
    """
    _rows(rhs, raw, guard)
    if (scales.shape != (len(rhs), 2) or scales.dtype != rhs.dtype or scales.device != rhs.device
            or not bool(torch.isfinite(scales).all() & (scales[:, 0] >= 0).all() & (scales[:, 1] == 1).all())):
        raise ValueError("Expected finite FP64 [alpha >= 0, 1] for each R3.1 row")
    peak, norm2 = _normalization(rhs)
    raw_force, trial_force = _apply(operator, torch.cat((raw, guard))).chunk(2)
    error = raw_force - rhs
    # 2 e / (||r||² + ||e||²), in a common unit; never square physical norms.
    unit = torch.maximum(peak, error.abs().amax(1, keepdim=True))
    scaled = error / unit
    denom = (peak / unit).square() * norm2 + scaled.square().sum(1, keepdim=True)
    raw_dual = (2 * scaled / denom) / unit
    trial_error = torch.where(scales[:, :1] > 0, trial_force - rhs, 0.)
    trial_dual = (2 * (trial_error / peak) / norm2) / peak
    # A is symmetric; the fine-to-trial map multiplies by the fitted alpha.
    g_log1p, trial_action = _apply(operator, torch.cat((raw_dual, trial_dual))).chunk(2)
    g_trial2 = scales[:, :1] * trial_action
    if not bool(torch.isfinite(g_log1p).all() & torch.isfinite(g_trial2).all()):
        raise FloatingPointError("Nonfinite R3.1 derivative")
    return g_log1p, g_trial2
