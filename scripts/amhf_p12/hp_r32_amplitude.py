"""R3.2 amplitude supervision on a fixed ray. No selection or solver updates."""

import math

import numpy as np
import torch

from scripts.amhf_p12.hp_r3_objective import _apply


_ZERO = {"INACTIVE_RAY", "NONPOSITIVE_RESIDUAL_SLOPE"}
_AMBIGUOUS = {"ZERO_RHS", "UNCHANGED_SEED", "NO_RESOLVED_RESIDUAL_GAIN",
              "GAIN_BELOW_ROUNDOFF", "ENERGY_SEARCH_EXHAUSTED"}


def _positive(value):
    if not isinstance(value, float) or not math.isfinite(value) or value <= 0.:
        raise ValueError("R3.2 s0 and lambda_amp must be positive finite floats")


def amplitude_config(amplitude):
    if amplitude is not None:
        if not isinstance(amplitude, tuple) or len(amplitude) != 2:
            raise ValueError("Expected (s0, lambda_amp) or None")
        for value in amplitude:
            _positive(value)


def check_choices(choices, count):
    from vkm_world.representations.world0.r32_ray import is_fatal_ray_reason

    if not isinstance(choices, (list, tuple)) or len(choices) != count:
        raise ValueError("Expected one R3.2 decision per row")
    for i, choice in enumerate(choices):
        reason = choice.reason
        if is_fatal_ray_reason(reason):
            raise ArithmeticError(f"Fatal R3.2 ray at row {i}: {reason}")
        if reason == "IMPROVED":
            valid = choice.policy in ("free", "energy") and 0. < choice.alpha < math.inf
        else:
            known = reason in _ZERO or reason in _AMBIGUOUS or reason == "FREE_ENERGY_REJECTED"
            valid = known and choice.policy == "fallback" and choice.alpha == 0.
        if not valid:
            raise ValueError(f"Unknown or inconsistent R3.2 decision at row {i}: {reason}")


def _negative_work(stage, fine, i):
    """Check energy slope at the surviving anchor, independently of w = rc.h.

    With skew or state rounding, w <= 0 alone need not exclude descent.
    Bound dot and matvec rounding by an absolute majorant. A tie or a sign
    inside this error budget supplies no amplitude label.
    """
    a = stage.matrix
    x = stage.start[i]
    anchor = (x + stage.seed.displacement[i]) - x
    h, r, c = torch.stack((fine[i], stage.residual[i], anchor)).detach().cpu().numpy()
    exponent = int(np.frexp(np.max(abs(h)))[1])
    scaled = np.ldexp(h, -exponent)
    if not np.array_equal(h, np.ldexp(scaled, exponent)):
        raise FloatingPointError("Unresolved R3.2 work normalization")
    h = scaled
    # h.(r-S c) = h.r - (h.A c + c.A h)/2, S=(A+A.T)/2.
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        work = h @ r - .5 * (h @ (a @ c) + c @ (a @ h))
        absolute = abs(a)
        bound = abs(h) @ abs(r) + .5 * (abs(h) @ (absolute @ abs(c)) + abs(c) @ (absolute @ abs(h)))
        fp = np.finfo(float)
        k = 8 * (len(h) + 2)
        error = k * (fp.eps * bound + fp.smallest_subnormal * (1. + abs(h).sum() + abs(c).sum()))
    if not np.isfinite(work) or not np.isfinite(error):
        raise FloatingPointError("Unresolved R3.2 energy slope")
    return bool(work < -error)


@torch.no_grad()
def _labels(stage, fine, direction, choices, s0):
    _positive(s0)
    check_choices(choices, len(fine))
    teach = [c.reason == "IMPROVED" or c.reason in _ZERO or
             (c.reason == "FREE_ENERGY_REJECTED" and _negative_work(stage, fine, i))
             for i, c in enumerate(choices)]
    mask = torch.tensor(teach, device=fine.device)[:, None]
    alpha = fine.new_tensor([c.alpha for c in choices])[:, None]

    rc = stage.seed.remaining
    peak = rc.abs().amax(1, keepdim=True)
    solved = peak == 0.
    inactive = solved | (direction.motion_norm == 0.)
    expected = torch.tensor([c.reason == "INACTIVE_RAY" for c in choices], device=fine.device)[:, None]
    if not torch.equal(inactive, expected):
        raise ValueError("R3.2 inactive decision disagrees with h or remaining residual")
    # At a solved anchor s is undefined. Report the inactive convention s=t=0
    # explicitly and never divide by zero. A cold h also has zero amplitude
    # derivative. Its startup signal belongs exclusively to orientation.
    peak = torch.where(solved, 1., peak)
    norm = torch.linalg.vector_norm(rc / peak, dim=1, keepdim=True)
    norm = torch.where(solved, 1., norm)
    # s = ||Ah|| / ||rc||. Only multiply bounded mantissas. Neither native
    # norm, nor an intermediate ratio of physical units, has to fit in FP64.
    hm, he = torch.frexp(direction.size)
    fm, fe = torch.frexp(direction.force_peak)
    rm, re = torch.frexp(peak)
    m, e = torch.frexp((hm * fm / rm) * (direction.force_norm / norm))
    m = torch.where(inactive, 0., m)
    s = torch.ldexp(m, e + he + fe - re)
    am, ae = torch.frexp(alpha)
    target = torch.ldexp(m * am, e + he + fe - re + ae)
    valid = (torch.isfinite(s) & (inactive | (s > 0.)) &
             torch.isfinite(target) & ((alpha == 0.) | (target > 0.)))
    if not bool(valid.all()):
        raise FloatingPointError("Unrepresentable R3.2 amplitude or target")

    # log((s0+s)/(s0+t)). Use (1-alpha)*s for close values, including
    # adjacent alphas. For a very wide ratio take logs before division.
    s0 = torch.full_like(s, s0)
    lower = torch.minimum(s, target)
    scale = lower.clamp_min(s0)
    denom = s0 / scale + lower / scale
    # Divide before multiplying so that a subnormal gap can be resolved
    # when s0 is also subnormal. For large alpha work relative to t.
    upper = torch.maximum(s, target)
    relative = (1. - alpha).abs() / alpha.clamp_min(1.)
    ratio = (upper / scale) * relative / denom
    log_relative = torch.log(torch.where(relative > 0., relative, 1.))
    wide = torch.log(upper.clamp_min(s0)) + log_relative - torch.log(scale) - torch.log(denom)
    magnitude = torch.where(torch.isfinite(ratio), torch.log1p(ratio), wide)
    z = torch.sign(1. - alpha) * magnitude
    scale = s.clamp_min(s0)
    share = (s / scale) / (s / scale + s0 / scale)
    return dict(s=s, target=target, mask=mask, z=z, share=share, solved=solved)


def amplitude_face(stage, fine, direction, choices, s0, weight):
    """w times unit pseudo-Huber. Keep masked rows in the batch denominator."""
    fields = _labels(stage, fine, direction, choices, s0)
    fields["w"] = weight
    norm = direction.force_norm
    base = torch.where(norm.detach() > 0., norm.detach(), 1.)
    share = fields["share"]
    # Hold the entire target fixed. At the current h the correction is
    # exactly zero. For any nearby h' on this fixed normalization it equals
    # log((s0+s(h'))/(s0+s(h))), including its full nonradial differential.
    change = share * ((norm - norm.detach()) / base)
    if fine.requires_grad and torch.is_grad_enabled():
        # If both h and s are tiny, backpropagating via h/size could lose
        # share * z to underflow before division by size. Scale at input.
        tiny = (share < 2.**-450) & (direction.size < 2.**-450)
        rows, = torch.nonzero(tiny[:, 0], as_tuple=True)
        if rows.numel():
            delta = (fine[rows] - fine[rows].detach()) * (share[rows] / direction.size[rows])
            lift = 1. if direction.lift is None else direction.lift[rows]
            image = _apply(stage.physics.operator, delta * lift) / (direction.force_peak[rows] * lift)
            slope = (direction.force_unit[rows].detach() * image).sum(1, keepdim=True)
            change = change.index_copy(0, rows, slope / base[rows])
    z = fields["z"] + torch.log1p(change)
    square = torch.where(fields["mask"], z, 0.).square()
    loss = weight * (square / (torch.sqrt(1. + square) + 1.))
    valid = torch.isfinite(loss) & (fields["solved"] | (weight > 0.))
    if not bool(valid.all()):
        raise FloatingPointError("Unrepresentable R3.2 amplitude weight or loss")
    fields["z"] = z
    return loss[:, 0], {key: value[:, 0] for key, value in fields.items()}
