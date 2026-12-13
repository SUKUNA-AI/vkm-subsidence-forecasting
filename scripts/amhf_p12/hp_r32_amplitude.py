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
    with np.errstate(under="ignore"):
        scaled = np.ldexp(h, -exponent)
    if not np.array_equal(h, np.ldexp(scaled, exponent)):
        # This optional sign check cannot certify the original direction.
        # Fatal selector reasons have already been rejected by check_choices.
        return False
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


@torch.no_grad()
def extreme_rows(direction, fields):
    """Reserve exponent headroom for w, slope, share and the force conversion."""
    z = fields["z"]
    factors = torch.stack((fields["w"], z.abs(), fields["share"],
                           direction.force_peak[:, 0], direction.size[:, 0]))
    # Four factors of 2**192 leave room for the norm and row reductions.
    extreme = ((factors < 2.**-192) | (factors > 2.**192)).any(0)
    return torch.nonzero(fields["mask"] & (z != 0.) & extreme, as_tuple=True)[0]


@torch.no_grad()
def extreme_scale(direction, fields, rows, s0):
    """Return a lifted force unit and the signed multiplier of A.T @ unit.

    Collect exponents before multiplying. Even w*z or share/size alone
    may be outside FP64 when the final gradient is representable.
    """
    z = fields["z"][rows, None]
    s = fields["s"][rows, None]
    scale = s.clamp_min(s0)
    denom = s / scale + torch.full_like(s, s0) / scale
    lift = 1. if direction.lift is None else direction.lift[rows]
    unit = direction.force_unit[rows] * lift
    w, we = torch.frexp(fields["w"][rows, None])
    slope, ze = torch.frexp(z / torch.sqrt(1. + z.square()))
    sm, se = torch.frexp(s)
    ref, re = torch.frexp(scale)
    size, he = torch.frexp(direction.size[rows])
    peak, pe = torch.frexp(direction.force_peak[rows] * lift)
    value = (w * slope * sm) / (ref * denom * size * peak * direction.force_norm[rows])
    mantissa, shift = torch.frexp(value)
    return unit, mantissa, shift + we + ze + se - re - he - pe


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
    z = fields["z"] + torch.log1p(change)
    square = torch.where(fields["mask"], z, 0.).square()
    loss = weight * (square / (torch.sqrt(1. + square) + 1.))
    valid = torch.isfinite(loss) & (fields["solved"] | (weight > 0.))
    if not bool(valid.all()):
        raise FloatingPointError("Unrepresentable R3.2 amplitude weight or loss")
    fields["z"] = z
    fields = {key: value[:, 0] for key, value in fields.items()}
    if fine.requires_grad and torch.is_grad_enabled():
        rows = extreme_rows(direction, fields)
        if rows.numel():
            # Keep the original value and replay its first differential.
            # Scale at the input, so backward applies A.T before any small
            # scalar. Eight power-of-two pieces cover the combined exponent
            # of six FP64 factors without materializing a zero or infinite ratio.
            unit, mantissa, shift = extreme_scale(direction, fields, rows, s0)
            part = torch.div(shift, 8, rounding_mode="trunc")
            power = torch.ldexp(torch.ones_like(mantissa), part)
            delta = (fine[rows] - fine[rows].detach()) * torch.ldexp(mantissa, shift - 7 * part)
            for _ in range(7):
                delta = delta * power
            image = _apply(stage.physics.operator, delta)
            increment = (unit * image).sum(1, keepdim=True)
            loss = loss.index_copy(0, rows, loss[rows].detach() + increment)
    return loss[:, 0], fields
