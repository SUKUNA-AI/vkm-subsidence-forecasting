"""R3.2 amplitude supervision on a fixed ray. No selection or solver updates."""

from decimal import Decimal, localcontext
import math

import numpy as np
import torch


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
    return dict(s=s, target=target, mask=mask, z=z, share=share, solved=solved), alpha


def _binary_integer(value):
    """Exact binary64 coefficient in units of 2**-1074."""
    numerator, denominator = float(value).as_integer_ratio()
    return numerator << (1075 - denominator.bit_length())


def _exact_row(matrix, h, r, rc, alpha, s0):
    """Exact integer CSR products, then a wide-exponent scalar evaluation.

    In units B=2**1074, inputs are scaled by B, Ah by B² and A.T Ah
    by B³. Neither a normalized direction nor an intermediate adjoint
    needs to be representable. Store only one sparse row and O(n) vectors.
    """
    h = list(map(_binary_integer, h))
    adjoint = [0] * len(h)
    image2 = 0
    for i in range(len(h)):
        start, stop = matrix.indptr[i:i + 2]
        columns = matrix.indices[start:stop]
        entries = [_binary_integer(v) for v in matrix.data[start:stop]]
        y = sum(a * h[j] for j, a in zip(columns, entries, strict=True))
        if y:
            image2 += y * y
            for j, a in zip(columns, entries, strict=True):
                adjoint[j] += a * y
    if not image2:
        raise FloatingPointError("Unresolved exact R3.2 amplitude image")
    rc2 = sum(_binary_integer(x)**2 for x in rc)
    r2 = sum(_binary_integer(x)**2 for x in r)
    with localcontext() as ctx:
        ctx.prec = 100
        unit = Decimal(1 << 1074)
        yn = Decimal(image2).sqrt() / (unit * unit)
        rn = Decimal(rc2).sqrt() / unit
        w = Decimal(rc2) / Decimal(r2)
        s = yn / rn
        alpha, s0 = Decimal(float(alpha)), Decimal(float(s0))
        target = alpha * s
        gap = abs(1 - alpha) * s / (s0 + min(s, target))
        # log1p(gap) differs from gap by less than gap²/2. Keep the
        # exponent for tiny arguments until after the transpose product.
        magnitude = gap if gap < Decimal("1e-45") else (1 + gap).ln()
        z = magnitude if alpha <= 1 else -magnitude
        root = (1 + z*z).sqrt()
        loss = w * z*z / (1 + root)
        factor = w * z / (root * yn * (yn + s0 * rn) * unit**3)
        gradient = [float(factor * a) for a in adjoint]
        values = [float(v) for v in (s, target, w, z, s / (s0 + s), loss)]
    if (not all(map(math.isfinite, values)) or not all(map(math.isfinite, gradient))
            or values[0] <= 0. or values[2] <= 0. or (alpha > 0 and values[1] <= 0.)):
        raise FloatingPointError("Unrepresentable exact R3.2 amplitude or gradient")
    return values, gradient


@torch.no_grad()
def _exceptional(stage, fine, direction, fields, alpha, s0):
    from scipy.sparse import csr_matrix

    factors = torch.stack((fields["w"], fields["z"].abs(), fields["s"], fields["share"],
                           direction.force_peak[:, 0], direction.size[:, 0]))
    extreme = ((factors < 2.**-192) | (factors > 2.**192)).any(0)
    # A rounded zero z is not evidence that the gradient vanishes.
    active = fields["mask"] & (fields["s"] > 0.) & (alpha[:, 0] != 1.)
    rows, = torch.nonzero(active & extreme, as_tuple=True)
    if not rows.numel():
        return rows, None, None
    matrix = csr_matrix(stage.matrix, dtype=np.float64, copy=False)
    if not matrix.has_canonical_format:
        matrix = matrix.copy()
        matrix.sum_duplicates()
    inputs = torch.stack((fine[rows], stage.residual[rows], stage.seed.remaining[rows]), 1).cpu().numpy()
    results = [_exact_row(matrix, *vectors, coefficient, s0)
               for vectors, coefficient in zip(inputs, alpha[rows, 0].tolist(), strict=True)]
    values, gradients = map(fine.new_tensor, zip(*results, strict=True))
    return rows, values, gradients


def amplitude_face(stage, fine, direction, choices, s0, weight, *, return_extreme=False):
    """w times unit pseudo-Huber. Keep masked rows in the batch denominator."""
    fields, alpha = _labels(stage, fine, direction, choices, s0)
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
    rows, values, gradient = _exceptional(stage, fine, direction, fields, alpha, s0)
    if rows.numel():
        for i, key in enumerate(("s", "target", "w", "z", "share")):
            fields[key] = fields[key].index_copy(0, rows, values[:, i])
        # Replay the first differential only. The exact action has already
        # accounted for the full transpose, including off-direction columns.
        delta = fine[rows] - fine[rows].detach()
        replay = values[:, -1:] + (gradient * delta).sum(1, keepdim=True)
        loss = loss.index_copy(0, rows, replay)
    if return_extreme:
        return loss[:, 0], fields, rows, gradient
    return loss[:, 0], fields
