"""R3.2 direction loss and original residual loss on a fixed SPD stage.

For nonzero h, the direction loss is the mean of 1-cos(rc, Ah) and
1-cos(rc, h), scaled by ||rc||²/||r||². The latter cosine is signed work
normalized by the force and displacement norms. The guarded loss is q² in
the original Euclidean norm, evaluated after adding the actual rounded step.
The represented operator can differ from its transpose at FP64 precision.

With amplitude=(s0, lambda_amp), the third component is
w * z²/(sqrt(1+z²)+1), w=||rc||²/||r||². For s=||Ah||/||rc||,
z=log1p(s/s0)-log1p(t/s0), t=stop_gradient(alpha*s). On a fixed
teaching face with y=Ah nonzero, its fine gradient is
w * z/sqrt(1+z²) * A.T (y/||y||) / (||y|| + s0 ||rc||).
Its inner product with h is w * z/sqrt(1+z²) * s/(s+s0).
The selected target is held fixed only here. The certified component
still differentiates the selected coefficient and its backoff.
"""

from dataclasses import dataclass

import numpy as np
import torch

from scripts.amhf_p12.hp_r3_objective import _apply, _normalization, _rows
from scripts.amhf_p12.hp_r32_amplitude import (
    amplitude_config, amplitude_face, check_choices, extreme_rows, extreme_scale,
)


def _dot(left, right):
    return (left * right).sum(1, keepdim=True)


def _adjoint(operator, rows):
    if isinstance(operator, torch.Tensor):
        return _apply(operator.T, rows)
    return _apply(operator.transpose, rows)


def _peak(rows):
    peak = rows.detach().abs().amax(1, keepdim=True)
    return torch.where(peak > 0., peak, 1.)


def _unit(bounded):
    norm = torch.linalg.vector_norm(bounded, dim=1, keepdim=True)
    return bounded / torch.where(norm > 0., norm, 1.), norm


def _rescale(value, numerator, denominator, *, ordinary=False):
    """Multiply by a detached ratio, even when only the product fits FP64."""
    ratio = numerator / denominator
    if ordinary:
        return value * ratio
    regular = torch.isfinite(ratio) & (ratio >= torch.finfo(ratio.dtype).tiny)
    # Split the exponent so that zero increments stay zero and gradients
    # through the ordinary rows never encounter an infinite multiplier.
    n, ne = torch.frexp(numerator)
    d, de = torch.frexp(denominator)
    shift = (ne - de) // 2
    first = torch.where(regular, 1., torch.ldexp(n / d, shift))
    second = torch.where(regular, ratio, torch.ldexp(torch.ones_like(d), ne - de - shift))
    return (value * first) * second


@dataclass(frozen=True)
class _Stage:
    operator: object
    peak: torch.Tensor
    norm2: torch.Tensor
    remaining: torch.Tensor
    remaining_unit: torch.Tensor
    remaining_norm: torch.Tensor

    @property
    def weight(self):
        return self.remaining_norm.square() / self.norm2


@torch.no_grad()
def _inputs(stage, fine):
    r, dc, rc = stage.residual, stage.seed.displacement, stage.seed.remaining
    _rows(r, dc, fine, rc, stage.load, stage.start)
    if not all(bool(torch.isfinite(row).all())
               for row in (r, dc, fine, rc, stage.load, stage.start)):
        raise FloatingPointError("Nonfinite R3.2 stage or fine direction")
    peak, norm2 = _normalization(r)
    remaining = rc / peak
    rc_peak = _peak(remaining)
    unit, norm = _unit(remaining / rc_peak)
    return _Stage(stage.physics.operator, peak, norm2, remaining, unit, norm * rc_peak)


@dataclass(frozen=True)
class _Direction:
    size: torch.Tensor
    motion: torch.Tensor
    force_peak: torch.Tensor
    force: torch.Tensor
    motion_unit: torch.Tensor
    force_unit: torch.Tensor
    motion_norm: torch.Tensor
    force_norm: torch.Tensor
    lift: torch.Tensor | None

    def adjoint(self, operator, dual, rows):
        peak = self.force_peak[rows]
        if self.lift is None:
            return _adjoint(operator, dual) / peak
        lift = self.lift[rows]
        return _adjoint(operator, dual * lift) / (peak * lift)

    def native_increment(self, data, fine, rows, alpha, ray=None):
        """First differential of alpha*h when the physical unit ratio overflows.

        Insert alpha at the input, so the reverse pass never propagates
        ||r||_inf / ||A motion||_inf as a standalone multiplier.
        """
        h = fine[rows]
        delta = (h - h.detach()) * alpha
        lift = self.lift[rows]
        image = _apply(data.operator, delta * lift) / (self.force_peak[rows] * lift)
        motion, force = self.motion[rows].detach(), self.force[rows].detach()
        if ray is None:
            relative = -_dot(force, image) / _dot(force, force)
        else:
            # Differentiate numerator and denominator on the chosen face.
            test = torch.where(ray.residual_fit, force, motion)
            change = torch.where(ray.residual_fit, image, delta)
            dn = _dot(data.remaining[rows], change)
            dd = _dot(test, image) + _dot(force, change)
            relative = (ray.fraction * dn - ray.fit.detach() * dd) / ray.denominator.detach() / ray.selected
        return delta + motion * relative


def _direction(data, fine):
    # Independent row units keep both cosines and the ray fit insensitive to
    # very small or very large proposal amplitudes.
    size = _peak(fine)
    motion = fine / size
    image = _apply(data.operator, motion)
    force_peak = _peak(image)
    force = image / force_peak
    motion_unit, motion_norm = _unit(motion)
    force_unit, force_norm = _unit(force)
    valid = torch.isfinite(force_norm) & ((force_norm > 0.) | (motion_norm == 0.))
    # Check both conversion factors at the existing validation barrier.
    # Backprop divides by force_peak before applying A.T, while the
    # independent adjoint multiplies first. Leave headroom for both.
    ratio = force_peak / data.peak
    tiny = torch.finfo(ratio.dtype).tiny
    ordinary = (ratio >= tiny) & (ratio <= 1. / tiny) & (force_peak >= 2.**-900) & (force_peak <= 2.**900)
    lift = None
    if not bool((valid & ordinary).all()):
        if not bool(valid.all()):
            raise FloatingPointError("Unresolved R3.2 image of a nonzero direction")
        lift = torch.ones_like(force_peak)
        lift[force_peak < 2.**-900] = 2.**512
        lift[force_peak > 2.**900] = 2.**-512
        force = _apply(data.operator, motion * lift) / (force_peak * lift)
        force_unit, force_norm = _unit(force)
        if not bool((torch.isfinite(force_norm) & ((force_norm > 0.) | (motion_norm == 0.))).all()):
            raise FloatingPointError("Unresolved scaled R3.2 image")
    return _Direction(size, motion, force_peak, force, motion_unit, force_unit, motion_norm, force_norm, lift)


def standalone_action(stage, fine):
    """Return h * ||rc||/||Ah|| in native displacement units, zero on null rows.

    This independent proposal has no anchor addition or safety acceptance.
    """
    data = _inputs(stage, fine)
    direction = _direction(data, fine)
    active, = torch.nonzero(((direction.force_norm > 0.) & (data.remaining_norm > 0.))[:, 0], as_tuple=True)
    result = fine * 0.
    if active.numel():
        length = data.remaining_norm[active] / direction.force_norm[active]
        action = _rescale(direction.motion[active] * length, data.peak[active], direction.force_peak[active],
                          ordinary=direction.lift is None)
        if direction.lift is not None and action.requires_grad:
            alpha = action.detach().abs().amax(1, keepdim=True) / direction.size[active]
            action = action.detach() + direction.native_increment(data, fine, active, alpha)
        result = result.index_copy(0, active, action)
    if not bool(torch.isfinite(result).all()):
        raise FloatingPointError("Unrepresentable R3.2 standalone action")
    return result


@torch.no_grad()
def _select(stage, fine):
    from vkm_world.representations.world0.r32_ray import is_fatal_ray_reason, select_ray

    args = (stage.load, stage.start, stage.residual, stage.seed.displacement, stage.seed.remaining, fine)
    host_rows = torch.stack(args).detach().cpu().numpy()
    choices = []
    for i, row in enumerate(host_rows.transpose(1, 0, 2)):
        choice = select_ray(stage.matrix, *row)
        if is_fatal_ray_reason(getattr(choice, "reason", "")):
            raise ArithmeticError(f"Fatal R3.2 ray at row {i}: {choice.reason}")
        choices.append(choice)
    return choices


@dataclass(frozen=True)
class _Ray:
    rows: torch.Tensor
    residual_fit: torch.Tensor
    fraction: torch.Tensor
    denominator: torch.Tensor
    fit: torch.Tensor
    selected: torch.Tensor
    alpha: torch.Tensor


def _ray(data, direction, choices):
    indices = [i for i, choice in enumerate(choices) if choice.alpha > 0.]
    if not indices:
        return None
    selected = [choices[i] for i in indices]
    rows = torch.tensor(indices, device=direction.motion.device, dtype=torch.long)
    # A1 can back off from min(alpha_r, w/k) after a free-energy veto.
    # Compare before backoff. Distinct subnormal caps may round to the same
    # fraction. A tie belongs to alpha_r, the first operand of min().
    residual_fit = [
        choice.alpha_r <= choice.alpha_energy if getattr(choice, "alpha_energy", None) is not None
        else choice.alpha == choice.fraction * choice.alpha_r for choice in selected
    ]
    free = torch.tensor(residual_fit, device=rows.device)[:, None]
    fraction = direction.motion.new_tensor([choice.fraction for choice in selected])[:, None]
    alpha = direction.motion.new_tensor([choice.alpha for choice in selected])[:, None]
    motion, force, rc = direction.motion[rows], direction.force[rows], data.remaining[rows]
    numerator = torch.where(free, _dot(rc, force), _dot(rc, motion))
    denominator = torch.where(free, _dot(force, force), _dot(motion, force))
    fit = fraction * (numerator / denominator)
    coefficient = _rescale(alpha * direction.size[rows], direction.force_peak[rows], data.peak[rows],
                           ordinary=direction.lift is None)
    return _Ray(rows, free, fraction, denominator, fit, coefficient, alpha)


@torch.no_grad()
def _cold_start(data, direction):
    cold, = torch.nonzero(((direction.motion_norm == 0.) & (data.remaining_norm > 0.))[:, 0], as_tuple=True)
    unit = data.remaining_unit[cold]
    if not cold.numel():
        return cold, unit
    # The affine branch uses ||A rc_hat|| for the reference length
    # and A.T rc_hat for the slope of the force alignment term.
    image = _apply(data.operator, unit)
    adjoint = _adjoint(data.operator, unit)
    peak = _peak(torch.maximum(image.abs(), adjoint.abs()))
    _, norm = _unit(image / peak)
    slope = (adjoint / peak) + norm * unit
    slope = _rescale((-.5 * (data.remaining_norm[cold] / data.norm2[cold])) * slope, peak, data.peak[cold])
    return cold, slope


def _guard_force(stage, fine, choices):
    guard = fine.new_tensor(np.stack([choice.guard for choice in choices]))
    actual = (stage.start + guard) - stage.start
    return guard, _apply(stage.physics.operator, actual)


def _check_finite(*rows):
    if not all(bool(torch.isfinite(row).all()) for row in rows):
        raise FloatingPointError("Nonfinite R3.2 motion, objective or derivative")


def amplitude_terms(stage, fine, choices, s0):
    """Rows include ||rc||²/||r||², without lambda_amp. Reuse supplied decisions."""
    data = _inputs(stage, fine)
    return amplitude_face(stage, fine, _direction(data, fine), choices, s0, data.weight)


@torch.no_grad()
def amplitude_derivative(stage, fine, choices, s0):
    """Explicit gradient including w, excluding lambda_amp. Hold the target fixed."""
    data = _inputs(stage, fine)
    return _amplitude_gradient(stage, fine, _direction(data, fine), choices, s0, data.weight)


def _amplitude_gradient(stage, fine, direction, choices, s0, weight):
    # y = Ah, s = ||y||/||rc||. For fixed t, dz/dh = A.T y_hat / (||y|| + s0 ||rc||).
    # Factor out the force peak as in the angular derivative. The remaining
    # scalar is (s/(s+s0)) / (||force|| * ||h||_inf).
    _, diag = amplitude_face(stage, fine, direction, choices, s0, weight)
    gradient = torch.zeros_like(fine)
    active = diag["mask"] & (diag["z"] != 0.)
    extreme = extreme_rows(direction, diag)
    if extreme.numel():
        unit, mantissa, shift = extreme_scale(direction, diag, extreme, s0)
        dual, exponent = torch.frexp(_adjoint(stage.physics.operator, unit))
        gradient[extreme] = torch.ldexp(dual * mantissa, exponent + shift)
        active[extreme] = False
    rows, = torch.nonzero(active, as_tuple=True)
    if rows.numel():
        z = diag["z"][rows, None]
        slope = weight[rows] * (z / torch.sqrt(1. + z.square()))
        dual = direction.adjoint(stage.physics.operator, direction.force_unit[rows], rows)
        factor = diag["share"][rows, None] / direction.force_norm[rows]
        gradient[rows] = _rescale(dual * slope, factor, direction.size[rows])
    _check_finite(gradient)
    return gradient


def r32_bundle(stage, fine, *, decisions=None, amplitude=None):
    """Return (result, terms), optionally appending the actual row selections."""
    if decisions is not None and not isinstance(decisions, list):
        raise TypeError("decisions must be a list or None")
    amplitude_config(amplitude)
    data = _inputs(stage, fine)
    direction = _direction(data, fine)
    choices = _select(stage, fine)
    raw = stage.seed.displacement + fine

    cos_force = _dot(data.remaining_unit, direction.force_unit)
    cos_work = _dot(data.remaining_unit, direction.motion_unit)
    # Cut the cosine graph on null rows before injecting the cold-start slope.
    cosine_mean = torch.where(direction.motion_norm > 0., .5 * (cos_force + cos_work), 0.)
    orientation = data.weight * (1. - cosine_mean)
    cold, slope = _cold_start(data, direction)
    orientation = orientation.index_add(0, cold, _dot(fine[cold], slope))

    guard, applied = _guard_force(stage, fine, choices)
    error = (applied - stage.residual) / data.peak
    ray = _ray(data, direction, choices)
    if ray is not None:
        row = ray.rows
        scale = ray.selected + (ray.fit - ray.fit.detach())
        force = scale * direction.force[row]
        # Snap the forward values to the A1 decision. The replay holds
        # discrete branch decisions and rounding fixed for differentiation.
        error = error.index_add(0, row, force - force.detach())
        if direction.lift is None:
            motion = scale * direction.motion[row]
            increment = (motion - motion.detach()) * (data.peak[row] / direction.force_peak[row])
        else:
            increment = direction.native_increment(data, fine, row, ray.alpha, ray)
        guard = guard.index_add(0, row, increment)
    residual = _dot(error, error) / data.norm2 + fine[:, :1] * 0.
    guard = guard + fine * 0.
    scales = fine.new_tensor([(choice.alpha, 1.) for choice in choices])
    _check_finite(orientation, residual, raw, guard, scales)
    terms = orientation[:, 0], residual[:, 0]
    total = .5 * (terms[0] + terms[1])
    if amplitude is not None:
        s0, weight = amplitude
        amp, _ = amplitude_face(stage, fine, direction, choices, s0, data.weight)
        terms += (amp,)
        total = total + weight * amp
        _check_finite(total)
    if decisions is not None:
        decisions.extend(choices)
    return (total, raw, guard, scales), terms


def r32_objective(stage, fine):
    """Return row loss, historical raw increment, guarded increment and detached scales."""
    result, _ = r32_bundle(stage, fine)
    return result


def component_values(stage, fine):
    """Return the two unweighted row losses, direction and guarded residual."""
    _, terms = r32_bundle(stage, fine)
    return terms


@torch.no_grad()
def r32_derivative(stage, fine, *, decisions=None, amplitude=None):
    """Unweighted fine gradients. Pass the bundle's choices to avoid reselecting."""
    amplitude_config(amplitude)
    data = _inputs(stage, fine)
    direction = _direction(data, fine)
    choices = _select(stage, fine) if decisions is None else decisions
    if decisions is not None:
        check_choices(choices, len(fine))
    cold, slope = _cold_start(data, direction)
    orient_gradient = torch.zeros_like(fine).index_copy_(0, cold, slope)
    regular, = torch.nonzero(((direction.motion_norm > 0.) & (data.remaining_norm > 0.))[:, 0], as_tuple=True)
    if regular.numel():
        unit = data.remaining_unit[regular]
        hu, fu = direction.motion_unit[regular], direction.force_unit[regular]
        work_tangent = (unit - _dot(unit, hu) * hu) / direction.motion_norm[regular]
        force_tangent = (unit - _dot(unit, fu) * fu) / direction.force_norm[regular]
        force_tangent = direction.adjoint(data.operator, force_tangent, regular)
        gradient = (-.5 * data.weight[regular] * (work_tangent + force_tangent)) / direction.size[regular]
        orient_gradient.index_copy_(0, regular, gradient)

    guard_gradient = torch.zeros_like(fine)
    ray = _ray(data, direction, choices)
    if ray is not None:
        _, applied = _guard_force(stage, fine, choices)
        row = ray.rows
        error = (applied[row] - stage.residual[row]) / data.peak[row]
        dual = 2 * error / data.norm2[row]
        rc = data.remaining[row]
        force = direction.force[row]
        free_dual = ray.fraction * rc - 2 * ray.fit * force
        ray_dual = torch.where(ray.residual_fit, free_dual, direction.motion[row])
        direct, ray_adjoint = direction.adjoint(
            data.operator, torch.cat((dual, ray_dual)), row.repeat(2)).chunk(2)
        # d(h.T A h)/dh = (A + A.T) h on the energy face.
        energy_slope = ray.fraction * rc - ray.fit * (force + ray_adjoint)
        fit_gradient = torch.where(ray.residual_fit, ray_adjoint, energy_slope) / ray.denominator
        gradient = (ray.selected * direct + _dot(dual, direction.force[row]) * fit_gradient) / direction.size[row]
        guard_gradient.index_copy_(0, row, gradient)
    _check_finite(orient_gradient, guard_gradient)
    terms = orient_gradient, guard_gradient
    if amplitude is not None:
        terms += (_amplitude_gradient(stage, fine, direction, choices, amplitude[0], data.weight),)
    return terms
