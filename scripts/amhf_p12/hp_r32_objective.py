"""R3.2 direction loss and original residual loss on a fixed SPD stage.

For nonzero h, the direction loss is the mean of 1-cos(rc, Ah) and
1-cos(rc, h), scaled by ||rc||²/||r||². The latter cosine is signed work
normalized by the force and displacement norms. The guarded loss is q² in
the original Euclidean norm, evaluated after adding the actual rounded step.
The represented operator can differ from its transpose at FP64 precision.
"""

from dataclasses import dataclass

import numpy as np
import torch

from scripts.amhf_p12.hp_r3_objective import _apply, _normalization, _rows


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
    if not bool((torch.isfinite(force_norm) & ((force_norm > 0.) | (motion_norm == 0.))).all()):
        raise FloatingPointError("Unresolved R3.2 image of a nonzero direction")
    return _Direction(size, motion, force_peak, force, motion_unit, force_unit, motion_norm, force_norm)


def standalone_action(stage, fine):
    """Return h * ||rc||/||Ah|| in native displacement units, zero on null rows.

    This independent proposal has no anchor addition or safety acceptance.
    """
    data = _inputs(stage, fine)
    direction = _direction(data, fine)
    active, = torch.nonzero(((direction.force_norm > 0.) & (data.remaining_norm > 0.))[:, 0], as_tuple=True)
    result = fine * 0.
    if active.numel():
        size = data.peak[active] / direction.force_peak[active]
        length = data.remaining_norm[active] / direction.force_norm[active]
        result = result.index_copy(0, active, (direction.motion[active] * length) * size)
    if not bool(torch.isfinite(result).all()):
        raise FloatingPointError("Unrepresentable R3.2 standalone action")
    return result


@torch.no_grad()
def _select(stage, fine):
    from vkm_world.representations.world0.r32_ray import select_ray

    args = (stage.load, stage.start, stage.residual, stage.seed.displacement, stage.seed.remaining, fine)
    host_rows = torch.stack(args).detach().cpu().numpy()
    return [select_ray(stage.matrix, *row) for row in host_rows.transpose(1, 0, 2)]


@dataclass(frozen=True)
class _Ray:
    rows: torch.Tensor
    residual_fit: torch.Tensor
    fraction: torch.Tensor
    denominator: torch.Tensor
    fit: torch.Tensor
    selected: torch.Tensor


def _ray(data, direction, choices):
    indices = [i for i, choice in enumerate(choices) if choice.alpha > 0.]
    if not indices:
        return None
    selected = [choices[i] for i in indices]
    rows = torch.tensor(indices, device=direction.motion.device, dtype=torch.long)
    # A1 can back off from min(alpha_r, w/k) after a free-energy veto.
    residual_fit = [choice.alpha == choice.fraction * choice.alpha_r for choice in selected]
    free = torch.tensor(residual_fit, device=rows.device)[:, None]
    fraction = direction.motion.new_tensor([choice.fraction for choice in selected])[:, None]
    alpha = direction.motion.new_tensor([choice.alpha for choice in selected])[:, None]
    motion, force, rc = direction.motion[rows], direction.force[rows], data.remaining[rows]
    numerator = torch.where(free, _dot(rc, force), _dot(rc, motion))
    denominator = torch.where(free, _dot(force, force), _dot(motion, force))
    fit = fraction * (numerator / denominator)
    coefficient = (alpha * direction.size[rows]) * (direction.force_peak[rows] / data.peak[rows])
    return _Ray(rows, free, fraction, denominator, fit, coefficient)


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
    slope = ((-.5 * (data.remaining_norm[cold] / data.norm2[cold])) * slope) * (peak / data.peak[cold])
    return cold, slope


def _guard_force(stage, fine, choices):
    guard = fine.new_tensor(np.stack([choice.guard for choice in choices]))
    actual = (stage.start + guard) - stage.start
    return guard, _apply(stage.physics.operator, actual)


def _check_finite(*rows):
    if not all(bool(torch.isfinite(row).all()) for row in rows):
        raise FloatingPointError("Nonfinite R3.2 motion, objective or derivative")


def r32_bundle(stage, fine):
    """Return (result, terms) from a single detached ray selection per row."""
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
        motion = scale * direction.motion[row]
        # Snap the forward values to the A1 decision. The replay holds
        # discrete branch decisions and rounding fixed for differentiation.
        error = error.index_add(0, row, force - force.detach())
        increment = (motion - motion.detach()) * (data.peak[row] / direction.force_peak[row])
        guard = guard.index_add(0, row, increment)
    residual = _dot(error, error) / data.norm2 + fine[:, :1] * 0.
    guard = guard + fine * 0.
    scales = fine.new_tensor([(choice.alpha, 1.) for choice in choices])
    _check_finite(orientation, residual, raw, guard, scales)
    terms = orientation[:, 0], residual[:, 0]
    return (.5 * (terms[0] + terms[1]), raw, guard, scales), terms


def r32_objective(stage, fine):
    """Return row loss, historical raw increment, guarded increment and detached scales."""
    result, _ = r32_bundle(stage, fine)
    return result


def component_values(stage, fine):
    """Return the two unweighted row losses, direction and guarded residual."""
    _, terms = r32_bundle(stage, fine)
    return terms


@torch.no_grad()
def r32_derivative(stage, fine):
    """Return explicit fine gradients, holding discrete ray and rounding faces fixed."""
    data = _inputs(stage, fine)
    direction = _direction(data, fine)
    choices = _select(stage, fine)
    cold, slope = _cold_start(data, direction)
    orient_gradient = torch.zeros_like(fine).index_copy_(0, cold, slope)
    regular, = torch.nonzero(((direction.motion_norm > 0.) & (data.remaining_norm > 0.))[:, 0], as_tuple=True)
    if regular.numel():
        unit = data.remaining_unit[regular]
        hu, fu = direction.motion_unit[regular], direction.force_unit[regular]
        work_tangent = (unit - _dot(unit, hu) * hu) / direction.motion_norm[regular]
        force_tangent = (unit - _dot(unit, fu) * fu) / direction.force_norm[regular]
        force_tangent = _adjoint(data.operator, force_tangent) / direction.force_peak[regular]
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
        direct, ray_adjoint = _adjoint(data.operator, torch.cat((dual, ray_dual))).chunk(2)
        direct = direct / direction.force_peak[row]
        ray_adjoint = ray_adjoint / direction.force_peak[row]
        # d(h.T A h)/dh = (A + A.T) h on the energy face.
        energy_slope = ray.fraction * rc - ray.fit * (force + ray_adjoint)
        fit_gradient = torch.where(ray.residual_fit, ray_adjoint, energy_slope) / ray.denominator
        gradient = (ray.selected * direct + _dot(dual, direction.force[row]) * fit_gradient) / direction.size[row]
        guard_gradient.index_copy_(0, row, gradient)
    _check_finite(orient_gradient, guard_gradient)
    return orient_gradient, guard_gradient
