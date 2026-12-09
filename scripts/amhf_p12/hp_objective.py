"""Opt-in HP fine-tuning objective on already computed FP64 mechanics.

Vector errors and references are shaped [batch, degrees of freedom]. Scalar
metrics and eligibility are shaped [batch]. The caller supplies the qualified
guarded action, observation rows and energy contractions. None of these
training ratios replaces an official residual or changes a safeguard.
"""

from dataclasses import dataclass
from math import isfinite

import torch


def _fp64(value, name, dimensions):
    if (not isinstance(value, torch.Tensor) or value.dtype != torch.float64
            or value.ndim != dimensions or min(value.shape) == 0):
        raise ValueError(f"{name} must be a nonempty FP64 rank-{dimensions} tensor")


def _eligibility(value, eligible):
    if eligible is None:
        return torch.ones(value.shape[0], dtype=torch.bool, device=value.device)
    if (not isinstance(eligible, torch.Tensor) or eligible.dtype != torch.bool
            or eligible.device != value.device or eligible.shape != (value.shape[0],)):
        raise ValueError("Eligibility must be a bool vector on the input device")
    return eligible


@dataclass(frozen=True)
class RelativeMetric:
    """Dimensionless norm ratio. Ineligible entries are explicitly zero."""

    ratio: torch.Tensor
    eligible: torch.Tensor

    def __post_init__(self):
        _fp64(self.ratio, "Ratio", 1)
        if self.eligible is None:
            raise ValueError("RelativeMetric requires an explicit eligibility vector")
        _eligibility(self.ratio, self.eligible)
        if not bool(torch.all(torch.isfinite(self.ratio) & (self.ratio >= 0.))):
            raise FloatingPointError("Relative metric is nonfinite or negative")
        if bool(torch.any((~self.eligible) & (self.ratio != 0.))):
            raise ValueError("Ineligible entries must have zero contribution")

    def squared(self):
        result = self.ratio.square()
        if not bool(torch.all(torch.isfinite(result))):
            raise FloatingPointError("The squared relative metric is not representable in FP64")
        return result


class _RelativeNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, numerator, numerator_scale, reference_scale, reference_norm):
        scaled = numerator / numerator_scale[:, None]
        numerator_norm = torch.linalg.vector_norm(scaled, dim=1)
        shape_ratio = numerator_norm / reference_norm
        scale_ratio = numerator_scale / reference_scale
        normal_scale = torch.isfinite(scale_ratio) & (scale_ratio >= torch.finfo(torch.float64).tiny)
        # A scale ratio may overflow or underflow although the final ratio
        # is representable. Multiply by the shape ratio first in that case.
        ordinary = shape_ratio * torch.where(normal_scale, scale_ratio, 0.)
        exceptional = (torch.where(normal_scale, 0., shape_ratio)
                       * torch.where(normal_scale, 1., numerator_scale)) / reference_scale
        ctx.save_for_backward(scaled, numerator_norm, reference_scale, reference_norm)
        return torch.where(normal_scale, ordinary, exceptional)

    @staticmethod
    def backward(ctx, upstream):
        scaled, numerator_norm, reference_scale, reference_norm = ctx.saved_tensors
        denominator = torch.where(numerator_norm > 0., numerator_norm, 1.)
        direction = scaled / denominator[:, None]
        # The derivative is the numerator unit direction divided by the
        # reference norm. Avoid differentiating through enormous scale
        # products that cancel mathematically but can overflow in backward.
        gradient = ((upstream[:, None] * direction) / reference_norm[:, None]) / reference_scale[:, None]
        return gradient, None, None, None


def relative_norm(numerator, reference, *, eligible=None):
    """Compute ||numerator||₂ / ||reference||₂ with explicit row eligibility.

    Scaling and the reference are frozen. No epsilon is added. An eligible
    zero or nonfinite reference is an error. For training-only excluded rows
    the caller supplies an explicit mask; their numerator contributes zero.
    The analytic gradient at a zero numerator is defined as zero.
    """
    _fp64(numerator, "Numerator", 2)
    _fp64(reference, "Reference", 2)
    if numerator.shape != reference.shape or numerator.device != reference.device:
        raise ValueError("Numerator and reference must share shape and device")
    eligible = _eligibility(numerator, eligible)
    numerator = torch.where(eligible[:, None], numerator, 0.)
    reference = torch.where(eligible[:, None], reference.detach(), 0.)
    numerator_scale = numerator.detach().abs().amax(dim=1)
    reference_scale = reference.abs().amax(dim=1)
    if not bool(torch.all(torch.isfinite(numerator_scale) & torch.isfinite(reference_scale)
                          & (~eligible | (reference_scale > 0.)))):
        raise FloatingPointError("An eligible numerator or reference is nonfinite, or the reference is zero")
    reference_scale = torch.where(eligible, reference_scale, 1.)
    numerator_scale = torch.where(numerator_scale > 0., numerator_scale, reference_scale)
    reference_norm = torch.linalg.vector_norm(reference / reference_scale[:, None], dim=1)
    reference_norm = torch.where(eligible, reference_norm, 1.)
    ratio = _RelativeNorm.apply(numerator, numerator_scale, reference_scale, reference_norm)
    return RelativeMetric(ratio, eligible)


def relative_squared(numerator, reference, *, eligible=None):
    """Return one squared FP64 training ratio per row."""
    return relative_norm(numerator, reference, eligible=eligible).squared()


def relative_energy(error_energy, target_energy, *, eligible):
    """Build sqrt(eᵀAe / tᵀAt) from qualified FP64 contractions.

    The caller qualifies the SPD operator and resolves arithmetic sign errors
    before passing contractions. Eligible negative or nonfinite values and
    nonpositive target energies are rejected. At exact zero energy the
    returned gradient is zero, as on a zero error vector in an SPD norm.
    """
    _fp64(error_energy, "Error energy", 1)
    _fp64(target_energy, "Target energy", 1)
    if eligible is None:
        raise ValueError("Energy requires explicit eligibility")
    if error_energy.shape != target_energy.shape or error_energy.device != target_energy.device:
        raise ValueError("Energy contractions must share shape and device")
    eligible = _eligibility(error_energy, eligible)
    error_energy = torch.where(eligible, error_energy, 0.)
    target_energy = torch.where(eligible, target_energy.detach(), 1.)
    if not bool(torch.all(torch.isfinite(error_energy) & torch.isfinite(target_energy)
                          & (error_energy >= 0.) & (target_energy > 0.))):
        raise FloatingPointError("Eligible energy contractions must be finite and have valid signs")
    positive = error_energy > 0.
    root = torch.where(positive, error_energy, 1.).sqrt()
    return RelativeMetric(torch.where(positive, root, 0.) / target_energy.sqrt(), eligible)


def _validate_delta(delta):
    if type(delta) not in (int, float) or not isfinite(delta) or delta <= 0.:
        raise ValueError("Pseudo-Huber delta must be finite and positive")


class _PseudoHuber(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ratio, delta):
        delta = torch.as_tensor(delta, dtype=ratio.dtype, device=ratio.device)
        scale = torch.maximum(ratio, delta)
        delta_unit = delta / scale
        root = torch.hypot(ratio / scale, delta_unit)
        small = torch.minimum(ratio, delta)
        ctx.save_for_backward(small / (0.5 * root))
        # 2 δ q² / (hypot(q, δ) + δ), without squaring q or δ
        # or subtracting the two nearly equal values at q ≪ δ.
        return ratio * (small / (0.5 * (root + delta_unit)))

    @staticmethod
    def backward(ctx, upstream):
        derivative, = ctx.saved_tensors
        return upstream * derivative, None


def pseudo_huber(ratio, *, delta=1.):
    """Robust penalty on a nonnegative [batch] FP64 norm ratio.

    Uses the analytic first derivative, including zero at q=0. Higher-order
    differentiation is outside this training contract.
    """
    _fp64(ratio, "Pseudo-Huber ratio", 1)
    _validate_delta(delta)
    if not bool(torch.all(torch.isfinite(ratio) & (ratio >= 0.))):
        raise FloatingPointError("Pseudo-Huber requires finite nonnegative ratios")
    value = _PseudoHuber.apply(ratio, delta)
    if not bool(torch.all(torch.isfinite(value))):
        raise FloatingPointError("Pseudo-Huber penalty is not representable in FP64")
    return value


def raw_growth(ratio, *, delta=1.):
    """Penalize a raw update only when its residual exceeds the stage input."""
    _fp64(ratio, "Raw stage ratio", 1)
    if not bool(torch.all(torch.isfinite(ratio) & (ratio >= 0.))):
        raise FloatingPointError("Raw growth requires finite nonnegative ratios")
    return pseudo_huber((ratio - 1.).clamp_min(0.), delta=delta)


@dataclass(frozen=True)
class HPObjectiveConfig:
    raw: float = .25
    guarded: float = .25
    growth: float = .15
    weighted: float = .10
    energy: float = .15
    motion: float = .05
    goal: float = .05
    delta: float = 1.

    def __post_init__(self):
        _validate_delta(self.delta)
        values = tuple(self.weights().values())
        if (not all(type(weight) in (int, float) and isfinite(weight) and weight >= 0.
                    for weight in values) or not any(values)):
            raise ValueError("Objective weights must be finite, nonnegative, and not all zero")

    def weights(self):
        return dict(raw=self.raw, guarded=self.guarded, growth=self.growth, weighted=self.weighted,
                    energy=self.energy, motion=self.motion, goal=self.goal)


@dataclass(frozen=True)
class HPObjectiveResult:
    loss: torch.Tensor
    terms: dict[str, torch.Tensor]
    enabled: dict[str, torch.Tensor]
    raw_stage: RelativeMetric
    guarded_stage: RelativeMetric
    raw_parent: RelativeMetric
    guarded_parent: RelativeMetric


def _mean_nonnegative(values):
    count = len(values)
    large = values.detach().amax() > torch.finfo(torch.float64).max / count
    scale = torch.where(large, count, 1.).to(dtype=values.dtype)
    return (values / scale).sum() * (scale / count)


def hp_objective(raw_error, guarded_error, stage_rhs, parent_rhs, *, weighted, energy, motion, goal,
                 eligible=None, config=HPObjectiveConfig()):
    """Form seven fixed-weight training terms from qualified input metrics.

    Residual inputs are r−Av on the original constrained operator. Raw,
    guarded and growth terms use stage ratios; parent ratios are reported
    separately. For weighted residual, energy, motion and goal the caller
    supplies the chosen qualified action's ratio. A positive non-goal weight
    requires a metric. An explicitly omitted goal contributes zero. The
    denominator of the loss mean stays the physical batch size for all terms.
    """
    if not isinstance(config, HPObjectiveConfig):
        raise ValueError("Expected an HPObjectiveConfig")
    raw_stage = relative_norm(raw_error, stage_rhs, eligible=eligible)
    guarded_stage = relative_norm(guarded_error, stage_rhs, eligible=raw_stage.eligible)
    raw_parent = relative_norm(raw_error.detach(), parent_rhs, eligible=raw_stage.eligible)
    guarded_parent = relative_norm(guarded_error.detach(), parent_rhs, eligible=raw_stage.eligible)
    metric = raw_stage.ratio
    weights = config.weights()
    terms = {}
    enabled = {}
    components = {
        "raw": raw_stage, "guarded": guarded_stage,
        "growth": raw_stage, "weighted": weighted,
        "energy": energy, "motion": motion, "goal": goal,
    }
    for name, component in components.items():
        if component is not None:
            if (not isinstance(component, RelativeMetric) or component.ratio.shape != metric.shape
                    or component.ratio.device != metric.device):
                raise ValueError(f"{name} requires a RelativeMetric on the input batch and device")
            if bool(torch.any(component.eligible & ~raw_stage.eligible)):
                raise ValueError(f"{name} cannot enable rows excluded from supervised training")
        if component is None and name != "goal" and weights[name] > 0.:
            raise ValueError(f"A positive {name} weight requires a qualified metric")
        if component is None or not weights[name]:
            terms[name] = torch.zeros_like(metric)
            enabled[name] = torch.zeros_like(raw_stage.eligible)
        else:
            penalty = raw_growth if name == "growth" else pseudo_huber
            terms[name] = penalty(component.ratio, delta=config.delta)
            enabled[name] = component.eligible
    if not bool(torch.stack(tuple(enabled.values())).any()):
        raise ValueError("The objective has no eligible positively weighted term")
    loss = sum(weights[name] * _mean_nonnegative(values) for name, values in terms.items())
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError("The HP training loss is not representable in FP64")
    return HPObjectiveResult(loss, terms, enabled, raw_stage, guarded_stage, raw_parent, guarded_parent)


C1_REVISION = "AMHF_R2_C1_PSEUDO_HUBER_V1"


def c1_weights():
    """The fixed weights of the R2 cold-start C1 contract."""
    return dict(raw=.25, guarded=.25, growth=.15, weighted=.10, energy=.15, motion=.05, goal=.05)


@dataclass(frozen=True)
class C1ObjectiveResult(HPObjectiveResult):
    raw_absolute: torch.Tensor
    guarded_absolute: torch.Tensor
    revision: str = C1_REVISION


def _c1_auxiliary(name, component, supervised):
    if (not isinstance(component, RelativeMetric) or component.ratio.shape != supervised.shape
            or component.ratio.device != supervised.device):
        raise ValueError(f"{name} requires a RelativeMetric on the input batch and device")
    if bool(torch.any(component.eligible & ~supervised)):
        raise ValueError(f"{name} cannot enable rows excluded from supervised training")
    return component


def _c1_absolute_norm(residual, eligible):
    residual = torch.where(eligible[:, None], residual.detach(), 0.)
    scale = residual.abs().amax(dim=1)
    safe = torch.where(scale > 0., scale, 1.)
    norms = torch.linalg.vector_norm(residual / safe[:, None], dim=1) * scale
    if not bool(torch.all(torch.isfinite(norms))):
        raise FloatingPointError("The absolute original residual norm is not representable in FP64")
    return norms


def _c1_paired_penalty(first, second):
    left, right = pseudo_huber(first.ratio), pseudo_huber(second.ratio)
    # Halve before adding when necessary, but retain subnormal sums in the
    # ordinary case instead of rounding both half-terms to zero.
    large = torch.maximum(left.detach(), right.detach()) >= torch.finfo(torch.float64).max / 2.
    scale = torch.where(large, 2., 1.)
    return (left / scale + right / scale) * (scale * .5)


def c1_objective(raw_error, guarded_error, stage_rhs, parent_rhs, *, weighted_raw, weighted_guarded,
                 guarded_energy, guarded_motion, guarded_goal, eligible=None):
    """R2 C1 with one detached safeguard decision from the caller.

    All four vector inputs are [batch, original constrained coordinates] FP64.
    Both stage and parent relative residuals contribute gradients. The
    weighted metrics use the preweighted stage RHS and share eligibility.
    Energy, motion and optional goal use the caller's qualified guarded
    metrics with explicit masks. The goal has no implicit floor and an
    omitted goal contributes zero without changing the configured weights.
    Delta is fixed at 1 and every term uses the physical batch count.

    The guard minimizes the original residual on its admitted active set.
    Its coefficients remain detached. In particular gradients of guarded
    weighted, energy, motion and goal terms are the fixed-coefficient
    surrogate. Absolute residual norms are detached diagnostics. This
    objective does not evaluate official metrics or alter qualification.
    """
    raw_stage = relative_norm(raw_error, stage_rhs, eligible=eligible)
    supervised = raw_stage.eligible
    if not bool(supervised.any()):
        raise ValueError("C1 requires at least one eligible supervised recipe")
    guarded_stage = relative_norm(guarded_error, stage_rhs, eligible=supervised)
    raw_parent = relative_norm(raw_error, parent_rhs, eligible=supervised)
    guarded_parent = relative_norm(guarded_error, parent_rhs, eligible=supervised)
    weighted_raw = _c1_auxiliary("Raw weighted residual", weighted_raw, supervised)
    weighted_guarded = _c1_auxiliary("Guarded weighted residual", weighted_guarded, supervised)
    if not torch.equal(weighted_raw.eligible, weighted_guarded.eligible):
        raise ValueError("Raw and guarded weighted residuals must share eligibility")
    guarded_energy = _c1_auxiliary("Guarded energy", guarded_energy, supervised)
    guarded_motion = _c1_auxiliary("Guarded motion", guarded_motion, supervised)
    if guarded_goal is not None:
        guarded_goal = _c1_auxiliary("Guarded goal", guarded_goal, supervised)
    goal = torch.zeros_like(raw_stage.ratio) if guarded_goal is None else pseudo_huber(guarded_goal.ratio)
    goal_eligible = torch.zeros_like(supervised) if guarded_goal is None else guarded_goal.eligible
    terms = dict(
        raw=_c1_paired_penalty(raw_stage, raw_parent),
        guarded=_c1_paired_penalty(guarded_stage, guarded_parent),
        growth=raw_growth(raw_stage.ratio),
        weighted=_c1_paired_penalty(weighted_raw, weighted_guarded),
        energy=pseudo_huber(guarded_energy.ratio),
        motion=pseudo_huber(guarded_motion.ratio),
        goal=goal,
    )
    enabled = dict(raw=supervised, guarded=supervised, growth=supervised, weighted=weighted_raw.eligible,
                   energy=guarded_energy.eligible, motion=guarded_motion.eligible, goal=goal_eligible)
    weights = c1_weights()
    loss = sum(weights[name] * _mean_nonnegative(values) for name, values in terms.items())
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError("The C1 training loss is not representable in FP64")
    return C1ObjectiveResult(loss, terms, enabled, raw_stage, guarded_stage, raw_parent, guarded_parent,
                             _c1_absolute_norm(raw_error, supervised), _c1_absolute_norm(guarded_error, supervised))
