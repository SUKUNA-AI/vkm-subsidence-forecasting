"""Numerical correction on the original operator, before any physical commit."""

from dataclasses import dataclass, replace
from math import frexp, ldexp, sqrt
from time import perf_counter

import numpy as np
from scipy.linalg import norm

from .pse_decoder import finite_vector
from .pse_features import readonly


@dataclass(frozen=True)
class CorrectionAssessment:
    passed: bool
    relative_residual: float
    residual_norm: float
    protected_residual: float | None
    goal_error: float | None
    reason: str
    mixed_residual: float
    relative_energy_error: float | None


@dataclass(frozen=True)
class CorrectionTrial:
    route: str
    direction: np.ndarray | None
    assessment: CorrectionAssessment | None
    seconds: float
    error: str | None = None


@dataclass(frozen=True)
class CorrectionResult:
    raw: CorrectionTrial | None
    safeguarded: CorrectionTrial | None
    iterative: CorrectionTrial | None
    exact_residual: CorrectionTrial | None
    fallback: CorrectionTrial | None
    selected: CorrectionTrial | None
    alpha: float | None
    seconds: float


def _relative(value, rhs):
    """Keep the strictly relative ratio valid for subnormal and huge loads."""
    scale = float(np.max(np.abs(rhs), initial=0.0))
    if scale == 0.0:
        return 0.0 if not np.any(value) else np.inf
    with np.errstate(over="ignore"):
        normalized = value / scale
    if not np.isfinite(normalized).all():
        return np.inf
    return float(norm(normalized, check_finite=False) / norm(rhs / scale, check_finite=False))


def _action(matrix, direction):
    with np.errstate(over="ignore", invalid="ignore"):
        return np.asarray(matrix @ direction, dtype=np.float64)


def _scale(value):
    return float(np.max(np.abs(value), initial=0.0))


def _product_ratio(numerator, denominator):
    """Combine finite positive factors before projecting to FP64 range."""
    fraction, exponent = 1.0, 0
    for factors, inverse in ((numerator, False), (denominator, True)):
        for value in factors:
            mantissa, power = frexp(value)
            if inverse:
                fraction /= mantissa
                exponent -= power
            else:
                fraction *= mantissa
                exponent += power
    try:
        return ldexp(fraction, exponent)
    except OverflowError:
        return np.inf


def _energy_factors(matrix, value):
    scale = _scale(value)
    if scale == 0.0:
        return (0.0,)
    unit = value / scale
    action = _action(matrix, unit)
    action_scale = _scale(action)
    if not np.isfinite(action_scale) or action_scale == 0.0:
        return None
    quadratic = float(unit @ (action / action_scale))
    if not np.isfinite(quadratic) or quadratic <= 0.0:
        return None
    return scale, sqrt(action_scale), sqrt(quadratic)


def _energy_ratio(matrix, error, reference):
    error_norm = _energy_factors(matrix, error)
    reference_norm = _energy_factors(matrix, reference)
    if error_norm is None or reference_norm is None:
        return np.inf
    if error_norm[0] == 0.0:
        return 0.0
    if reference_norm[0] == 0.0:
        return np.inf
    return _product_ratio(error_norm, reference_norm)


def _complement_step(matrix, rhs, base, complement):
    scale = _scale(complement)
    remaining = rhs - _action(matrix, base)
    remaining_scale = _scale(remaining)
    if scale == 0.0 or remaining_scale == 0.0 or not np.isfinite(remaining_scale):
        return None
    unit = complement / scale
    action = _action(matrix, unit)
    action_scale = _scale(action)
    if not np.isfinite(action_scale) or action_scale == 0.0:
        return None
    curvature = float(unit @ (action / action_scale))
    slope = float(unit @ (remaining / remaining_scale))
    if not np.isfinite(curvature) or not np.isfinite(slope) or curvature <= 0 or slope <= 0:
        return None
    step = _product_ratio((slope, remaining_scale), (curvature, action_scale, scale))
    return step if np.isfinite(step) and step > 0 else None


def _positive_tolerances(*limits):
    for limit in limits:
        if limit is not None and (not np.isfinite(limit) or limit <= 0):
            raise ValueError("Acceptance thresholds must be finite and positive")


def assess_correction(matrix, rhs, direction, *, goal_rows=None, reference=None,
                      relative_tolerance=1e-10, protected_basis=None,
                      protected_tolerance=None, goal_absolute_tolerance=None,
                      energy_relative_tolerance=None):
    """Check original FP64 residual, protected moments and optional oracle errors.

    The historical mixed normalization is reported for audit. The numerical
    admission uses strictly relative residual for every nonzero right-hand side.
    Energy error is defined only for a caller-qualified SPD operator.
    """
    size = matrix.shape[0]
    if matrix.shape != (size, size):
        raise ValueError("Correction requires the square original mechanical operator")
    protected_tolerance = relative_tolerance if protected_tolerance is None else protected_tolerance
    _positive_tolerances(relative_tolerance, protected_tolerance, goal_absolute_tolerance,
                         energy_relative_tolerance)
    if goal_absolute_tolerance is not None and (goal_rows is None or reference is None):
        raise ValueError("Goal admission needs the goal rows and an independently solved reference")
    if energy_relative_tolerance is not None and reference is None:
        raise ValueError("Energy admission needs an independently solved reference")
    rhs = finite_vector(rhs, size, "Original RHS")
    direction = finite_vector(direction, size, "Proposed correction")
    with np.errstate(over="ignore", invalid="ignore"):
        residual = rhs - _action(matrix, direction)
    if not np.isfinite(residual).all():
        return CorrectionAssessment(False, np.inf, np.inf, None, None, "NONFINITE_ACTION", np.inf, None)

    absolute = float(norm(residual, check_finite=False))
    relative = _relative(residual, rhs)
    rhs_norm = float(norm(rhs, check_finite=False))
    mixed = relative if rhs_norm >= 1.0 else absolute
    protected = None
    if protected_basis is not None:
        if len(protected_basis.shape) != 2 or protected_basis.shape[0] != size:
            raise ValueError("Protected basis must have one row per original mechanical coordinate")
        moments = _action(protected_basis.T, residual)
        protected = _relative(moments, rhs) if np.isfinite(moments).all() else np.inf

    goal = energy = None
    if reference is not None:
        ref = finite_vector(reference, size, "Independent reference")
        error = direction - ref
        if goal_rows is not None:
            goal = float(np.max(np.abs(_action(goal_rows, error)), initial=0.0))
        if energy_relative_tolerance is not None:
            energy = _energy_ratio(matrix, error, ref)
    reason = "ORIGINAL_NUMERICAL_GATES_PASSED"
    if not np.isfinite(relative) or relative > relative_tolerance:
        reason = "STRICT_RESIDUAL_LIMIT"
    elif protected is not None and (not np.isfinite(protected) or protected > protected_tolerance):
        reason = "PROTECTED_MOMENT_LIMIT"
    elif goal is not None and (not np.isfinite(goal) or
                               (goal_absolute_tolerance is not None and goal > goal_absolute_tolerance)):
        reason = "GOAL_LIMIT"
    elif energy is not None and (not np.isfinite(energy) or energy > energy_relative_tolerance):
        reason = "ENERGY_LIMIT"
    return CorrectionAssessment(reason == "ORIGINAL_NUMERICAL_GATES_PASSED", relative, absolute,
                                protected, goal, reason, mixed, energy)


def guarded_correction(matrix, rhs, base, learned_complement, *, goal_rows=None, protected_basis=None,
                       relative_tolerance=1e-10, protected_tolerance=None, goal_absolute_tolerance=None,
                       energy_relative_tolerance=None, iterative_solve=None, exact_solve=None,
                       reference=None, prefer_original_seed=False, proposal_error=None):
    """Stage an optional SPD warm correction, exposing every attempted solve.

    Callers qualify SPD and construct an energy-orthogonal learned complement.
    The iterative callback returns a full solution for (rhs, initial). The
    exact callback returns a solution for its RHS. Actual state/energy/contact
    evolution and atomic acceptance stay with the native caller.
    """
    started = perf_counter()
    size = matrix.shape[0]
    r = finite_vector(rhs, size, "Original RHS")
    raw = safeguarded = iterative = exact_residual = fallback = selected = None
    if proposal_error is not None:
        if learned_complement is not None:
            raise ValueError("A rejected proposal cannot contain a learned complement")
        raw = CorrectionTrial("RAW_REJECTED", None, None, 0., proposal_error)
    alpha = None

    def result():
        return CorrectionResult(raw, safeguarded, iterative, exact_residual, fallback, selected,
                                alpha, perf_counter() - started)

    def trial(route, compute):
        begin = perf_counter()
        try:
            direction = readonly(finite_vector(compute(), size, route))
            assessment = assess_correction(
                matrix, r, direction, goal_rows=goal_rows, reference=reference,
                relative_tolerance=relative_tolerance, protected_basis=protected_basis,
                protected_tolerance=protected_tolerance, goal_absolute_tolerance=goal_absolute_tolerance,
                energy_relative_tolerance=energy_relative_tolerance,
            )
        except (ArithmeticError, RuntimeError, TypeError, ValueError, MemoryError) as error:
            return CorrectionTrial(route, None, None, perf_counter() - begin, str(error))
        return CorrectionTrial(route, direction, assessment, perf_counter() - begin)

    def passed(record):
        return record.assessment is not None and record.assessment.passed

    zero = np.zeros_like(r)
    if not np.any(r):
        noop = trial("ZERO_NO_OP", lambda: zero)
        selected = noop if passed(noop) else None
        if selected is None:
            fallback = noop
        return result()

    seed = None
    if learned_complement is not None:
        begin = perf_counter()
        try:
            d_base = finite_vector(base, size, "Deterministic base")
            v = finite_vector(learned_complement, size, "Learned complement")
        except (ArithmeticError, RuntimeError, TypeError, ValueError, MemoryError) as error:
            raw = CorrectionTrial("RAW_REJECTED", None, None, perf_counter() - begin, str(error))
        else:
            raw = trial("RAW_PROPOSAL", lambda: d_base + v)
            if passed(raw):
                raw = selected = replace(raw, route="RAW_ACCEPTED")
                return result()
            raw = replace(raw, route="RAW_REJECTED")
            alpha = _complement_step(matrix, r, d_base, v)
            if alpha is not None:
                safeguarded = trial("SCALED_COMPLEMENT", lambda: d_base + alpha * v)
                if passed(safeguarded):
                    selected = safeguarded
                    return result()
                moment_limit = relative_tolerance if protected_tolerance is None else protected_tolerance
                assessed = safeguarded.assessment
                if (assessed is not None and np.isfinite(assessed.relative_residual)
                        and (assessed.protected_residual is None or assessed.protected_residual <= moment_limit)):
                    seed = safeguarded.direction

            if prefer_original_seed and raw.assessment is not None:
                original = raw.assessment
                moment_limit = relative_tolerance if protected_tolerance is None else protected_tolerance
                base_relative = _relative(r - _action(matrix, d_base), r)
                chosen_relative = safeguarded.assessment.relative_residual if seed is not None else base_relative
                if (original.relative_residual <= min(base_relative, chosen_relative)
                        and np.isfinite(original.relative_residual)
                        and (original.protected_residual is None or original.protected_residual <= moment_limit)
                        and not np.array_equal(raw.direction, d_base)):
                    seed = raw.direction
                    safeguarded = replace(raw, route="ORIGINAL_RESIDUAL_SEED")
                elif seed is not None and chosen_relative >= base_relative:
                    seed = None

    if iterative_solve is not None:
        initial = seed
        if initial is None:
            initial = finite_vector(base, size, "Deterministic iterative seed") if prefer_original_seed else zero
        route = "COLD_ITERATIVE" if seed is None else "WARM_ITERATIVE"
        iterative = trial(route, lambda: iterative_solve(r.copy(), initial.copy()))
        if passed(iterative):
            selected = iterative
            return result()
    if exact_solve is not None:
        if seed is not None:
            exact_residual = trial("EXACT_RESIDUAL_SOLVE",
                                   lambda: seed + exact_solve(r - _action(matrix, seed)))
            if passed(exact_residual):
                selected = exact_residual
                return result()
        route = ("AUTHORITATIVE_DIRECT" if raw is None and iterative is None
                 else "FULL_EXACT_FALLBACK")
        fallback = trial(route, lambda: exact_solve(r.copy()))
        if passed(fallback):
            selected = fallback
    return result()
