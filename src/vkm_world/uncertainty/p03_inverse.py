"""Screen a qualified affine observation model and bound its forecast goals."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.linalg import svd
from scipy.optimize import lsq_linear

from .forecast_set import bounded_support, observation_equations


@dataclass(frozen=True)
class LinearScreening:
    verdict: Literal["NOT_RULED_OUT_YET", "RULED_OUT"]
    rank: int
    free_parameter_indices: tuple[int, ...]
    null_directions_scaled: np.ndarray
    witness: np.ndarray | None
    trf_fit: np.ndarray | None
    forecast_bounds: np.ndarray | None


def screen_linear_observations(
    matrix, values, covariance, bounds, goals, *, band, nuisance=None, rtol=1e-12
):
    """Apply a declared whitened band and preserve exact observation equations.

    Null directions use the free box coordinates scaled to [0, 1]. Each
    forecast row is a linear functional of the original parameters. Its
    returned interval uses the dual evaluations of both support problems.
    A TRF fit is returned only for full column rank, without nontrivial exact
    constraints, and when its residual satisfies the same declared band.
    """
    eq = observation_equations(matrix, values, covariance, nuisance, rtol=rtol)
    box = np.asarray(bounds, dtype=float)
    targets = np.asarray(goals, dtype=float)
    count = eq.matrix.shape[1]
    if (
        not count
        or box.shape != (count, 2)
        or not np.isfinite(box).all()
        or np.any(box[:, 0] > box[:, 1])
        or targets.ndim != 2
        or targets.shape[1] != count
        or not np.isfinite(targets).all()
        or not np.isfinite(band)
        or band <= 0
    ):
        raise ValueError("finite parameter bounds, matching goals, and a positive band are required")

    origin = box[:, 0]
    width = box[:, 1] - origin
    if not np.isfinite(width).all():
        raise ValueError("parameter ranges must be finite")
    free = np.flatnonzero(width)
    stochastic = eq.matrix[:, free] * width[free]
    exact = eq.exact_matrix[:, free] * width[free]
    exact_scale = np.max(abs(exact), axis=1, initial=0.0)
    active_exact = exact_scale > 0
    design = np.vstack((stochastic, exact[active_exact] / exact_scale[active_exact, None]))
    _, singular, right = svd(design, full_matrices=True)
    rank = int(np.count_nonzero(singular > rtol * singular.max(initial=0.0)))
    free_indices = tuple(map(int, free))
    null_directions = right[rank:].T.copy()

    constraints = np.vstack((eq.matrix, -eq.matrix))
    limits = np.r_[eq.values + band, -eq.values + band]

    def support(goal):
        return bounded_support(
            goal, constraints, limits, box, exact_matrix=eq.exact_matrix, exact_rhs=eq.exact_values
        )

    feasible = support(np.zeros(count))
    if feasible is None:
        return LinearScreening("RULED_OUT", rank, free_indices, null_directions, None, None, None)

    interval = np.empty((len(targets), 2))
    for row, goal in enumerate(targets):
        lower, upper = support(-goal), support(goal)
        if lower is None or upper is None:
            raise ArithmeticError("support solver disagrees with the verified feasible set")
        # Also enclose the computed primal values in floating-point arithmetic.
        interval[row] = (-max(lower.dual_upper, lower.value), max(upper.dual_upper, upper.value))

    fit = None
    if len(free) and rank == len(free) and not active_exact.any():
        rhs = eq.values - eq.matrix @ origin
        solved = lsq_linear(stochastic, rhs, bounds=(0, 1), method="trf", tol=rtol)
        if not solved.success:
            raise ArithmeticError(f"TRF did not converge: {solved.message}")
        candidate = origin.copy()
        candidate[free] += width[free] * solved.x
        if np.max(abs(eq.matrix @ candidate - eq.values), initial=0.0) <= band:
            fit = candidate
    return LinearScreening(
        "NOT_RULED_OUT_YET", rank, free_indices, null_directions, feasible.parameters, fit, interval
    )
