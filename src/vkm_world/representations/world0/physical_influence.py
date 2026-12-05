"""Signed fixed-step source-to-goal influence and directional derivatives."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse


def _dense(values, name):
    value = values.toarray() if sparse.issparse(values) else np.asarray(values)
    if np.iscomplexobj(value) or not np.isfinite(value).all():
        raise ValueError(f"{name} requires finite real values")
    return np.asarray(value, dtype=np.float64)


def _mult(left, right):
    value = left @ right
    return np.asarray(value, dtype=np.float64)


@dataclass(frozen=True)
class InfluenceActions:
    direct: np.ndarray
    adjoint: np.ndarray
    direct_residual: float
    adjoint_residual: float


def fixed_step_influence(matrix, loads, goal_rows, solve, solve_transpose):
    """Evaluate L A^-1 B by matched solves and discrete adjoints.

    The columns of B and rows of L carry declared physical units and source
    identities at the call site. This operation is one frozen linear step.
    """
    n = matrix.shape[0]
    B = _dense(loads, "Source vectors")
    L = _dense(goal_rows, "Observation/trace rows")
    if (matrix.shape != (n, n) or B.ndim != 2 or L.ndim != 2 or B.shape[0] != n
            or L.shape[1] != n or not B.shape[1] or not L.shape[0]):
        raise ValueError("Giver and observer axes differ from the original constrained system")
    primal = _dense(solve(B), "Primal response")
    adjoint = _dense(solve_transpose(L.T), "Adjoint response")
    if primal.shape != B.shape or adjoint.shape != L.T.shape:
        raise ValueError("Native influence solve changed the original output carrier")
    direct_residual = float(np.linalg.norm(_mult(matrix, primal) - B) / max(np.linalg.norm(B), np.finfo(float).tiny))
    adjoint_residual = float(np.linalg.norm(_mult(matrix.T, adjoint) - L.T)
                             / max(np.linalg.norm(L), np.finfo(float).tiny))
    return InfluenceActions(L @ primal, adjoint.T @ B, direct_residual, adjoint_residual)


def directional_influence(state, adjoint, matrix_direction, load_direction, goal_direction):
    """Compute λ.T (b_θ - A_θ x) + G_θ x on already admitted axes."""
    x = _dense(state, "Original state")
    lam = _dense(adjoint, "Original adjoint")
    b = _dense(load_direction, "Load derivative")
    G = _dense(goal_direction, "Goal derivative")
    n = x.size
    if (x.ndim != 1 or b.shape != x.shape or lam.ndim != 2 or lam.shape[0] != n
            or matrix_direction.shape != (n, n) or G.shape != (lam.shape[1], n)):
        raise ValueError("Directional influence requires the same primal, adjoint and goal axes")
    return lam.T @ (b - matrix_direction @ x) + G @ x


@dataclass(frozen=True)
class SignedCancellation:
    total: np.ndarray
    sum_abs: np.ndarray
    ratio: np.ndarray
    resolved: np.ndarray
    surviving_fraction: np.ndarray


def signed_cancellation(parts, *, floor, axis=0):
    """Signed cancellation, with undefined ratios below a declared signal floor."""
    values = _dense(parts, "Signed contributions")
    if not values.size or not np.isfinite(floor) or floor <= 0.:
        raise ValueError("Signed cancellation requires nonempty contributions and a positive floor")
    total = np.sum(values, axis=axis)
    gross = np.sum(np.abs(values), axis=axis)
    resolved = np.abs(total) > floor
    ratio = np.full(np.shape(total), np.nan)
    fraction = np.full(np.shape(total), np.nan)
    np.divide(gross, np.abs(total), out=ratio, where=resolved)
    np.divide(np.abs(total), gross, out=fraction, where=gross > floor)
    return SignedCancellation(total, gross, ratio, np.asarray(resolved), fraction)
