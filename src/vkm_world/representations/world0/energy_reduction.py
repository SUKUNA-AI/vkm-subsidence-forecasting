"""Protected weighted POD and work-preserving mechanical projection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import linalg


def _real(value, name):
    raw = np.asarray(value)
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must be real")
    data = np.asarray(value, dtype=np.float64)
    if not np.isfinite(data).all():
        raise ValueError(f"{name} must be finite")
    return data


def _coordinates(value, width, name):
    result = _real(value, name)
    if result.ndim not in (1, 2) or result.shape[0] != width:
        raise ValueError(f"{name} coordinate dimension mismatch")
    return result


@dataclass(frozen=True)
class EnergyMetric:
    """G = C.T @ C on a constrained, positive physical subspace.

    A vector stores only the diagonal of C. A dense factor is accepted for
    an explicitly bounded local block. Semidefinite coordinates must already
    have been constrained or quotiented by the caller.
    """

    root: np.ndarray

    def __post_init__(self):
        c = _real(self.root, "Energy factor")
        if c.ndim == 1 and len(c) and np.all(c > 0):
            pass
        elif (c.ndim == 2 and c.shape[0] == c.shape[1] > 0
              and np.all(c.diagonal() > 0) and np.all(c == np.triu(c))):
            pass
        else:
            raise ValueError("Energy factor needs a positive diagonal or upper triangular Cholesky factor")
        c = np.array(c, copy=True)
        c.setflags(write=False)
        object.__setattr__(self, "root", c)

    @classmethod
    def from_diagonal(cls, diagonal):
        d = _real(diagonal, "Metric diagonal")
        if d.ndim != 1 or np.any(d <= 0):
            raise ValueError("Use a positive metric on the original constrained subspace")
        return cls(np.sqrt(d))

    @classmethod
    def from_dense(cls, matrix):
        a = _real(matrix, "Local energy metric")
        if (a.ndim != 2 or a.shape[0] != a.shape[1] or not a.shape[0]
                or not np.allclose(a, a.T, rtol=1e-12, atol=0.)):
            raise ValueError("Use a nonempty symmetric local metric")
        try:
            return cls(linalg.cholesky(a, lower=False, check_finite=False))
        except linalg.LinAlgError as error:
            raise ValueError("Energy metric is singular or indefinite on the supplied coordinates") from error

    @property
    def width(self):
        return len(self.root)

    def whiten(self, value):
        x = _coordinates(value, self.width, "Metric input")
        c = self.root
        if c.ndim == 2:
            return c @ x
        return c * x if x.ndim == 1 else c[:, None] * x

    def lift(self, value):
        x = _coordinates(value, self.width, "Whitened coordinates")
        c = self.root
        if c.ndim == 2:
            return linalg.solve_triangular(c, x, check_finite=False)
        return x / c if x.ndim == 1 else x / c[:, None]

    def dual_whiten(self, effort):
        f = _coordinates(effort, self.width, "Original force covector")
        c = self.root
        if c.ndim == 2:
            return linalg.solve_triangular(c.T, f, lower=True, check_finite=False)
        return f / c if f.ndim == 1 else f / c[:, None]


@dataclass(frozen=True)
class ProjectionAudit:
    energy_error: float
    work_defect: float
    work_bound: float
    goal_error: float


@dataclass(frozen=True)
class ProtectedBasis:
    """Energy-orthogonal columns, with protected prefix and untouched full source."""
    metric: EnergyMetric
    whitened: np.ndarray
    protected_rank: int
    singular_values: np.ndarray
    method: str

    def __post_init__(self):
        w = _real(self.whitened, "Whitened basis")
        s = _real(self.singular_values, "Snapshot spectrum")
        if (w.ndim != 2 or w.shape[0] != self.metric.width
                or type(self.protected_rank) is not int or not 0 <= self.protected_rank <= w.shape[1]
                or s.ndim != 1 or np.any(s < 0.)
                or not np.allclose(w.T @ w, np.eye(w.shape[1]), rtol=0., atol=5e-10)):
            raise ValueError("Protected basis must have orthonormal whitened columns and nonnegative spectrum")
        w, s = np.copy(w), np.copy(s)
        w.setflags(write=False)
        s.setflags(write=False)
        object.__setattr__(self, "whitened", w)
        object.__setattr__(self, "singular_values", s)

    @property
    def rank(self):
        return self.whitened.shape[1]

    def _portion(self, rank):
        if rank is None:
            rank = self.rank
        if type(rank) is not int or not self.protected_rank <= rank <= self.rank:
            raise ValueError("Rank would drop protected directions or exceed the available basis")
        return self.whitened[:, :rank]

    def vectors(self, rank=None):
        return self.metric.lift(self._portion(rank))

    def project(self, value, rank=None):
        return self._portion(rank).T @ self.metric.whiten(value)

    def reconstruct(self, coefficients, rank=None):
        w = self._portion(rank)
        a = _coordinates(coefficients, w.shape[1], "Reduced coefficients")
        return self.metric.lift(w @ a)

    def pullback(self, force, rank=None):
        """V.T @ f. This is the work dual, independent of any metric adjoint."""
        return self._portion(rank).T @ self.metric.dual_whiten(force)

    def audit(self, source, force, goals, rank=None):
        source = _coordinates(source, self.metric.width, "Full mechanical source")
        f = _coordinates(force, self.metric.width, "Original force")
        G = _real(goals, "Goal map")
        if source.ndim != 1 or f.ndim != 1 or G.ndim != 2 or G.shape[1] != self.metric.width:
            raise ValueError("Use one paired source/effort vector and row-oriented goals")
        error = source - self.reconstruct(self.project(source, rank), rank)
        norm = float(np.linalg.norm(self.metric.whiten(error)))
        return ProjectionAudit(
            norm, float(abs(f @ error)), float(np.linalg.norm(self.metric.dual_whiten(f))) * norm,
            float(np.max(np.abs(G @ error), initial=0.0)),
        )


def weighted_pod(snapshots, metric, protected, *, max_rank, weights=None, method="SVD",
                 tolerance=1e-12, seed=None, oversample=8):
    """Remove the protected span in G, then enrich using snapshots alone.

    `method` selects SVD, pivoted rank-revealing QR, or randomized SVD.
    The latter has a declared seed and oversampling. Snapshot columns and
    their weights must describe one physical support and one training split.
    """
    if not isinstance(metric, EnergyMetric):
        raise ValueError("An explicit positive energy metric is required")
    x = _coordinates(snapshots, metric.width, "Training snapshots")
    p = _coordinates(protected, metric.width, "Protected directions")
    if (x.ndim != 2 or p.ndim != 2 or not x.shape[1] or type(max_rank) is not int
            or not 0 <= max_rank <= metric.width or not 0 < tolerance < 1):
        raise ValueError("Select a valid bounded rank for rectangular snapshots and protected directions")
    weight = np.ones(x.shape[1]) if weights is None else _real(weights, "Snapshot weights")
    if weight.shape != (x.shape[1],) or np.any(weight < 0) or not np.any(weight > 0):
        raise ValueError("Snapshot weights must be nonnegative and contain a positive value")
    wp = metric.whiten(p)
    # Normalize each supplied protected direction before rank revelation so
    # a different unit amplitude cannot silently erase its physical direction.
    wp_norm = np.linalg.norm(wp, axis=0)
    wp = wp[:, wp_norm > 0] / wp_norm[wp_norm > 0]
    q, s, _ = linalg.svd(wp, full_matrices=False, check_finite=False)
    keep = int(np.count_nonzero(s > tolerance * s[0])) if len(s) else 0
    q = q[:, :keep]
    if keep > max_rank:
        raise ValueError("Rank cap cannot preserve all independent protected directions")
    normalized = metric.whiten(x) * np.sqrt(weight)
    full_scale = float(np.linalg.norm(normalized))
    residual = normalized - q @ (q.T @ normalized)
    residual -= q @ (q.T @ residual)
    budget = max_rank - keep
    minimum_scale = tolerance * full_scale
    if method == "SVD":
        u, s, _ = linalg.svd(residual, full_matrices=False, check_finite=False)
    elif method == "RRQR":
        u, triangular, _ = linalg.qr(residual, mode="economic", pivoting=True, check_finite=False)
        s = np.abs(np.diag(triangular))
    elif method == "RAND_SVD" and seed is not None and type(oversample) is int and oversample >= 0:
        rng = np.random.default_rng(seed)
        width = min(min(residual.shape), budget + oversample)
        sketch = residual @ rng.standard_normal((residual.shape[1], width))
        subspace, _ = linalg.qr(sketch, mode="economic", check_finite=False)
        dual, _ = linalg.qr(residual.T @ subspace, mode="economic", check_finite=False)
        subspace, _ = linalg.qr(residual @ dual, mode="economic", check_finite=False)
        u, s, _ = linalg.svd(subspace.T @ residual, full_matrices=False, check_finite=False)
        u = subspace @ u
    else:
        raise ValueError("Declare SVD, RRQR or randomized SVD with a fixed seed")
    extra = min(budget, int(np.count_nonzero(s > minimum_scale)))
    if extra:
        # Keep the exact prefix instead of applying an arbitrary rotation to
        # protected directions when the truncated complement is reorthogonalized.
        tail = u[:, :extra] - q @ (q.T @ u[:, :extra])
        tail, _ = linalg.qr(tail, mode="economic", check_finite=False)
        q = np.column_stack((q, tail))
    return ProtectedBasis(metric, q, keep, s, method)


@dataclass(frozen=True)
class RankEvidence:
    rank: int
    original_residual: float
    energy_error: float
    work_defect: float
    goal_error: float
    preparation_s: float
    online_s: float


@dataclass(frozen=True)
class RankDecision:
    action: str
    rank: int | None
    prepared_step_cost_s: float | None


def select_energy_rank(candidates, *, protected_rank, full_evidence, tolerances, remaining_steps,
                       minimum_relative_gain=0.0):
    """Select a qualified rank by existing original-system gates and full cost.

    Evidence uses the same prepared/online scope and original-order work and
    goal defects for every candidate. A nonfinite result cannot be admitted.
    """
    names = ("original_residual", "energy_error", "work_defect", "goal_error")
    if (type(protected_rank) is not int or protected_rank < 0
            or type(remaining_steps) is not int or remaining_steps < 1
            or not np.isfinite(minimum_relative_gain) or not 0 <= minimum_relative_gain < 1
            or set(tolerances) != set(names)
            or any(not np.isfinite(value) or value < 0 for value in tolerances.values())):
        raise ValueError("Rank qualification requires explicit original-system and economic gates")

    def admissible(row):
        return (isinstance(row, RankEvidence) and type(row.rank) is int and row.rank >= protected_rank
                and all(np.isfinite(getattr(row, name)) and 0 <= getattr(row, name) <= tolerances[name]
                        for name in names)
                and np.isfinite(row.preparation_s) and row.preparation_s >= 0
                and np.isfinite(row.online_s) and row.online_s > 0)

    def cost(row):
        return row.online_s + row.preparation_s / remaining_steps

    if not admissible(full_evidence):
        return RankDecision("HOLD", None, None)
    full_cost = cost(full_evidence)
    eligible = [
        row for row in candidates if admissible(row) and row.rank < full_evidence.rank
        and cost(row) < full_cost * (1.0 - minimum_relative_gain)
    ]
    if not eligible:
        return RankDecision("FULL_ORDER", full_evidence.rank, full_cost)
    best = min(eligible, key=lambda row: (cost(row), row.rank))
    return RankDecision("RETAIN", best.rank, cost(best))
