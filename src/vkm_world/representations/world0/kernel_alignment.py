"""Independent physical and latent alignments and linear goal accounting."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import fsum

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu

from .coupled_forms import work_conjugate_transfer
from .ports import PortKind, mechanical_port_basis


def _array(value, ndim, name):
    result = np.array(value, dtype=float, copy=True)
    if result.ndim != ndim or not result.size or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a nonempty finite array of dimension {ndim}")
    result.setflags(write=False)
    return result


def _matrix(value, name):
    return _array(value, 2, name)


def _vector(value, size, name):
    result = _array(value, 1, name)
    if result.shape != (size,):
        raise ValueError(f"{name} must match its coordinate support")
    return result


def _metric(value, size, name):
    a = _matrix(value, name)
    if a.shape != (size, size) or not np.allclose(a, a.T, rtol=1e-12, atol=0.):
        raise ValueError(f"{name} must be a symmetric metric on its declared space")
    try:
        cho_factor(a)
    except np.linalg.LinAlgError as error:
        raise ValueError(f"{name} must be positive definite on its constrained space") from error
    return a


def _maps(left, right):
    a = _matrix(left, "left alignment map")
    b = _matrix(right, "right alignment map")
    if a.shape[0] != b.shape[0]:
        raise ValueError("both maps must reach the same declared comparison dimension")
    return a, b


@dataclass(frozen=True)
class PhysicalAlignment:
    """Work-conjugate maps into one declared oriented physical trace space.

    Trace coordinates are displacements [m]. Pullback accepts integrated force
    covectors [N], or caller-supplied traction [Pa] and quadrature [m²]. Metric
    adjoints are a separate operation. Contact remains a distinct law.
    """

    left: np.ndarray
    right: np.ndarray
    left_metric: np.ndarray
    right_metric: np.ndarray
    port_metric: np.ndarray
    support_id: str
    kind: PortKind = PortKind.MECHANICAL
    physical_frame: np.ndarray | None = None

    def __post_init__(self):
        a, b = _maps(self.left, self.right)
        if not isinstance(self.support_id, str) or not self.support_id or not isinstance(self.kind, PortKind) or self.kind not in (PortKind.MECHANICAL, PortKind.CONTACT):
            raise ValueError("physical support identity and mechanical or contact kind are required")
        object.__setattr__(self, "left", a)
        object.__setattr__(self, "right", b)
        for attr, dim in (("left_metric", a.shape[1]), ("right_metric", b.shape[1]), ("port_metric", a.shape[0])):
            object.__setattr__(self, attr, _metric(getattr(self, attr), dim, attr))
        if self.physical_frame is not None:
            frame = _matrix(self.physical_frame, "physical frame")
            if a.shape[0] != 3 or frame.shape != (3, 3) or not np.allclose(frame @ frame.T, np.eye(3), atol=1e-12, rtol=0.) or np.linalg.det(frame) <= 0.:
                raise ValueError("a right-handed orthonormal physical trace frame is required")
            object.__setattr__(self, "physical_frame", frame)

    @classmethod
    def from_oriented_vectors(cls, left, right, left_metric, right_metric, port_metric,
                              support_id, normal, tangent, opposite_normal, *, kind=PortKind.MECHANICAL):
        """Transform three-vector traces, retaining the declared frame and its metric."""
        basis = mechanical_port_basis(normal, tangent, opposite_normal)
        a, b = _maps(left, right)
        if a.shape[0] != 3:
            raise ValueError("the oriented face frame requires three trace components")
        return cls(basis @ a, basis @ b, left_metric, right_metric, port_metric, support_id, kind, basis)

    def jump(self, left, right):
        """Left minus right trace; contact requires its own normal/gap law."""
        return self.left @ _vector(left, self.left.shape[1], "left displacement") - self.right @ _vector(
            right, self.right.shape[1], "right displacement")

    def pullback(self, force):
        f = _vector(force, self.left.shape[0], "integrated port force")
        return self.left.T @ f, -(self.right.T @ f)

    def traction_pullback(self, traction, weights):
        return (work_conjugate_transfer(self.left, traction, weights),
                -work_conjugate_transfer(self.right, traction, weights))

    def adjoint(self, port_vector):
        y = self.port_metric @ _vector(port_vector, self.left.shape[0], "port vector")
        left = cho_solve(cho_factor(self.left_metric), self.left.T @ y)
        right = cho_solve(cho_factor(self.right_metric), self.right.T @ y)
        return left, -right

    def penalty_matrix(self, weight):
        """PSD tied-interface bilinear term; a contact jump cannot use it."""
        if self.kind is not PortKind.MECHANICAL:
            raise ValueError("contact must use its declared gap or slip law")
        w = _metric(weight, self.left.shape[0], "bilinear weight")
        delta = np.column_stack((self.left, -self.right))
        return delta.T @ w @ delta

    def span_mismatch(self, *, rtol=1e-12):
        """Compare represented port directions in the declared metric."""
        if not np.isfinite(rtol) or not 0 < rtol < 1:
            raise ValueError("relative rank cutoff must be in (0, 1)")
        metric_root = np.linalg.cholesky(self.port_metric).T

        def projector(a):
            vectors, singular, _ = np.linalg.svd(metric_root @ a, full_matrices=False)
            kept = vectors[:, singular > rtol * singular[0]]
            return kept @ kept.T

        return float(np.linalg.norm(projector(self.left) - projector(self.right), ord=2))

    def reframe(self, left_basis, right_basis):
        """Transform local representations, preserving the common trace frame."""
        a, b = _matrix(left_basis, "left basis"), _matrix(right_basis, "right basis")
        for old, change in ((self.left, a), (self.right, b)):
            n = old.shape[1]
            if change.shape != (n, n) or np.linalg.matrix_rank(change) != n:
                raise ValueError("a frame change must be square and invertible")
        return PhysicalAlignment(self.left @ a, self.right @ b, a.T @ self.left_metric @ a,
                                 b.T @ self.right_metric @ b, self.port_metric, self.support_id, self.kind, self.physical_frame)


@dataclass(frozen=True)
class LatentAlignment:
    """Rectangular maps for learned features carrying no physical authority."""

    left: np.ndarray
    right: np.ndarray

    def __post_init__(self):
        a, b = _maps(self.left, self.right)
        object.__setattr__(self, "left", a)
        object.__setattr__(self, "right", b)

    def difference(self, left, right):
        return self.left @ _vector(left, self.left.shape[1], "left feature") - self.right @ _vector(
            right, self.right.shape[1], "right feature")


@dataclass(frozen=True)
class LinearGoalErrors:
    signed: np.ndarray
    conservative: np.ndarray
    component_conservative: Mapping[str, np.ndarray]
    adjoint_relative_residual: float


def linear_goal_errors(matrix, rhs, approximation, goals, groups, *, adjoint_rtol=1e-10,
                       adjoint_solve=None):
    """Evaluate exact-adjoint DWR for one fixed linear assembled system.

    ``goals`` has one row per functional; ``groups`` owns each assembled
    coordinate once, including a separate shared-port ownership where needed.
    The nonnegative sum is conservative in exact arithmetic. The adjoint
    residual is a numerical verification, with no nonlinear/event bound.
    For a block of independent load cases, RHS and approximations are
    native-DOF by case and the returned estimates are goal by case. All cases
    share the same matrix, partition and verified adjoint solve.
    An optional existing transposed-system solver receives the goal columns.
    Its answers pass the same original-system residual check as the default.
    """
    k = csc_matrix(matrix, dtype=float)
    n = k.shape[0]
    if not n or k.shape[1] != n or not np.isfinite(k.data).all() or not 0 < adjoint_rtol < 1:
        raise ValueError("finite square matrix and a positive relative adjoint tolerance required")
    dimension = np.ndim(rhs)
    if dimension not in (1, 2):
        raise ValueError("right-hand side must be a vector or a block of columns")
    f = _array(rhs, dimension, "right-hand side")
    trial = _array(approximation, dimension, "approximation")
    if f.shape[0] != n or trial.shape != f.shape:
        raise ValueError("right-hand side and approximation must share native coordinates and columns")
    g = _matrix(goals, "goal rows")
    if g.shape[1] != n or not groups:
        raise ValueError("goals and residual ownership must identify the assembled coordinates")
    owned = set()
    groups_by_index = {}
    for label, positions in groups.items():
        ix = np.asarray(positions)
        if ix.ndim != 1 or (ix.size and ix.dtype.kind not in "iu") or np.any(ix < 0) or np.any(ix >= n):
            raise ValueError("residual ownership requires native integer coordinates")
        new = set(ix.tolist())
        if len(new) != len(ix) or owned & new:
            raise ValueError("double-counted assembled DOF in goal accounting")
        owned.update(new)
        groups_by_index[label] = ix.astype(int, copy=False)
    if len(owned) != n:
        raise ValueError("goal accounting omitted assembled DOFs")
    adjoints = (splu(k).solve(g.T, trans="T") if adjoint_solve is None
                else np.asarray(adjoint_solve(g.T.copy()), dtype=float))
    if adjoints.shape != g.T.shape or not np.isfinite(adjoints).all():
        raise ValueError("adjoint solver returned nonfinite values or a different goal support")
    error = k.T @ adjoints - g.T
    relative = float((np.linalg.norm(error, axis=0) / np.maximum(np.linalg.norm(g, axis=1), np.finfo(float).tiny)).max())
    if not np.isfinite(relative) or relative > adjoint_rtol:
        raise ValueError("adjoint residual exceeds the declared linear qualification")
    residual = f - k @ trial
    abs_residual = np.abs(residual)
    components = {
        label: np.abs(adjoints[ix]).T @ abs_residual[ix]
        for label, ix in groups_by_index.items()
    }
    return LinearGoalErrors(adjoints.T @ residual, sum(components.values()), components, relative)


@dataclass(frozen=True)
class GoalCandidate:
    action: str
    errors: Sequence[float] | None
    wall_s: float
    bytes_required: int
    guards_pass: bool


@dataclass(frozen=True)
class GoalDecision:
    action: str
    alternative_index: int | None
    meets_budget: bool


def choose_goal_action(current: GoalCandidate, alternatives: Sequence[GoalCandidate], tolerances, *,
                       memory_bytes_limit: int, stable_steps: int, coarsen_dwell_steps: int) -> GoalDecision:
    """Select a measured route under independently supplied physical guards.

    An unknown error budget cannot qualify a representation. Solver switches
    require lower measured cost, and only coarsening has a dwell period.
    """
    budget = _array(tolerances, 1, "positive goal tolerances")
    counts = (stable_steps, coarsen_dwell_steps, memory_bytes_limit)
    if np.any(budget <= 0.) or any(not isinstance(n, int) or isinstance(n, bool) or n < 0 for n in counts) or memory_bytes_limit == 0:
        raise ValueError("positive budgets and nonnegative dwell are required")

    def severity(item):
        if (not np.isfinite(item.wall_s) or item.wall_s <= 0. or type(item.bytes_required) is not int
                or item.bytes_required < 0):
            raise ValueError("Nonnegative allocation and positive measured wall cost required")
        if item.errors is None:
            return None
        errors = _vector(item.errors, len(budget), "goal indicators")
        if np.any(errors < 0.):
            raise ValueError("Nonnegative goal bounds required")
        return float(np.max(errors / budget))

    baseline = severity(current)
    enrichments = {"REFINE", "ENRICH", "REFINE_TIME"}
    repairs = enrichments | {"REBUILD", "SWITCH_SOLVER", "FALLBACK"}
    if current.action != "CURRENT" or any(x.action not in repairs | {"COARSEN"} for x in alternatives):
        raise ValueError("Use a recognized current, adaptation or solver action")
    scores = [(i, item, severity(item)) for i, item in enumerate(alternatives)]
    safe = [(i, item, score) for i, item, score in scores
            if item.guards_pass and item.bytes_required <= memory_bytes_limit and score is not None]
    if (current.guards_pass and current.bytes_required <= memory_bytes_limit
            and baseline is not None and baseline <= 1):
        cheaper_actions = {"SWITCH_SOLVER"}
        if stable_steps >= coarsen_dwell_steps:
            cheaper_actions.add("COARSEN")
        candidates = [(i, item, score) for i, item, score in safe
                      if item.action in cheaper_actions and score <= 1 and item.wall_s < current.wall_s]
        if candidates:
            i, item, _ = min(candidates, key=lambda x: (x[1].wall_s, x[2], x[0]))
            return GoalDecision(item.action, i, True)
        return GoalDecision("RETAIN", None, True)
    # An invalid physical candidate has no quantitative basis for comparing goal errors.
    accepted = [(i, item, score) for i, item, score in safe if item.action in repairs and score <= 1]
    if accepted:
        i, item, _ = min(accepted, key=lambda x: (x[1].wall_s, x[2], x[0]))
        return GoalDecision(item.action, i, True)
    if current.guards_pass and baseline is not None:
        refinements = [(i, item, score) for i, item, score in safe
                       if item.action in enrichments and score < baseline]
        if refinements:
            i, item, _ = max(refinements, key=lambda x: ((baseline - x[2]) / x[1].wall_s, -x[0]))
            return GoalDecision(item.action, i, False)
    return GoalDecision("HOLD", None, False)


GOAL_ERROR_COMPONENTS = (
    "space", "time", "reduction", "memory", "algebraic", "transfer", "precision", "observation",
)
_GOAL_ERROR_KINDS = frozenset({
    "SIGNED_ESTIMATE", "CONSERVATIVE_BOUND", "STATISTICAL_ESTIMATE", "OBSERVED_DISCREPANCY",
    "UNRESOLVED_REMAINDER",
})


@dataclass(frozen=True)
class GoalErrorTerm:
    component: str
    kind: str
    values: Sequence[float] | None


@dataclass(frozen=True)
class GoalErrorBudget:
    scope: str
    goals: tuple[str, ...]
    tolerances: np.ndarray
    components: tuple[GoalErrorTerm, ...]
    conservative_bound: np.ndarray | None
    unresolved: tuple[str, ...]

    @property
    def meets_budget(self) -> bool | None:
        if self.conservative_bound is None:
            return None
        return bool(np.all(self.conservative_bound <= self.tolerances))


def assess_goal_error_budget(scope: str, goals: Sequence[str], tolerances,
                             terms: Sequence[GoalErrorTerm]) -> GoalErrorBudget:
    """Combine declared per-goal bounds only where all contributions are qualified.

    The caller binds the goal coordinates, units, horizon and independent proof
    for each supplied bound to scope. Estimates and observed discrepancies remain
    present in the readback. Triangle aggregation does not assume independence.
    """
    names = tuple(goals)
    count = len(names)
    budget = _vector(tolerances, count, "goal tolerances")
    if not scope or any(not name for name in names) or len(set(names)) != count or np.any(budget <= 0):
        raise ValueError("A scope, distinct goals and positive tolerances are required")
    components = {}
    for term in terms:
        if (term.component not in GOAL_ERROR_COMPONENTS or term.component in components
                or term.kind not in _GOAL_ERROR_KINDS):
            raise ValueError("Use one recognised evidence classification per error component")
        if term.kind == "UNRESOLVED_REMAINDER":
            if term.values is not None:
                raise ValueError("Unresolved remainder takes no bound value")
            values = None
        else:
            values = _vector(term.values, count, term.component)
            if term.kind != "SIGNED_ESTIMATE" and np.any(values < 0):
                raise ValueError("Unsigned error evidence must be nonnegative")
        components[term.component] = GoalErrorTerm(term.component, term.kind, values)
    ordered = tuple(components.get(name, GoalErrorTerm(name, "UNRESOLVED_REMAINDER", None))
                    for name in GOAL_ERROR_COMPONENTS)
    unresolved = tuple(term.component for term in ordered if term.kind != "CONSERVATIVE_BOUND")
    bound = None
    if not unresolved:
        # Accurate summation and outward rounding keep roundoff from lowering the bound.
        bound = np.array([fsum(term.values[i] for term in ordered) for i in range(count)])
        np.nextafter(bound, np.inf, out=bound, where=bound > 0)
        if not np.isfinite(bound).all():
            raise ValueError("Combined goal error bound overflows")
        bound.setflags(write=False)
    return GoalErrorBudget(scope, names, budget, ordered, bound, unresolved)


@dataclass(frozen=True)
class GoalActionProfile:
    action: str
    budget: GoalErrorBudget
    wall_s: float
    ram_bytes: int
    vram_bytes: int
    guards_pass: bool


def goal_action_front(current: GoalErrorBudget, alternatives: Sequence[GoalActionProfile], *,
                      ram_limit: int, vram_limit: int) -> tuple[tuple[GoalActionProfile, float | None], ...]:
    """Return qualified nondominated actions with normalized error reduction per second.

    An unresolved action cannot become a bound-backed route. When the current
    action is unresolved, eligible choices remain available but have no measured
    reduction score. The full wall cost is supplied by the existing dispatcher.
    """
    if any(type(size) is not int or size < 0 for size in (ram_limit, vram_limit)):
        raise ValueError("Memory limits must be nonnegative byte counts")
    admissible = []
    baseline = current.conservative_bound
    for option in alternatives:
        result = option.budget
        if (result.scope != current.scope or result.goals != current.goals
                or not np.array_equal(result.tolerances, current.tolerances)):
            raise ValueError("Goal actions need the same scope, goals and tolerances")
        if (not np.isfinite(option.wall_s) or option.wall_s <= 0
                or any(type(size) is not int or size < 0 for size in (option.ram_bytes, option.vram_bytes))):
            raise ValueError("Goal actions require finite positive elapsed time and valid memory")
        if (not option.guards_pass or option.ram_bytes > ram_limit or option.vram_bytes > vram_limit
                or result.conservative_bound is None):
            continue
        normalized = result.conservative_bound / current.tolerances
        objective = tuple(normalized) + (option.wall_s, option.ram_bytes, option.vram_bytes)
        score = None
        if baseline is not None:
            reduced = np.max(baseline / current.tolerances) - np.max(normalized)
            score = float(reduced / option.wall_s)
        admissible.append((option, score, objective))

    def dominates(left, right):
        pairs = tuple(zip(left, right, strict=True))
        return all(a <= b for a, b in pairs) and any(a < b for a, b in pairs)

    return tuple((option, score) for option, score, objective in admissible
                 if not any(dominates(other, objective) for _, _, other in admissible))
