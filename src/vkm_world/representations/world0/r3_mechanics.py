"""Opt-in R3 mechanical correction on one capability-bound native operator.

The local inverse and both projectors are fixed. The nonlinear NNLS proposal
is only an initial displacement, never a preconditioner for PCG.
"""

from dataclasses import asdict, dataclass

import numpy as np
from scipy import sparse

from .correction_contract import _relative, assess_correction
from .forecast_learning import best_residual_modes, measure_seed_gain
from .forecast_runtime import TrialRejected
from .global_mechanics import GlobalAction
from .pse_decoder import sparse_map
from .solver_capability import iterative_operator, vector


R3_CONTRACT = "AMHF_R3_BALANCED_NATIVE_NNLS_V1"
_MAX_COLUMNS = 256
_EPS = np.finfo(float).eps


def build_r3_global(mechanics, capability, aggregate_basis):
    """Factor [protected, native aggregates] once in energy-scaled coordinates.

    Input aggregates exclude the protected columns. Refuse a dependent union
    instead of silently changing the protected span or device column ordering.
    """
    decoder = mechanics.decoder
    if capability.system_class != "SPD" or capability.method != "PCG":
        raise ValueError("R3 requires an SPD capability")
    if capability.matrix_sha256 != decoder.operator_sha256:
        raise ValueError("R3 capability differs from the native decoder")
    a = iterative_operator(decoder.matrix, capability)
    if (a - a.T).nnz or not 0 <= capability.symmetric_part_defect <= 32 * _EPS:
        raise ValueError("R3 requires the qualified symmetric operator")
    p = decoder.protected
    if (not sparse.issparse(aggregate_basis) or aggregate_basis.ndim != 2
            or aggregate_basis.shape[0] != a.shape[0] or not aggregate_basis.shape[1]
            or not p.shape[1] or p.shape[1] + aggregate_basis.shape[1] > _MAX_COLUMNS):
        raise ValueError("R3 requires small sparse native aggregates and protected columns")
    z = sparse_map(sparse.hstack((p, aggregate_basis), format="csr"))
    energy = np.asarray(z.multiply(a @ z).sum(axis=0)).ravel()
    if not np.isfinite(energy).all() or np.any(energy <= 0):
        raise ValueError("R3 coarse columns need finite positive energy")
    normalized = z.multiply(1. / np.sqrt(energy)).tocsr()
    action = GlobalAction(decoder.matrix, capability, normalized)
    if action.gram_condition > 1e10:
        raise ValueError("R3 protected and aggregate union is numerically dependent")
    return action


def _unity_aggregates(mechanics):
    """P12 unity aggregation, kept sparse through the native lift."""
    overlap = mechanics.two_level
    starts = np.cumsum(np.r_[0, overlap.patch_ranks[:-1]])
    _, component = mechanics.kernel_components()
    groups = np.empty(len(component), dtype=np.int64)
    count = 0
    for label in np.unique(component):
        owners = np.flatnonzero(component == label)
        groups[owners] = count + np.arange(len(owners)) // 32
        count += (len(owners) + 31) // 32
    aggregate = sparse.csr_matrix((np.ones(len(groups)), (np.arange(len(groups)), groups)),
                                  shape=(len(groups), count))
    packed = overlap.basis[:, starts] @ aggregate
    return mechanics.decoder.lift @ sparse.diags(mechanics.inverse_stiffness_root) @ packed


@dataclass(frozen=True)
class R3Stage:
    r: np.ndarray
    p: np.ndarray
    g: np.ndarray
    local: np.ndarray
    h_delta: np.ndarray
    raw: np.ndarray
    guard: np.ndarray
    weights: tuple[float, float]
    q_raw: float | None
    q_guard: float | None
    R_raw: float | None
    R_guard: float | None


def _ratio(error, denominator):
    return _relative(error, denominator) if np.any(denominator) else None


class R3Mechanics:
    """CPU reference. Vectors are in the original constrained coordinates."""

    def __init__(self, mechanics, capability, coarse=None):
        if mechanics.two_level is None:
            raise ValueError("R3 requires a complete packed partition inverse")
        if coarse is None:
            coarse = _unity_aggregates(mechanics)
        self.global_action = build_r3_global(mechanics, capability, coarse)
        self.matrix = mechanics.decoder.matrix
        self.operator_sha256 = mechanics.decoder.operator_sha256
        self.protected = mechanics.decoder.protected
        self.basis = self.global_action.basis
        self._p = GlobalAction(self.matrix, capability, self.basis[:, :self.protected.shape[1]])
        self._local = mechanics.local_precondition

    def project_fine(self, displacement):
        """Apply H = I - QA to a native displacement."""
        return displacement - self.global_action.project(
            displacement, operator_sha256=self.global_action.operator_sha256)

    def decompose(self, b, x, delta=None):
        """Compute both pre-veto directions without altering the stage or teacher."""
        a = self.matrix
        n = a.shape[0]
        b = vector(b, n, "load")
        x = vector(x, n, "stage")
        r = vector(b - a @ x, n, "residual")
        p = self._p(r, operator_sha256=self._p.operator_sha256)
        coarse = self.global_action(r, operator_sha256=self.global_action.operator_sha256)
        g = coarse - p
        local = self.project_fine(self._local(r - a @ coarse))
        h_delta = np.zeros_like(r) if delta is None else self.project_fine(vector(delta, n, "delta"))
        fine = local + h_delta
        raw = vector(p + g + fine, n, "raw")
        update, info = best_residual_modes(a, r, p, (fine, g))
        guard = vector(p + update, n, "guard")
        weights = info["fine_weight"], info["coarse_weight"]
        e_raw = vector(r - a @ raw, n, "raw residual")
        e_guard = vector(r - a @ guard, n, "guard residual")
        return R3Stage(r, p, g, local, h_delta, raw, guard, weights,
                       _ratio(e_raw, r), _ratio(e_guard, r),
                       _ratio(e_raw, b), _ratio(e_guard, b))
