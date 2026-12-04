"""Exact local condensation and cached response on a declared native physical port."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve, cholesky, eigh, solve_triangular
from scipy.sparse import csr_matrix


def _require(condition, detail):
    if not condition:
        raise ValueError(detail)


def _local_factor(block):
    diagonal = block.diagonal()
    _require(np.all(np.isfinite(diagonal)) and np.all(diagonal > 0), 'Invalid local diagonal')
    scale = 1.0 / np.sqrt(diagonal)
    balanced = scale[:, None] * block * scale[None, :]
    _require(np.allclose(balanced, balanced.T, rtol=0., atol=1e-13),
             'Local block violates congruence symmetry')
    return scale, cho_factor((balanced + balanced.T) / 2, lower=True)


def _local_solve(scaling, factor, rhs):
    scale = scaling if rhs.ndim == 1 else scaling[:, None]
    return scale * cho_solve(factor, scale * rhs, check_finite=False)


class PhysicalPorts:
    """Condense disjoint admitted physical interiors; keep complete coordinates on return."""

    def __init__(self, matrix, internal, groups):
        start = perf_counter()
        self.matrix = csr_matrix(matrix, copy=False)
        n = self.matrix.shape[0]
        self.internal = np.asarray(internal, dtype=np.intp)
        _require(self.matrix.shape == (n, n) and len(self.internal) and
                 np.all(self.internal >= 0) and np.all(self.internal < n) and
                 len(np.unique(self.internal)) == len(self.internal), 'Invalid admitted interior map')
        self.exterior = np.setdiff1d(np.arange(n), self.internal)
        _require(len(self.exterior) > 0, 'Physical condensation requires exterior coordinates')
        cross = self.matrix[self.exterior, :][:, self.internal].tocsr()
        reverse = self.matrix[self.internal, :][:, self.exterior]
        mismatch = cross.T - reverse
        _require(np.max(np.abs(mismatch.data), initial=0.) <= 1e-13 * np.max(np.abs(cross.data), initial=1.),
                 'Native cross block not symmetric')
        self.ports = np.unique(cross.nonzero()[0])
        _require(len(self.ports) > 0, 'Declared port has no exterior coupling')
        self.coupling = cross[self.ports, :].tocsr()
        inside = self.matrix[self.internal, :][:, self.internal].tocoo()
        owner = np.full(len(self.internal), -1, dtype=int)
        extraction_seconds = perf_counter() - start
        self.blocks = []
        local = inside.tocsr()
        for i, block in enumerate(groups):
            block = np.asarray(block, dtype=np.intp)
            _require(len(block) > 0 and np.all(block >= 0) and np.all(block < len(owner))
                     and len(np.unique(block)) == len(block) and np.all(owner[block] < 0),
                     'Interior blocks overlap or contain an unsupported coordinate')
            owner[block] = i
            scaling, factor = _local_factor(local[block, :][:, block].toarray())
            self.blocks.append((block, scaling, factor))
        _require(np.all(owner >= 0) and not np.count_nonzero(inside.data[owner[inside.row] != owner[inside.col]]),
                 'Declared independent physical interior blocks omit or share a coupling')
        actions = []
        for block, scaling, factor in self.blocks:
            actual = self.coupling[:, block]
            touched = np.flatnonzero(np.diff(actual.indptr))
            weighted = _local_solve(scaling, factor, actual[touched, :].toarray().T)
            actions.append((block, touched, weighted))
        from scipy.sparse import coo_matrix

        rows = np.concatenate([np.repeat(block, len(touched)) for block, touched, _ in actions])
        cols = np.concatenate([np.tile(touched, len(block)) for block, touched, _ in actions])
        data = np.concatenate([weights.ravel() for _, _, weights in actions])
        self.lift = coo_matrix((data, (rows, cols)), shape=(len(self.internal), len(self.ports))).tocsr()
        self.lift.eliminate_zeros()
        self.setup = dict(extraction_s=extraction_seconds, local_factor_and_port_cache_s=perf_counter() - start - extraction_seconds,
                          local_blocks=len(self.blocks), interior=len(self.internal), ports=len(self.ports),
                          lift_nnz=self.lift.nnz)

    def source(self, rhs):
        """Return the locally equilibrated interior source and reduced exterior RHS."""
        rhs = np.asarray(rhs)
        _require(rhs.ndim in (1, 2) and rhs.shape[0] == self.matrix.shape[0] and
                 rhs.dtype == np.float64 and np.all(np.isfinite(rhs)), 'Invalid native port RHS')
        inside = np.empty_like(rhs[self.internal])
        for block, scaling, factor in self.blocks:
            inside[block] = _local_solve(scaling, factor, rhs[self.internal[block]])
        outside = rhs[self.exterior].copy()
        outside[self.ports] -= self.coupling @ inside
        return inside, outside

    def recover(self, outside, inside_source):
        result = np.empty((self.matrix.shape[0], *outside.shape[1:]), dtype=outside.dtype)
        result[self.exterior] = outside
        result[self.internal] = inside_source - self.lift @ outside[self.ports]
        return result

    def restricted_factor(self, solve, rhs):
        """Schur inverse is the exterior restriction of the matching full inverse."""
        inside, reduced_rhs = self.source(rhs)
        lifted = np.zeros_like(rhs)
        lifted[self.exterior] = reduced_rhs
        outside = solve(lifted)[self.exterior]
        return self.recover(outside, inside)


class BorderedPortResponse:
    """Use a prior exterior factor and a bounded exact port Green matrix.

    Solve the Schur system using the prior opaque exterior inverse and the
    symmetric port eigensystem. The prior factor never acts as the exact
    inverse of the augmented system. Retained modes affect mechanics only.
    """

    def __init__(self, ports, old_matrix, solve_batch, batch_size=16, congruence_scale=None):
        start = perf_counter()
        _require(1 <= batch_size <= 64, 'Invalid exterior response block size')
        exterior = ports.matrix[ports.exterior, :][:, ports.exterior]
        _require(exterior.shape == old_matrix.shape and (exterior != old_matrix).nnz == 0,
                 'Prior factor does not represent the exact augmented exterior block')
        self.ports = ports
        self.solve_batch = solve_batch
        indices = ports.ports
        n, m = exterior.shape[0], len(indices)
        scale = np.ones(n) if congruence_scale is None else np.asarray(congruence_scale)
        _require(scale.shape == (n,) and np.all(np.isfinite(scale)) and np.all(scale > 0.),
                 'Balanced port witness requires the original finite positive factor scaling')
        self.response = np.empty((n, m), dtype=np.float64, order='F')
        raw_residuals = []
        balanced_residuals = []
        for first in range(0, m, batch_size):
            last = min(first + batch_size, m)
            rhs = np.zeros((n, last - first), dtype=np.float64)
            rhs[indices[first:last], np.arange(last - first)] = 1.
            solved = solve_batch(rhs)
            raw_defect = exterior @ solved - rhs
            defect = np.linalg.norm(scale[:, None] * raw_defect, axis=0) / scale[indices[first:last]]
            _require(np.all(np.isfinite(defect)) and np.max(defect) <= 5e-8,
                     'Prior exact factor failed balanced port Green response residual')
            raw_residuals.extend(np.linalg.norm(raw_defect, axis=0).tolist())
            balanced_residuals.extend(defect.tolist())
            self.response[:, first:last] = solved
        green = self.response[indices, :]
        green_scale = 1. / np.sqrt(green.diagonal())
        similarity = green_scale[:, None] * green * green_scale[None, :]
        asymmetry = float(np.max(np.abs(similarity - similarity.T)))
        _require(asymmetry <= 1e-7, 'Prior port Green matrix is not reciprocal')
        self.lower = cholesky((similarity + similarity.T) / 2, lower=True) / green_scale[:, None]
        update = (ports.coupling @ ports.lift).toarray()
        normalized = self.lower.T @ update @ self.lower
        eig, modes = eigh((normalized + normalized.T) / 2)
        _require(eig[0] >= -1e-8 and eig[-1] < 1. - 1e-10,
                 'Bordered native Schur action violates positive factor stability')
        self.eigenvalues = eig[::-1].copy()
        self.modes = modes[:, ::-1].copy()
        self.setup = dict(seconds=perf_counter() - start, response_bytes=self.response.nbytes,
                          max_unit_load_raw_residual=max(raw_residuals),
                          max_unit_load_balanced_residual=max(balanced_residuals), reciprocal_green_defect=asymmetry,
                          min_eigenvalue=float(eig[0]), max_eigenvalue=float(eig[-1]),
                          minimum_spd_margin=float(1. - eig[-1]), ports=m, batch_size=batch_size)

    def prepare(self, rhs):
        inside, reduced_rhs = self.ports.source(rhs)
        exterior = self.solve_batch(reduced_rhs)
        weight = solve_triangular(self.lower, exterior[self.ports.ports], lower=True, check_finite=False)
        return inside, exterior, self.modes.T @ weight

    def evaluate(self, prepared, rank):
        inside, exterior, modal = prepared
        _require(0 <= rank <= len(self.eigenvalues), 'Rank exceeds the qualified physical port')
        if rank == 0:
            return self.ports.recover(exterior, inside)
        lam = self.eigenvalues[:rank]
        gain = lam / (1. - lam)
        if modal.ndim == 2:
            gain = gain[:, None]
        normalized = self.modes[:, :rank] @ (gain * modal[:rank])
        coeff = solve_triangular(self.lower.T, normalized, lower=False, check_finite=False)
        return self.ports.recover(exterior + self.response @ coeff, inside)

    def solve(self, rhs):
        return self.evaluate(self.prepare(rhs), len(self.eigenvalues))


@dataclass(frozen=True)
class GoalAudit:
    """Use an independently solved dual and retain its residual and comparison floor."""

    matrix: object
    rows: object
    adjoints: np.ndarray
    goal_tolerance: float
    residual_tolerance: float
    absolute_adj_residual_max: float
    pilot_roundoff_floor_m: float

    def check(self, rhs, candidate):
        residual = rhs - self.matrix @ candidate
        rel = float(np.linalg.norm(residual) / max(np.linalg.norm(rhs), 1.))
        goal = float(np.max(np.abs(self.adjoints.T @ residual), initial=0.))
        _require(np.isfinite(rel) and np.isfinite(goal), 'Nonfinite original residual or dual objective')
        accepted = rel <= self.residual_tolerance and goal + self.pilot_roundoff_floor_m <= self.goal_tolerance
        return dict(relative_residual=rel, dual_goal_max_m=goal, passed=bool(accepted))


class AdaptivePortRank:
    """Bracket a candidate with original linear guards, then allow native guards to decide."""

    def __init__(self, solver, audit, ranks, dwell=3):
        self.solver = solver
        self.audit = audit
        self.ranks = tuple(ranks)
        _require(self.ranks == tuple(sorted(set(self.ranks))) and len(self.ranks) and
                 self.ranks[0] >= 0 and self.ranks[-1] == len(solver.eigenvalues) and dwell >= 1,
                 'Adaptive rank ladder must end at the exact physical-port rank')
        self.index = 0
        self.dwell = dwell
        self.streak = 0
        self.calls = []

    def solve(self, rhs):
        begin = perf_counter()
        prepared = self.solver.prepare(rhs)
        lower_rank_probe = self.index > 0 and self.streak >= self.dwell
        first = self.index - 1 if lower_rank_probe else self.index
        trials = []
        for index in range(first, len(self.ranks)):
            rank = self.ranks[index]
            attempt = self.solver.evaluate(prepared, rank)
            metrics = self.audit.check(rhs, attempt)
            trials.append({'rank': rank, **metrics})
            if metrics['passed']:
                self.streak = self.streak + 1 if index == self.index and not lower_rank_probe else 1
                self.index = index
                self.calls.append({'status': 'PASS', 'rank': rank, 'trials': trials, 'seconds': perf_counter() - begin})
                return attempt
        self.calls.append({'status': 'HOLD', 'trials': trials, 'seconds': perf_counter() - begin})
        raise ArithmeticError('No physical port candidate satisfied original FP64 residual and dual goal')
