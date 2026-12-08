"""Bounded projected spectral generation in a qualified native SPD space."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from itertools import islice
import json

import numpy as np
from scipy import sparse
from scipy.linalg import eigh


GENERATOR = "amhf-hp-r1-krylov/1"


@dataclass(frozen=True)
class KrylovStart:
    """An original-coordinate RHS or read-back residual and its stable source ID."""

    rhs: np.ndarray
    kind: str
    source_id: str


@dataclass(frozen=True)
class KrylovDirection:
    rhs: np.ndarray
    prescribed_motion: np.ndarray
    metadata: dict


def _fp64_vector(vector, n):
    values = np.asarray(vector)
    if values.dtype != np.float64 or values.shape != (n,) or not np.isfinite(values).all():
        raise ValueError("Expected a finite original-coordinate FP64 vector")
    return values


def _normalized(vector):
    # Avoid underflow for small RHS and overflow in the norm of large probes.
    largest = float(np.max(np.abs(vector)))
    if largest == 0. or not np.isfinite(largest):
        return None
    scaled = vector / largest
    return scaled / np.linalg.norm(scaled)


def _pin_vector(vector):
    return sha256(np.ascontiguousarray(vector, dtype="<f8").tobytes()).hexdigest()


def diagonal_smoother_start(matrix, start, preconditioner_diagonal=None):
    """Emit the original read-back residual after one fixed SPD line correction."""
    rhs = _fp64_vector(start.rhs, matrix.shape[0])
    diagonal = matrix.diagonal() if preconditioner_diagonal is None else preconditioner_diagonal
    diagonal = _fp64_vector(diagonal, len(rhs))
    if np.any(diagonal <= 0.):
        raise ValueError("The smoother diagonal is not positive")
    amplitude = np.max(np.abs(rhs))
    if amplitude == 0.:
        raise ValueError("The smoother start requires a nonzero RHS")
    normalized_rhs = rhs / amplitude
    correction = normalized_rhs / diagonal
    image = matrix @ correction
    numerator = np.dot(normalized_rhs, correction)
    denominator = np.dot(correction, image)
    if not np.isfinite((numerator, denominator)).all() or min(numerator, denominator) <= 0.:
        raise ValueError("The smoother step has no positive, finite energy denominator")
    iterate = amplitude * ((numerator / denominator) * correction)
    return KrylovStart(rhs - matrix @ iterate, "diagonal_smoother_residual", start.source_id)


def _push_basis(direction, basis, size, tolerance):
    normalized = _normalized(direction)
    if normalized is None:
        return size
    previous = basis[:, :size]
    for _ in range(2):
        normalized -= previous @ (previous.T @ normalized)
    modulus = np.linalg.norm(normalized)
    if modulus <= tolerance:
        return size
    basis[:, size] = normalized / modulus
    return size + 1


def _select_bands(count, limit):
    """Non-overlapping picks from low, intermediate and high projected bands."""
    cuts = np.array_split(np.arange(count), 3)
    for label, band in zip(("low", "intermediate", "high"), cuts, strict=True):
        if not len(band):
            continue
        if label == "low":
            selected = band[:limit]
        elif label == "high":
            selected = band[-limit:]
        else:
            offsets = (np.arange(min(limit, len(band))) + .5) * len(band) / min(limit, len(band))
            selected = band[offsets.astype(int)]
        for index in selected:
            yield label, int(index)


def krylov_directions(matrix, starts, *, seed, basis_size=24, modes_per_band=2,
                      preconditioner_diagonal=None, interface_mask=None,
                      rank_tolerance=1e-11, ritz_tolerance=1e-3,
                      solve_original=None, inverse_steps=0):
    """Expand actual RHS/residual seeds by the matrix-free action M^-1/2 A M^-1/2.

    The caller binds the trusted SPD operator and provenance of its original DOFs.
    Positive diagonal M gives the equivalent generalized problem A d = λ M d.
    A poorly converged full-space Ritz pair is labelled as a projected probe.
    A prescribed motion's strict supervised admission belongs to the teacher.
    An optional original-coordinate factor solve supplies inverse Krylov steps
    only if each solve passes the original FP64 residual check.
    """
    if not sparse.isspmatrix_csr(matrix) or matrix.dtype != np.float64:
        raise ValueError("Krylov generation requires the original FP64 CSR operator")
    n, cols = matrix.shape
    if n != cols or n < 2:
        raise ValueError("Krylov generation requires a square SPD space")
    if type(basis_size) is not int or not 2 <= basis_size <= 96:
        raise ValueError("Projected basis size must be an integer in [2, 96]")
    if type(modes_per_band) is not int or not 1 <= modes_per_band <= 16:
        raise ValueError("Modes per band must be an integer in [1, 16]")
    if not (0. < rank_tolerance < 1. and 0. < ritz_tolerance < 1.):
        raise ValueError("Krylov qualification tolerances must lie inside (0, 1)")
    if (type(inverse_steps) is not int or not 0 <= inverse_steps <= basis_size
            or (inverse_steps and not callable(solve_original))):
        raise ValueError("Inverse steps require a bound original-coordinate factor solve")
    if interface_mask is not None:
        interface_mask = np.asarray(interface_mask)
        if interface_mask.dtype != np.bool_ or interface_mask.shape != (n,):
            raise ValueError("The interface mask must bind to the original operator")
    diagonal = matrix.diagonal() if preconditioner_diagonal is None else preconditioner_diagonal
    diagonal = _fp64_vector(diagonal, n)
    if np.any(diagonal <= 0.):
        raise ValueError("The generalized SPD metric requires a positive diagonal")
    metric = "qualified_jacobi" if preconditioner_diagonal is None else "supplied_spd_diagonal"
    scaling = 1. / np.sqrt(diagonal)
    capacity = min(basis_size, n)
    basis = np.empty((n, capacity), dtype=np.float64, order="F")
    image = np.empty_like(basis, order="F")
    sources = []
    rng = np.random.default_rng(seed)
    starts = list(islice(starts, 2 * capacity + 1))
    if len(starts) > 2 * capacity:
        raise ValueError("Choose a bounded set of at most twice the basis capacity of starts")
    size = 0
    for index in rng.permutation(len(starts)):
        if size == capacity:
            break
        start = starts[int(index)]
        if not isinstance(start, KrylovStart) or not start.kind or not start.source_id:
            raise ValueError("Each start must identify its RHS or residual source")
        rhs = _fp64_vector(start.rhs, n)
        accepted = _push_basis(scaling * rhs, basis, size, rank_tolerance)
        sources.append(dict(kind=start.kind, source_id=start.source_id, rhs_sha256=_pin_vector(rhs),
                            independent=accepted > size))
        size = accepted
    start_rank = size
    if size == 0:
        raise ValueError("No nonzero finite start builds a Krylov basis")

    position = 0
    inverse_readback = []
    while position < size:
        vector = basis[:, position]
        image[:, position] = scaling * (matrix @ (scaling * vector))
        if size < capacity:
            previous = size
            if len(inverse_readback) < inverse_steps:
                inverse_rhs = vector / scaling
                motion = _fp64_vector(solve_original(inverse_rhs), n)
                relative = np.linalg.norm(inverse_rhs - matrix @ motion) / np.linalg.norm(inverse_rhs)
                admitted = bool(np.isfinite(relative) and relative < 1e-10)
                if admitted:
                    size = _push_basis(motion / scaling, basis, size, rank_tolerance)
                inverse_readback.append(dict(basis_position=position, admitted=admitted,
                                             expanded_basis=size > previous,
                                             original_relative=float(relative) if np.isfinite(relative) else None))
            if size == previous:
                size = _push_basis(image[:, position], basis, size, rank_tolerance)
        position += 1
    basis = basis[:, :size]
    image = image[:, :size]
    orthogonality = float(np.max(np.abs(basis.T @ basis - np.eye(size))))
    projected = basis.T @ image
    projected_norm = np.linalg.norm(projected, ord="fro")
    if not np.isfinite(projected_norm) or projected_norm <= 0.:
        raise ValueError("The original operator failed the projected action check")
    symmetry = float(np.linalg.norm(projected - projected.T, ord="fro") / projected_norm)
    if not np.isfinite(orthogonality) or max(orthogonality, symmetry) > 5e-10:
        raise ValueError("The projected operator or basis failed the FP64 orthogonality/symmetry check")
    eigenvalues, eigenvectors = eigh((projected + projected.T) / 2., check_finite=True)
    if np.any(eigenvalues <= 0.):
        raise ValueError("A projected Ritz value is not positive on the bound SPD space")

    report = dict(generator=GENERATOR, seed=int(seed), metric=metric, metric_diagonal_sha256=_pin_vector(diagonal),
                  size=size, start_rank=start_rank, breakdown=size < capacity,
                  start_candidates=len(starts), starts_attempted=sources,
                  inverse_steps_requested=inverse_steps, inverse_readback=inverse_readback,
                  orthogonality_max=orthogonality, projected_symmetry_rel=symmetry,
                  ritz_relative_tolerance=ritz_tolerance, rank_tolerance=rank_tolerance,
                  projected_eigenvalues=eigenvalues.tolist(), symmetry_tolerance=5e-10)
    report["basis_id"] = sha256(json.dumps(report, sort_keys=True, allow_nan=False).encode()).hexdigest()
    selections = list(_select_bands(size, modes_per_band))
    directions = []
    for band, index in selections:
        coefficients = eigenvectors[:, index]
        z = basis @ coefficients
        motion = scaling * z
        rhs = matrix @ motion
        value = float(eigenvalues[index])
        action = scaling * rhs
        residual = action - value * z
        denominator = max(np.linalg.norm(action), value)
        defect = float(np.linalg.norm(residual) / denominator)
        projected_defect = float(np.linalg.norm(basis.T @ residual) / denominator)
        if not np.isfinite((defect, projected_defect)).all() or projected_defect > 5e-10:
            raise ValueError("Rayleigh–Ritz projection failed independent original-operator readback")
        metadata = _direction_metadata(report, band, z, rhs, interface_mask)
        metadata.update(ritz_value=value, ritz_relative_defect=defect,
                        ritz_projected_relative_defect=projected_defect,
                        ritz_full_space_resolved=defect <= ritz_tolerance)
        directions.append(KrylovDirection(rhs, motion, metadata))
    if size >= 3:
        # Equal projected elastic energy in the extremal components.
        coefficients = eigenvectors[:, [0, -1]] @ (1. / np.sqrt(eigenvalues[[0, -1]]))
        z = basis @ _normalized(coefficients)
        motion = scaling * z
        rhs = matrix @ motion
        metadata = _direction_metadata(report, "mixed_extremes", z, rhs, interface_mask)
        metadata.update(ritz_full_space_resolved=False, source_ritz_values=eigenvalues[[0, -1]].tolist(),
                        mixture="equal_projected_elastic_energy")
        directions.append(KrylovDirection(rhs, motion, metadata))
    return directions, report


def _direction_metadata(report, band, scaled_motion, rhs, mask):
    unit_load = _normalized(rhs)
    if unit_load is None:
        raise ValueError("A projected direction did not generate a finite nonzero original load")
    return dict(origin="krylov_spectral", kind="manufactured_krylov", generator=GENERATOR,
                seed=report["seed"], basis_id=report["basis_id"], band=band, rhs_sha256=_pin_vector(rhs),
                generalized_metric=report["metric"], effective_rhs_support=float(1. / np.sum(unit_load**4)),
                interface_motion_fraction=(None if mask is None else float(np.sum(scaled_motion[mask]**2))))


class DirectionalCoverage:
    """Streaming CountSketch second moments in bounded load and response spaces."""

    def __init__(self, dimension, *, seed, width=128):
        if type(dimension) is not int or dimension <= 0 or type(width) is not int or not 2 <= width <= 512:
            raise ValueError("Invalid operator dimension or sketch width")
        self.dimension = dimension
        self.seed = int(seed)
        self.width = width
        rng = np.random.default_rng(self.seed)
        self.buckets = rng.integers(width, size=dimension)
        self.signs = rng.choice((-1., 1.), size=dimension)
        self.load_cov = np.zeros((width, width))
        self.response_cov = np.zeros_like(self.load_cov)
        self.loads = self.responses = self.sketch_nulls = 0
        self.max_leverage = self.leverage_sum = 0.

    def _project(self, vector):
        unit = _normalized(vector)
        if unit is None:
            return None
        return _normalized(np.bincount(self.buckets, self.signs * unit, minlength=self.width))

    def _coordinates(self, rhs, diagonal_scale, response):
        scale = _fp64_vector(diagonal_scale, self.dimension)
        if np.any(scale <= 0.):
            raise ValueError("Coverage scale must be positive in the bound original coordinates")
        load = _fp64_vector(rhs, self.dimension)
        motion = None if response is None else _fp64_vector(response, self.dimension)
        return self._project(scale * load), None if motion is None else self._project(motion / scale)

    def novelty(self, rhs, diagonal_scale, *, response=None):
        """Return one minus mean squared cosine in the normalized sketch."""
        load, motion = self._coordinates(rhs, diagonal_scale, response)
        return dict(load=_novelty(load, self.load_cov, self.loads),
                    response=_novelty(motion, self.response_cov, self.responses))

    def add(self, rhs, diagonal_scale, *, response=None):
        load, motion = self._coordinates(rhs, diagonal_scale, response)
        novelty = _novelty(load, self.load_cov, self.loads)
        if load is None:
            self.sketch_nulls += 1
        else:
            self.load_cov += np.outer(load, load)
            self.loads += 1
            self.max_leverage = max(self.max_leverage, novelty)
            self.leverage_sum += novelty
        if motion is not None:
            self.response_cov += np.outer(motion, motion)
            self.responses += 1

    def report(self):
        return dict(method="signed_countsketch_normalized_second_moment", seed=self.seed, width=self.width,
                    load=_covariance_report(self.load_cov, self.loads),
                    response=_covariance_report(self.response_cov, self.responses),
                    null_load_projections=self.sketch_nulls,
                    max_incremental_novelty=self.max_leverage if self.loads else None,
                    mean_incremental_novelty=self.leverage_sum / self.loads if self.loads else None)


def _novelty(vector, covariance, count):
    if vector is None:
        return None
    return float(np.clip(1. - vector @ covariance @ vector / count, 0., 1.)) if count else 1.


def _covariance_report(covariance, count):
    if not count:
        return dict(count=0, effective_rank=None, participation_ratio=None,
                    principal_energy_fraction=[], principal_sketch_directions=[])
    values, vectors = eigh(covariance / count, check_finite=True)
    positive = values > np.finfo(float).eps * len(values) * values[-1]
    probabilities = values[positive] / np.sum(values[positive])
    top = min(3, len(probabilities))
    return dict(count=count, effective_rank=float(np.exp(-np.dot(probabilities, np.log(probabilities)))),
                participation_ratio=float(1. / np.dot(probabilities, probabilities)),
                principal_energy_fraction=probabilities[-top:][::-1].tolist(),
                principal_sketch_directions=vectors[:, -top:].T[::-1].tolist())
