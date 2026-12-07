"""Work-conjugate, multi-coordinate decoding with a protected physical bypass."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.linalg import cholesky, cho_solve

from .pse_features import readonly
from .solver_capability import canonical, matrix_fingerprint


class ResidentPrecisionError(ValueError):
    """The neural input cannot be represented at its qualified precision."""


def sparse_map(entries):
    if np.iscomplexobj(entries):
        raise ValueError("Mechanical maps must be real")
    matrix = sparse.csr_matrix(entries, dtype=np.float64, copy=True)
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    if not np.isfinite(matrix.data).all():
        raise ValueError("Mechanical map coefficients must be finite")
    matrix.sort_indices()
    for array in (matrix.indptr, matrix.indices, matrix.data):
        array.setflags(write=False)
    return matrix


def finite_vector(values, size, name):
    values = np.asarray(values)
    if values.shape != (size,) or np.iscomplexobj(values) or not np.isfinite(values).all():
        raise ValueError(f"{name} requires a finite real vector of length {size}")
    return np.asarray(values, dtype=np.float64)


def canonical_lift(raw_lift, layout, canonical_from_raw):
    """Re-express the same physical lift in canonical learned coordinates."""
    raw_lift = sparse_map(raw_lift)
    if len(canonical_from_raw) != len(layout.kernel_ids) or raw_lift.shape[1] != layout.d_ptr[-1]:
        raise ValueError("Raw lift and canonical maps do not cover the declared local fibers")
    pieces = []
    for lower, upper, item in zip(layout.d_ptr[:-1], layout.d_ptr[1:], canonical_from_raw, strict=True):
        width = upper - lower
        transform = np.asarray(item, dtype=np.float64)
        if transform.shape != (width, width) or not np.isfinite(transform).all():
            raise ValueError("Local lift requires a finite square coordinate map")
        if not width:
            continue
        if np.linalg.cond(transform) > 1e8:
            raise ValueError("Local lift basis change is rank-deficient or ill-conditioned")
        pieces.append(raw_lift[:, lower:upper] @ sparse.csr_matrix(np.linalg.solve(transform, np.eye(width))))
    if not pieces:
        raise ValueError("A decoder requires a nonempty represented mechanical support")
    return sparse_map(sparse.hstack(pieces, format="csr"))


@dataclass(frozen=True)
class DecodedCorrection:
    value: np.ndarray
    global_seed: np.ndarray
    protected_bypass: np.ndarray
    learned_complement: np.ndarray
    protected_defect: float
    learned_modes: tuple[np.ndarray, np.ndarray] | None = None


class PhysicalDecoder:
    """Assemble a correction on a pinned original tangent's constrained coordinates.

    The protected modes span columns Z. The learned part is projected off their
    energy-dual directions, and Z.T(A d - r) is checked on the combined proposal.
    """

    def __init__(self, matrix, operator_sha256, layout, lift, protected, *, equilibrate_protected=False):
        self.matrix = sparse_map(canonical(matrix))
        if matrix_fingerprint(self.matrix) != operator_sha256:
            raise ValueError("Decoder is not bound to the exact original correction operator")
        self.operator_sha256 = operator_sha256
        self.layout = layout
        self.lift = sparse_map(lift)
        self.protected = sparse_map(protected)
        size = self.matrix.shape[0]
        if self.lift.shape != (size, layout.d_ptr[-1]) or not self.lift.shape[1]:
            raise ValueError("Lift must cover every represented mechanical coordinate")
        if self.protected.shape[0] != size or self.protected.shape[1] < 1:
            raise ValueError("Nonempty protected modes must use the original constrained carrier")
        self._check_local_rank()
        self.protected_action = sparse_map(self.matrix @ self.protected)
        if equilibrate_protected:
            energy = np.asarray(self.protected.multiply(self.protected_action).sum(axis=0)).ravel()
            if not np.isfinite(energy).all() or np.any(energy <= 0.):
                raise ValueError("An exact protected mode has no positive, finite energy")
            normalizer = 1. / np.sqrt(energy)
            self.protected = sparse_map(self.protected.multiply(normalizer))
            self.protected_action = sparse_map(self.protected_action.multiply(normalizer))
        gram = (self.protected.T @ self.protected_action).toarray()
        defect = np.linalg.norm(gram - gram.T, ord=np.inf)
        scale = np.linalg.norm(gram, ord=np.inf)
        if not np.isfinite(scale) or scale == 0. or defect > 256 * np.finfo(float).eps * scale:
            raise ValueError("Protected energy Gram is not symmetric on this operator")
        symmetric = (gram + gram.T) * 0.5
        values = np.linalg.eigvalsh(symmetric)
        if values[0] <= 1e-10 * values[-1] or values[0] <= 0.:
            raise ValueError("Protected energy Gram lacks full, positive numerical rank")
        self.lower = readonly(cholesky(symmetric, lower=True))

    def _check_local_rank(self):
        columns = self.lift.tocsc()
        if (columns.shape[0] == columns.shape[1] and np.all(np.diff(columns.indptr) == 1)
                and len(np.unique(columns.indices)) == columns.shape[0]):
            # A scaled permutation has exact rank, even with heterogeneous native units.
            return
        for start, stop in zip(self.layout.d_ptr[:-1], self.layout.d_ptr[1:], strict=True):
            width = stop - start
            if not width:
                continue
            rows = np.unique(columns.indices[columns.indptr[start]:columns.indptr[stop]])
            if len(rows) < width:
                raise ValueError("A represented local mechanical fiber loses rank in its lift")
            local = np.zeros((len(rows), width))
            for mode in range(width):
                begin, end = columns.indptr[start + mode:start + mode + 2]
                local[np.searchsorted(rows, columns.indices[begin:end]), mode] = columns.data[begin:end]
            gram = local.T @ local
            eigenvalues = np.linalg.eigvalsh(gram)
            if eigenvalues[0] <= 1e-12 * eigenvalues[-1] or eigenvalues[0] <= 0.:
                raise ValueError("A represented local mechanical fiber loses rank in its lift")

    def restrict_effort(self, native_vector):
        value = finite_vector(native_vector, self.matrix.shape[0], "Virtual-work covector")
        return self.lift.T @ value

    def lift_motion(self, coefficients):
        value = finite_vector(coefficients, self.lift.shape[1], "Packed mechanical coefficients")
        return self.lift @ value

    def components(self, residual, coefficients, global_seed=None, *, separate_overlap=False):
        """Decode the combined correction or a fine/coarse pair on the same original basis."""
        size = self.matrix.shape[0]
        r = finite_vector(residual, size, "Original residual")
        seed = np.zeros(size) if global_seed is None else finite_vector(global_seed, size, "Bound global correction")
        if separate_overlap:
            fine, coarse = coefficients
            local = np.column_stack((self.lift_motion(fine), self.lift_motion(coarse)))
        else:
            local = self.lift_motion(coefficients)
        if not np.any(r):
            zero = readonly(np.zeros(size))
            modes = (zero, zero) if separate_overlap else None
            return DecodedCorrection(zero, zero, zero, zero, 0., modes)
        dual_target = self.protected.T @ r
        # Use the actual A in covector tests, also when a symmetric original
        # assembly exhibits small ordering asymmetry.
        seed_work = self.protected.T @ (self.matrix @ seed)
        local_action = self.matrix @ local
        local_work = self.protected.T @ local_action
        bypass = self.protected @ cho_solve((self.lower, True), dual_target - seed_work)
        remove = cho_solve((self.lower, True), local_work)
        complement = local - self.protected @ remove
        modes = None
        if separate_overlap:
            mode_force_error = self.protected.T @ (local_action - self.protected_action @ remove)
            scale = np.maximum(1., np.linalg.norm(local_work, axis=0))
            if not np.isfinite(complement).all() or np.any(np.linalg.norm(mode_force_error, axis=0) > 1e-10 * scale):
                raise ValueError("A decoded fine or coarse mode lost a protected physical direction")
            modes = (readonly(complement[:, 0]), readonly(complement[:, 1]))
            complement = modes[0] + modes[1]
        value = seed + bypass + complement
        force_defect = self.protected.T @ (self.matrix @ value) - dual_target
        scale = max(1., np.linalg.norm(dual_target), np.linalg.norm(seed_work), np.linalg.norm(local_work))
        defect = float(np.linalg.norm(force_defect) / scale)
        if not np.isfinite(value).all() or defect > 1e-10:
            raise ValueError("The decoded proposal lost a protected physical direction")
        return DecodedCorrection(readonly(value), readonly(seed), readonly(bypass), readonly(complement), defect, modes)
