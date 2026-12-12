"""Full-domain Galerkin coarse action for a bound native SPD operator."""

from __future__ import annotations

import hashlib

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve, eigvalsh
from scipy.sparse.linalg import LinearOperator

from .solver_capability import (
    _FIXED_CONSTRUCTION,
    FixedPreconditioner,
    iterative_operator,
    vector,
)


def native_operator_digest(matrix):
    """Fingerprint the exact P04 CSR representation, retaining explicit zeros."""
    csr = matrix.tocsr(copy=True)
    csr.sum_duplicates()
    csr.sort_indices()
    digest = hashlib.sha256()
    for array in (
        np.asarray(csr.shape, dtype="<i8"),
        csr.indptr.astype("<i8"),
        csr.indices.astype("<i8"),
        csr.data.astype("<f8", copy=False),
    ):
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


class GlobalAction:
    """An operator-bound full-domain action on original native coordinates.

    A coarse-only action is a correction, with a null space outside the
    Galerkin span. An existing fixed SPD inverse may be combined additively
    or balanced to obtain a PCG preconditioner on the complete support.
    """

    def __init__(self, matrix, capability, basis, *, base=None, balanced=False):
        if capability.system_class != "SPD" or capability.method != "PCG":
            raise ValueError("Galerkin global action requires an SPD capability")
        working = iterative_operator(matrix, capability)
        if base is not None and (
            not isinstance(base, FixedPreconditioner)
            or base._construction is not _FIXED_CONSTRUCTION
            or base.matrix_sha256 != capability.matrix_sha256
            or base.operator.shape != working.shape
        ):
            raise ValueError("Base inverse must be fixed SPD on the same operator")
        if balanced and base is None:
            raise ValueError("Balanced action requires a fixed SPD base inverse")
        if np.iscomplexobj(basis):
            raise ValueError("Expected a real coarse basis")
        z = (
            sparse.csr_matrix(basis, dtype=np.float64, copy=True)
            if sparse.issparse(basis)
            else np.array(basis, dtype=np.float64, copy=True, order="F")
        )
        coefficients = z.data if sparse.issparse(z) else z
        if (
            z.ndim != 2 or z.shape[0] != working.shape[0]
            or not 1 <= z.shape[1] <= z.shape[0]
            or not np.isfinite(coefficients).all()
        ):
            raise ValueError("Coarse basis must be finite and span native coordinates")

        compression = z.T @ (working @ z)
        gram = compression.toarray() if sparse.issparse(compression) else compression
        gram = 0.5 * (gram + gram.T)
        if not np.isfinite(gram).all():
            raise ValueError("Galerkin Gram operator has non-finite coefficients")
        extrema = eigvalsh(gram, subset_by_index=[0, len(gram) - 1])
        margin = 32 * np.finfo(np.float64).eps * extrema[-1]
        if extrema[0] <= max(0.0, margin):
            raise ValueError("Coarse span has dependent or unresolved directions")

        self._matrix = working
        self._capability = capability
        self._basis = z
        self._factor = cho_factor(gram, lower=True, check_finite=False)
        self._base = base
        self._balanced = balanced
        self._operator_sha256 = native_operator_digest(matrix)
        self.rank = z.shape[1]
        self.gram_condition = float(extrema[-1] / extrema[0])

    @property
    def operator_sha256(self):
        return self._operator_sha256

    @property
    def capability(self):
        return self._capability

    @property
    def basis(self):
        """Read-only native CSR snapshot, in the exact order used by the factor."""
        z = sparse.csr_matrix(self._basis, copy=True)
        for array in (z.data, z.indices, z.indptr):
            array.setflags(write=False)
        return z

    @property
    def lower(self):
        """Read-only Cholesky snapshot without cho_factor's unused triangle."""
        lower = np.tril(self._factor[0])
        lower.setflags(write=False)
        return lower

    def _checked_vector(self, value, operator_sha256, name):
        if operator_sha256 != self._operator_sha256:
            raise ValueError("Global action operator identity mismatch")
        return vector(value, self._matrix.shape[0], name)

    def _coarse(self, rhs):
        return self._basis @ cho_solve(
            self._factor, self._basis.T @ rhs, check_finite=False
        )

    def project(self, displacement, *, operator_sha256):
        """Apply the energy projector Q A on native displacement."""
        value = self._checked_vector(displacement, operator_sha256, "displacement")
        return self._coarse(self._matrix @ value)

    def __call__(self, residual, *, operator_sha256):
        rhs = self._checked_vector(residual, operator_sha256, "residual")
        coarse = self._coarse(rhs)
        if self._base is None:
            return coarse
        if not self._balanced:
            return coarse + self._base.operator @ rhs
        fine = self._base.operator @ (rhs - self._matrix @ coarse)
        return coarse + fine - self._coarse(self._matrix @ fine)

    def as_preconditioner(self):
        if self._base is None:
            raise ValueError("Coarse-only correction is singular outside its span")
        composition = "balanced" if self._balanced else "additive"
        def matvec(rhs):
            return self(rhs.ravel(), operator_sha256=self._operator_sha256)

        application = LinearOperator(
            self._matrix.shape,
            matvec=matvec,
            rmatvec=matvec,
            dtype=np.float64,
        )
        return FixedPreconditioner(
            self._capability.matrix_sha256,
            f"{composition} Galerkin / {self._base.title}",
            application,
            _FIXED_CONSTRUCTION,
        )



def fixed_overlapping_schwarz(matrix, capability, interiors):
    """Fixed sum of exact principal local inverses on a covered SPD support."""
    from scipy.sparse.linalg import splu

    if capability.system_class != "SPD" or capability.method != "PCG":
        raise ValueError("Overlapping Schwarz requires an SPD capability")
    working = iterative_operator(matrix, capability)
    count = working.shape[0]
    covered = np.zeros(count, dtype=bool)
    factors = []
    for local in interiors:
        addresses = np.asarray(local)
        if (
            addresses.ndim != 1 or addresses.dtype.kind not in "iu" or not len(addresses)
            or np.any(addresses >= count) or np.any(addresses < 0)
            or np.any(np.diff(addresses.astype(np.int64)) <= 0)
        ):
            raise ValueError("Schwarz local coordinates must be sorted unique native addresses")
        covered[addresses] = True
        factors.append((addresses.copy(), splu(working[addresses][:, addresses].tocsc())))
    if not covered.all():
        raise ValueError("Schwarz restrictions do not cover the full operator")

    def apply(rhs):
        values = rhs.ravel()
        result = np.zeros_like(values)
        for indices, factor in factors:
            result[indices] += factor.solve(values[indices])
        return result

    return FixedPreconditioner(
        capability.matrix_sha256,
        "fixed overlapping principal solves",
        LinearOperator(working.shape, matvec=apply, rmatvec=apply, dtype=np.float64),
        _FIXED_CONSTRUCTION,
    )
