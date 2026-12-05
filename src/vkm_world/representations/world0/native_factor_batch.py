"""Batch right-hand sides through an admitted scaled and permuted factor."""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve_triangular


class NativeFactorBatch:
    """Apply the existing Cholesky factor without changing the physical solve.

    The caller binds the factor to the required matrix, time step and regime.
    Rows of L are ordered by the given zero-based permutation. The scale uses
    the original coordinate order. Compact storage retains one sparse factor for
    both triangular solves. The default retains a CSC transpose for warm batches.
    """

    def __init__(self, lower, permutation, scale, *, compact=False):
        if type(compact) is not bool:
            raise ValueError("Compact factor storage must be a bool")
        if np.iscomplexobj(lower) or np.iscomplexobj(scale):
            raise ValueError("Native Cholesky data must be real")
        lower = sparse.csc_matrix(lower, dtype=np.float64, copy=True)
        lower.sum_duplicates()
        lower.eliminate_zeros()
        self.size = lower.shape[0]
        permutation = np.asarray(permutation)
        scale = np.asarray(scale, dtype=np.float64)
        if (
            lower.shape != (self.size, self.size)
            or not self.size
            or not np.isfinite(lower.data).all()
            or permutation.shape != (self.size,)
            or permutation.dtype.kind not in "iu"
            or not np.array_equal(np.sort(permutation), np.arange(self.size))
            or scale.shape != (self.size,)
            or not np.isfinite(scale).all()
            or np.any(scale <= 0)
        ):
            raise ValueError("Invalid scaled-permuted native Cholesky data")
        # Canonical CSC columns of a lower factor start at their diagonal.
        # This checks structure without expanding one row index per nonzero.
        starts = lower.indptr[:-1]
        if np.any(np.diff(lower.indptr) == 0) or not np.array_equal(
            lower.indices[starts], np.arange(self.size)
        ):
            raise ValueError("Invalid scaled-permuted native Cholesky data")
        self.diagonal = lower.diagonal()
        if np.any(self.diagonal <= 0):
            raise ValueError("Cholesky requires a strictly positive diagonal")
        self.permutation = permutation.copy()
        self.scale = scale[self.permutation]
        reciprocal = 1.0 / self.diagonal
        # The factor is already an owning copy. Normalize rows in bounded
        # slices instead of converting the sparse factor through COO.
        chunk_size = 1_048_576
        for start in range(0, lower.nnz, chunk_size):
            block = slice(start, start + chunk_size)
            lower.data[block] *= reciprocal[lower.indices[block]]
        self.lower = lower
        # SciPy's CSR triangular path accepts the transposed shared view.
        self.upper = lower.T if compact else lower.T.tocsc()

    def solve(self, rhs):
        """Return one vector or an equally shaped matrix of independent solves."""
        rhs = np.asarray(rhs)
        if rhs.ndim not in (1, 2) or rhs.shape[0] != self.size or not rhs.size:
            raise ValueError("RHS rows must match the admitted native coordinates")
        if np.iscomplexobj(rhs) or not np.isfinite(rhs).all():
            raise ValueError("Finite real RHS required")
        vector = rhs.ndim == 1
        columns = np.asarray(rhs.reshape(self.size, -1), dtype=np.float64)
        ordered = self.scale[:, None] * columns[self.permutation]
        middle = spsolve_triangular(
            self.lower, ordered / self.diagonal[:, None], lower=True, unit_diagonal=True,
            overwrite_b=True,
        )
        solved = spsolve_triangular(
            self.upper, middle, lower=False, unit_diagonal=True, overwrite_b=True,
        ) / self.diagonal[:, None]
        result = np.empty_like(columns)
        result[self.permutation] = self.scale[:, None] * solved
        if not np.isfinite(result).all():
            raise ArithmeticError("Native Cholesky solve returned nonfinite values")
        return result[:, 0] if vector else result
