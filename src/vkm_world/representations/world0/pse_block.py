"""Packed original mechanical blocks and protected residuals for structured PSE."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.linalg import cho_solve

from .pse_decoder import finite_vector, sparse_map
from .pse_features import readonly


class PackedBlockMechanics:
    """Store the sparse Galerkin carrier; retain signed action on every represented DOF."""

    def __init__(self, decoder):
        self.decoder = decoder
        self.matrix = sparse_map(decoder.lift.T @ (decoder.matrix @ decoder.lift))
        diagonal = self.matrix.diagonal()
        if np.any(diagonal <= 0.) or not np.isfinite(diagonal).all():
            raise ValueError("A positive original Galerkin stiffness scale is required")
        self.diagonal = readonly(diagonal)
        unit = sparse.diags(1. / np.sqrt(diagonal), format="csr")
        self.unit_matrix = sparse_map(unit @ self.matrix @ unit)
        self.owner = readonly(np.repeat(np.arange(len(decoder.layout.kernel_ids)), decoder.layout.d_i))

    def block(self, left, right):
        p = self.decoder.layout.d_ptr
        return self.matrix[p[left]:p[left + 1], p[right]:p[right + 1]]

    def summary(self, rows, columns):
        """Typed edge statistics supplement, and do not replace, the signed block action."""
        a = self.unit_matrix.tocoo()
        n = len(self.decoder.layout.kernel_ids)
        indices = self.owner[a.row], self.owner[a.col]
        shape = (n, n)
        square = sparse.csr_matrix((a.data**2, indices), shape=shape)
        signed = sparse.csr_matrix((a.data, indices), shape=shape)
        count = sparse.csr_matrix((np.ones(a.nnz), indices), shape=shape)
        sample = lambda matrix: np.asarray(matrix[rows, columns]).ravel()
        counts = sample(count)
        return np.column_stack((np.sqrt(sample(square) / np.maximum(counts, 1.)),
                                sample(signed) / np.maximum(counts, 1.), np.log1p(counts)))

    def complement_rhs(self, residual, seed=None):
        decoder = self.decoder
        n = decoder.matrix.shape[0]
        r = finite_vector(residual, n, "Original right hand side")
        g = np.zeros(n) if seed is None else finite_vector(seed, n, "Deterministic global correction")
        if not np.any(r):
            return np.zeros(n), np.zeros(n)
        r_g = r - decoder.matrix @ g
        mode = cho_solve((decoder.lower, True), decoder.protected.T @ r_g)
        base = g + decoder.protected @ mode
        return base, r - decoder.matrix @ base
