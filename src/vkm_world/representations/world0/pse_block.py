"""Packed original mechanical blocks and protected residuals for structured PSE."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.linalg import cho_solve
from scipy.sparse.csgraph import connected_components

from .pse_decoder import finite_vector, sparse_map
from .pse_features import readonly


def normalize_residual(covector, inverse_stiffness_root):
    """Return the unit whitened covector and its row-wise FP64 energy amplitude."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        whitened = covector * inverse_stiffness_root
    if not np.isfinite(whitened).all() or np.any((covector != 0.) & (whitened == 0.)):
        raise ValueError("Galerkin residual whitening is outside FP64 precision")
    peak = np.max(np.abs(whitened), axis=1)
    with np.errstate(over="ignore", under="ignore"):
        scaled = whitened / np.where(peak > 0., peak, 1.)[:, None]
        norm = np.linalg.norm(scaled, axis=1)
        amplitude = peak * norm
        direction = scaled / np.where(norm > 0., norm, 1.)[:, None]
    if not np.isfinite(amplitude).all():
        raise ValueError("Galerkin residual amplitude is outside FP64 precision")
    if np.any((whitened != 0.) & (direction == 0.)):
        raise ValueError("Normalized Galerkin residual is outside FP64 precision")
    return direction, amplitude


class PackedBlockMechanics:
    """Store the sparse Galerkin carrier; retain signed action on every represented DOF."""

    def __init__(self, decoder):
        self.decoder = decoder
        self.matrix = sparse_map(decoder.lift.T @ (decoder.matrix @ decoder.lift))
        diagonal = self.matrix.diagonal()
        if np.any(diagonal <= 0.) or not np.isfinite(diagonal).all():
            raise ValueError("A positive original Galerkin stiffness scale is required")
        self.diagonal = readonly(diagonal)
        self.inverse_stiffness_root = readonly(1. / np.sqrt(diagonal))
        unit = sparse.diags(self.inverse_stiffness_root, format="csr")
        self.unit_matrix = sparse_map(unit @ self.matrix @ unit)
        self.owner = readonly(np.repeat(np.arange(len(decoder.layout.kernel_ids)), decoder.layout.d_i))

    def block(self, left, right):
        p = self.decoder.layout.d_ptr
        return self.matrix[p[left]:p[left + 1], p[right]:p[right + 1]]

    def kernel_components(self):
        """A low-rank global channel never transports across disconnected Galerkin blocks."""
        matrix = self.unit_matrix.tocoo()
        active = matrix.data != 0.
        n = len(self.decoder.layout.kernel_ids)
        support = sparse.coo_matrix((np.ones(np.count_nonzero(active)),
                                     (self.owner[matrix.row[active]], self.owner[matrix.col[active]])),
                                    shape=(n, n))
        return connected_components(support, directed=False)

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
