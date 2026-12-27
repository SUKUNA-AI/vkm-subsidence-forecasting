"""Packed original mechanical blocks and protected residuals for structured PSE."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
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

    def __init__(self, decoder, *, coarse_rank=None, overlap_limit=4):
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
        self.two_level = None if coarse_rank is None else EnergyAlignedOverlap(self, coarse_rank, overlap_limit)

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

    def local_precondition(self, residual):
        """Symmetric block-Jacobi inverse in the original constrained solver coordinates."""
        if self.two_level is None:
            raise ValueError("No complete partition inverse is bound")
        whitened = self.decoder.restrict_effort(residual) * self.inverse_stiffness_root
        out = np.empty_like(whitened)
        for rows, inverse in self.two_level.local_groups:
            out[rows] = np.einsum("bij,bj->bi", inverse, whitened[rows])
        return self.decoder.lift_motion(out * self.inverse_stiffness_root)


def _strongest_patch_interactions(matrix, owner, partitions, limit):
    """Keep up to limit minus one neighbouring owners per row, retaining every core."""
    entries = matrix.tocoo()
    row, col = entries.row, owner[entries.col]
    cross = owner[row] != col
    coupling = sparse.coo_matrix((np.abs(entries.data[cross]), (row[cross], col[cross])),
                                 shape=(len(owner), partitions)).tocsr().tocoo()
    rank = np.lexsort((coupling.col, -coupling.data, coupling.row))
    rows = coupling.row[rank]
    starts = np.flatnonzero(np.r_[True, rows[1:] != rows[:-1]]) if rows.size else np.empty(0, dtype=int)
    positions = np.arange(len(rank)) - np.repeat(starts, np.diff(np.r_[starts, len(rank)]))
    external = rank[positions < limit - 1]
    i = np.r_[np.arange(len(owner)), coupling.row[external]]
    j = np.r_[owner, coupling.col[external]]
    multiplicity = np.bincount(i, minlength=len(owner))
    return sparse.csc_matrix((1. / multiplicity[i], (i, j)), shape=(len(owner), partitions))


class EnergyAlignedOverlap:
    """Full-domain overlap with row-wise unity weights and local energy-normalized modes."""

    def __init__(self, blocks, coarse_rank, overlap_limit):
        if not isinstance(coarse_rank, int) or not 1 <= coarse_rank <= 2:
            raise ValueError("The fixed full-domain coarse layout uses one or two modes per partition")
        if not isinstance(overlap_limit, int) or not 1 <= overlap_limit <= 8:
            raise ValueError("Use one to eight overlapping patch memberships per coordinate")
        unit = blocks.unit_matrix
        symmetric = ((unit + unit.T) * 0.5).tocsr()
        ptr = blocks.decoder.layout.d_ptr
        widths = np.diff(ptr)
        if np.any(widths == 0):
            raise ValueError("A full-domain partition must own independent coordinates")
        self.weights = sparse_map(_strongest_patch_interactions(symmetric, blocks.owner, len(widths), overlap_limit))
        weights = self.weights.tocsc()
        groups = {}
        basis_rows, basis_cols, basis_values = [], [], []
        ranks = []
        start = 0
        for owner, (lower, upper) in enumerate(zip(ptr[:-1], ptr[1:], strict=True)):
            dim = int(upper - lower)
            groups.setdefault(dim, ([], []))
            coordinates, inverse = groups[dim]
            coordinates.append(np.arange(lower, upper))
            local = symmetric[lower:upper, lower:upper].toarray()
            inverse.append(cho_solve(cho_factor(local), np.eye(dim)))

            head, end = weights.indptr[owner:owner + 2]
            rows, partition_weights = weights.indices[head:end], weights.data[head:end]
            trial = partition_weights[:, None]
            if coarse_rank == 2 and len(rows) > dim:
                # The second trial independently resolves core versus overlap.
                active = (rows >= lower) & (rows < upper)
                trial = np.column_stack((partition_weights, partition_weights * active))
            metric = trial.T @ (symmetric[rows][:, rows] @ trial)
            # Keep the unity mode first and energy-orthogonalize the optional extra mode.
            if metric[0, 0] <= 0. or not np.isfinite(metric).all():
                raise ValueError("The coarse unity mode has no positive, finite mechanical energy")
            modes = trial[:, :1] / np.sqrt(metric[0, 0])
            if trial.shape[1] == 2:
                independent_energy = metric[1, 1] - metric[0, 1] ** 2 / metric[0, 0]
                if independent_energy > 1e-10 * metric[1, 1]:
                    other = (trial[:, 1] - (metric[0, 1] / metric[0, 0]) * trial[:, 0])
                    modes = np.column_stack((modes, other / np.sqrt(independent_energy)))
            ranks.append(modes.shape[1])
            basis_rows.append(np.repeat(rows, modes.shape[1]))
            basis_cols.append(np.tile(start + np.arange(modes.shape[1]), len(rows)))
            basis_values.append(modes.ravel())
            start += modes.shape[1]
        self.local_groups = tuple((readonly(np.stack(rows)), readonly(np.stack(inverse)))
                                  for _, (rows, inverse) in sorted(groups.items()))
        self.patch_ranks = readonly(ranks, np.int64)
        self.basis = sparse_map(sparse.coo_matrix(
            (np.concatenate(basis_values), (np.concatenate(basis_rows), np.concatenate(basis_cols))),
            shape=(unit.shape[0], int(self.patch_ranks.sum()))))
        # This is the action of the original signed tangent on the same sparse trials.
        self.matrix = sparse_map(self.basis.T @ (unit @ self.basis))
        if not np.allclose(self.matrix.diagonal(), 1., atol=1e-7, rtol=0.):
            raise ValueError("Coarse patch modes were not normalized in the original energy")
