"""Exact response reuse for a source-proved symmetric signed port change."""

from __future__ import annotations

from time import perf_counter

import numpy as np
from scipy.linalg import cholesky, eigh, solve_triangular


class SignedPortUpdate:
    """Apply the admitted old factor and a signed correction on its physical support."""

    def __init__(self, original, changed, removal, batch_solver, batch_size=16):
        began = perf_counter()
        if original.shape != changed.shape or original.shape != removal.shape or not 1 <= batch_size <= 64:
            raise ValueError('Signed update changes the qualified operator axes or batch policy')
        removal = removal.tocsr(copy=True)
        removal.eliminate_zeros()
        row, column = removal.nonzero()
        ports = np.union1d(row, column)
        n = original.shape[0]
        m = len(ports)
        if not 0 < m <= 512:
            raise ValueError('Signed update no longer has a suitable bounded support')
        diff = (original - changed - removal).tocoo()
        real = np.flatnonzero(diff.data)
        if np.any(~np.isin(diff.row[real], ports)) or np.any(~np.isin(diff.col[real], ports)):
            raise ValueError('Native operator difference extends outside the signed provenance')
        difference_relative = float(np.linalg.norm(diff.data) / np.linalg.norm(removal.data))
        if difference_relative > 5.e-13:
            raise ValueError('Expected signed form fails independent original sparse operator identity')
        value = removal[ports, :][:, ports].toarray()
        if not np.allclose(value, value.T, atol=1e-10 * np.max(abs(value)), rtol=0.):
            raise ValueError('Signed contribution violates symmetry')
        responses = np.empty((n, m), dtype=np.float64, order='F')
        residuals = []
        for start in range(0, m, batch_size):
            finish = min(start + batch_size, m)
            unit = np.zeros((n, finish-start), dtype=np.float64)
            unit[ports[start:finish], np.arange(finish-start)] = 1.
            block = batch_solver(unit)
            residuals.extend(np.linalg.norm(original @ block - unit, axis=0).tolist())
            responses[:, start:finish] = block
        if not np.all(np.isfinite(residuals)) or max(residuals) > 5e-8:
            raise ArithmeticError('Prior factor failed exact original operator on the signed ports')
        port_inverse = responses[ports, :]
        inv_sqrt = 1. / np.sqrt(port_inverse.diagonal())
        scaled = inv_sqrt[:, None] * port_inverse * inv_sqrt[None, :]
        symmetry = float(np.max(np.abs(scaled - scaled.T)))
        if symmetry > 5e-8:
            raise ArithmeticError('Response on signed ports does not preserve reciprocity')
        lower = cholesky((scaled + scaled.T) / 2, lower=True) / inv_sqrt[:, None]
        normalized = lower.T @ value @ lower
        spectrum, modes = eigh((normalized + normalized.T) / 2)
        if spectrum[-1] >= 1. - 1e-10:
            raise ArithmeticError('Signed change fails the qualified SPD margin')
        self.ports = ports
        self.response = responses
        self.lower = lower
        priority = np.argsort(-np.abs(spectrum / (1. - spectrum)))
        self.eigenvalues = spectrum[priority]
        self.spectral_gain = self.eigenvalues / (1. - self.eigenvalues)
        self.modes = modes[:, priority].copy()
        self.old_factor = batch_solver
        self.setup = dict(seconds=perf_counter()-began, factor_scope='A_old only',
                          matched_delta_nonzero=removal.nnz, ports=m, physical_rows=ports.tolist(),
                          signed_difference_relative=difference_relative, max_original_green_residual=max(residuals),
                          normalized_reciprocity_defect=symmetry, update_eigenvalue_min=float(spectrum[0]),
                          update_eigenvalue_max=float(spectrum[-1]), spd_margin=float(1.-spectrum[-1]),
                          response_bytes=responses.nbytes, batch_size=batch_size)

    def prepare_solution(self, original):
        normalized = solve_triangular(self.lower, original[self.ports], lower=True, check_finite=False)
        return original, self.modes.T @ normalized

    def prepare(self, rhs):
        return self.prepare_solution(self.old_factor(rhs))

    def evaluate(self, prepared, rank):
        original, modal = prepared
        if not 0 <= rank <= len(self.eigenvalues):
            raise ValueError('Rank exceeds the exact signed support')
        if rank == 0:
            return original.copy()
        weights = self.spectral_gain[:rank]
        if original.ndim == 2:
            weights = weights[:, None]
        delta = self.modes[:, :rank] @ (weights * modal[:rank])
        coefficient = solve_triangular(self.lower.T, delta, lower=False, check_finite=False)
        return original + self.response @ coefficient

    def update_solutions(self, old_solutions):
        """Update already verified old solves, for example native patch compliance."""
        return self.evaluate(self.prepare_solution(old_solutions), len(self.eigenvalues))

    def solve(self, rhs):
        return self.evaluate(self.prepare(rhs), len(self.eigenvalues))
