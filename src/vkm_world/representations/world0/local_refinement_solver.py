"""Direct solve of an exact old sparse operator with a small physical SPD border."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve


@dataclass(frozen=True)
class DirectSPDBorder:
    old_solve: object
    coupling: np.ndarray
    old_inverse_times_coupling: np.ndarray
    schur_factor: tuple

    @classmethod
    def factor(cls, old_solve, coupling, tail):
        coupling, tail = np.asarray(coupling), np.asarray(tail)
        n, m = coupling.shape
        if (tail.shape != (m, m) or m == 0 or n == 0 or
                not np.isfinite(coupling).all() or not np.isfinite(tail).all() or
                not np.allclose(tail, tail.T, rtol=2e-12, atol=0.0)):
            raise ValueError('Malformed physical bordered sparse operator')
        inverse_coupling = np.column_stack([old_solve(col) for col in coupling.T])
        schur = tail - coupling.T @ inverse_coupling
        factor = cho_factor((schur + schur.T) / 2.0, lower=True)
        return cls(old_solve, coupling, inverse_coupling, factor)

    def complete(self, solved_old_rhs, tail_rhs):
        """Complete either a vector solve or an existing exact compliance block."""
        y = cho_solve(self.schur_factor, tail_rhs - self.coupling.T @ solved_old_rhs)
        x = solved_old_rhs - self.old_inverse_times_coupling @ y
        return np.concatenate((x, y), axis=0)

    def solve(self, rhs):
        n = len(self.coupling)
        if rhs.shape != (n + self.coupling.shape[1],):
            raise ValueError('Wrong right-hand side for the physical bordered solve')
        return self.complete(self.old_solve(rhs[:n]), rhs[n:])
