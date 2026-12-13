"""Standard PCG on the exact SPD tangent with a fixed Jacobi inverse."""

from time import perf_counter

import numpy as np
from scipy.sparse.linalg import cg

from .correction_contract import _relative
from .pse_decoder import sparse_map
from .solver_capability import fixed_jacobi, matrix_fingerprint, vector


class R32PCG:
    """One fixed operator and preconditioner for all seeds in a timed binding.

    The action owner handles rejection and fallback. An unsuccessful CG run
    raises and retains its cost and true residual for that owner's receipt.
    """

    def __init__(self, matrix, capability, *, rtol=2e-12, maxiter=512):
        if (capability.system_class, capability.method) != ("SPD", "PCG"):
            raise ValueError("R3.2 PCG requires a qualified SPD operator")
        if (isinstance(rtol, bool) or not np.isfinite(rtol) or not 0 < rtol < 1
                or type(maxiter) is not int or maxiter < 1):
            raise ValueError("Invalid R3.2 PCG tolerance or iteration cap")
        a = sparse_map(matrix)
        if ((a - a.T).nnz or not 0 <= capability.symmetric_part_defect <= 32 * np.finfo(float).eps
                or matrix_fingerprint(a) != capability.matrix_sha256):
            raise ValueError("R3.2 PCG requires the exact qualified symmetric tangent")
        # A has strictly positive diagonal by SPD. The same positive reciprocal
        # diagonal is used as M in SciPy regardless of the initial iterate.
        self._matrix = a
        self._inverse = fixed_jacobi(a)
        self.operator_sha256 = capability.matrix_sha256
        self.rtol = rtol
        self.maxiter = maxiter

    def __call__(self, rhs, seed, context, *, runs):
        if context.operator_sha256 != self.operator_sha256:
            raise ValueError("R3.2 PCG context does not bind this operator")
        a = self._matrix
        n = a.shape[0]
        started = perf_counter()
        run = dict(method="PCG", preconditioner=self._inverse.title, rtol=self.rtol,
                   operator_sha256=self.operator_sha256, maxiter=self.maxiter,
                   iterations=0, status=None, seed_relative_residual=None,
                   relative_residual=None, converged=False)
        runs.append(run)

        def count(_):
            run["iterations"] += 1

        try:
            b = vector(rhs, n, "PCG load")
            x = vector(seed, n, "PCG seed")
            run["seed_relative_residual"] = _relative(b - a @ x, b)
            # Scale b and the initial solution by the same power of two.
            # This leaves the Krylov problem unchanged and keeps ||b|| in range.
            exponent = int(np.frexp(np.max(np.abs(b)))[1])
            with np.errstate(over="raise", invalid="raise"):
                scaled, status = cg(a, np.ldexp(b, -exponent), x0=np.ldexp(x, -exponent),
                                    M=self._inverse.operator, rtol=self.rtol, atol=0.,
                                    maxiter=self.maxiter, callback=count)
                run["status"] = int(status)
                answer = vector(np.ldexp(scaled, exponent), n, "PCG solution")
                residual = _relative(b - a @ answer, b)
            run["relative_residual"] = residual
            if status != 0 or not np.isfinite(residual) or residual > self.rtol:
                raise ValueError(f"R3.2 PCG did not converge: status={status}, true residual={residual:.3e}")
            run["converged"] = True
            return answer
        except (ArithmeticError, RuntimeError, TypeError, ValueError) as error:
            run["error"] = str(error)
            # Native receipts must remain JSON even for failed arithmetic.
            for key in ("seed_relative_residual", "relative_residual"):
                if run[key] is not None and not np.isfinite(run[key]):
                    run[key] = None
            raise
        finally:
            run["seconds"] = perf_counter() - started
