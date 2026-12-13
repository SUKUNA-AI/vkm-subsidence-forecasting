"""Standard PCG on the qualified symmetric tangent with an original residual check."""

from time import perf_counter

import numpy as np
from scipy.sparse.linalg import cg

from .correction_contract import _relative
from .pse_decoder import sparse_map
from .solver_capability import fixed_jacobi, iterative_operator, vector


class R32PCG:
    """One fixed operator and preconditioner for all seeds in a timed binding.

    The action owner handles rejection and fallback. An unsuccessful CG run
    raises and retains its cost and true residual for that owner's receipt.
    """

    def __init__(self, matrix, capability, *, rtol=2e-12, maxiter=16384):
        if (capability.system_class, capability.method) != ("SPD", "PCG"):
            raise ValueError("R3.2 PCG requires a qualified SPD operator")
        if (isinstance(rtol, bool) or not np.isfinite(rtol) or not 0 < rtol < 1
                or type(maxiter) is not int or maxiter < 1):
            raise ValueError("Invalid R3.2 PCG tolerance or iteration cap")
        if not 0 <= capability.symmetric_part_defect <= 32 * np.finfo(float).eps:
            raise ValueError("R3.2 PCG symmetry defect exceeds roundoff")
        self._original = sparse_map(matrix)
        working = iterative_operator(self._original, capability)
        if (working - working.T).nnz:
            raise ValueError("R3.2 PCG requires the qualified symmetric tangent")
        self._matrix = sparse_map(working) if capability.symmetric_part_defect else self._original
        self._inverse = fixed_jacobi(self._matrix)
        self.symmetric_part_defect = capability.symmetric_part_defect
        self.operator_sha256 = capability.matrix_sha256
        self.rtol = rtol
        self.maxiter = maxiter

    def __call__(self, rhs, seed, context, *, runs):
        if context.operator_sha256 != self.operator_sha256:
            raise ValueError("R3.2 PCG context does not bind this operator")
        original = self._original
        n = original.shape[0]
        started = perf_counter()
        run = dict(method="PCG", preconditioner=self._inverse.title, rtol=self.rtol,
                   operator_sha256=self.operator_sha256, maxiter=self.maxiter,
                   symmetric_part_defect=self.symmetric_part_defect,
                   iterations=0, status=None, seed_relative_residual=None,
                   relative_residual=None, converged=False, series=[])
        runs.append(run)

        def solve(load, seed, *, phase, rtol, atol):
            count_before = run["iterations"]
            series_started = perf_counter()
            series = dict(phase=phase, rtol=rtol, atol=atol, status=None,
                          true_relative_residual=None)
            run["series"].append(series)

            def count(_):
                run["iterations"] += 1

            try:
                result, status = cg(self._matrix, load, x0=seed, M=self._inverse.operator,
                                    rtol=rtol, atol=atol, maxiter=self.maxiter - count_before,
                                    callback=count)
                run["status"] = series["status"] = int(status)
                return result, status
            finally:
                series.update(iterations=run["iterations"] - count_before,
                              seconds=perf_counter() - series_started)

        def measure(answer):
            remainder = b - original @ answer
            residual = _relative(remainder, b)
            reportable = residual if np.isfinite(residual) else None
            run["relative_residual"] = run["series"][-1]["true_relative_residual"] = reportable
            return remainder, residual

        try:
            b = vector(rhs, n, "PCG load")
            x = vector(seed, n, "PCG seed")
            run["seed_relative_residual"] = _relative(b - original @ x, b)
            # Scale b and the initial solution by the same power of two.
            # This leaves the Krylov problem unchanged and keeps ||b|| in range.
            exponent = int(np.frexp(np.max(np.abs(b)))[1])
            with np.errstate(over="raise", invalid="raise"):
                load = np.ldexp(b, -exponent)
                scaled, status = solve(load, np.ldexp(x, -exponent), phase="initial",
                                       rtol=self.rtol / 2, atol=0.)
                answer = vector(np.ldexp(scaled, exponent), n, "PCG solution")
                remainder, residual = measure(answer)
                if (status == 0 and np.isfinite(residual) and residual > self.rtol
                        and run["iterations"] < self.maxiter):
                    # CG's recursive residual can fall below the tolerance
                    # while the original system retains a measurable defect.
                    # One correction solves for that true residual with the
                    # same fixed SPD operator, M and remaining iteration cap.
                    target = float((self.rtol / 2) * np.linalg.norm(load))
                    delta, status = solve(np.ldexp(remainder, -exponent), None,
                                          phase="true_residual_correction", rtol=0., atol=target)
                    answer = vector(answer + np.ldexp(delta, exponent), n, "Corrected PCG solution")
                    _, residual = measure(answer)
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
