"""Standard PCG on the qualified symmetric tangent with an original residual check."""

from time import perf_counter

import numpy as np
from scipy.sparse.linalg import cg

from .correction_contract import _relative
from .pse_decoder import sparse_map
from .solver_capability import fixed_jacobi, iterative_operator, vector


_FAILURES = (ArithmeticError, RuntimeError, TypeError, ValueError)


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
                   relative_residual=None, converged=False, outcome=None, failure_reason=None, series=[])
        runs.append(run)

        def solve(load, seed, *, phase, rtol, atol, base=None):
            count_before = run["iterations"]
            series_started = perf_counter()
            series = dict(phase=phase, rtol=rtol, atol=atol, status=None,
                          outcome=None, true_relative_residual=None)
            run["series"].append(series)
            # A new series owns the aggregate status and residual even if CG
            # or its post-check raises before returning a result.
            run.update(status=None, relative_residual=None)

            def count(_):
                run["iterations"] += 1

            try:
                try:
                    result, status = cg(self._matrix, load, x0=seed,
                                        M=self._inverse.operator, rtol=rtol, atol=atol,
                                        maxiter=self.maxiter - count_before, callback=count)
                    series["status"] = int(status)
                finally:
                    series.update(iterations=run["iterations"] - count_before,
                                  seconds=perf_counter() - series_started)
                candidate = np.ldexp(result, exponent)
                if base is not None:
                    candidate = base + candidate
                answer = vector(candidate, n, "PCG solution")
                remainder = b - original @ answer
                residual = _relative(remainder, b)
                reportable = residual if np.isfinite(residual) else None
                run.update(status=series["status"], relative_residual=reportable)
                series["true_relative_residual"] = reportable
                if status < 0:
                    series["outcome"] = "solver_breakdown"
                elif status > 0:
                    series["outcome"] = "iteration_limit"
                elif reportable is None:
                    series["outcome"] = "nonfinite_true_residual"
                elif residual > self.rtol:
                    series["outcome"] = "true_residual_limit"
                else:
                    series["outcome"] = "converged"
                return answer, remainder, residual
            except _FAILURES as error:
                series.update(outcome="exception", error_type=type(error).__name__, error=str(error))
                raise

        try:
            b = vector(rhs, n, "PCG load")
            x = vector(seed, n, "PCG seed")
            run["seed_relative_residual"] = _relative(b - original @ x, b)
            # Scale b and the initial solution by the same power of two.
            # This leaves the Krylov problem unchanged and keeps ||b|| in range.
            exponent = int(np.frexp(np.max(np.abs(b)))[1])
            with np.errstate(over="raise", invalid="raise"):
                load = np.ldexp(b, -exponent)
                answer, remainder, residual = solve(
                    load, np.ldexp(x, -exponent), phase="initial", rtol=self.rtol / 2, atol=0.)
                if (run["series"][-1]["outcome"] == "true_residual_limit"
                        and run["iterations"] < self.maxiter):
                    # CG's recursive residual can fall below the tolerance
                    # while the original system retains a measurable defect.
                    # One correction solves for that true residual with the
                    # same fixed SPD operator, M and remaining iteration cap.
                    target = float((self.rtol / 2) * np.linalg.norm(load))
                    answer, _, residual = solve(np.ldexp(remainder, -exponent), None,
                                                phase="true_residual_correction", rtol=0.,
                                                atol=target, base=answer)
            outcome = run["series"][-1]["outcome"]
            if outcome != "converged":
                run.update(outcome="not_converged", failure_reason=outcome)
                raise ValueError(f"R3.2 PCG did not converge: status={run['status']}, true residual={residual:.3e}")
            run.update(converged=True, outcome="converged")
            return answer
        except _FAILURES as error:
            if run["outcome"] is None:
                run.update(status=None, relative_residual=None, outcome="exception",
                           failure_reason="exception", error_type=type(error).__name__)
            run["error"] = str(error)
            # Native receipts must remain JSON even for failed arithmetic.
            for key in ("seed_relative_residual", "relative_residual"):
                if run[key] is not None and not np.isfinite(run[key]):
                    run[key] = None
            raise
        finally:
            run["seconds"] = perf_counter() - started
