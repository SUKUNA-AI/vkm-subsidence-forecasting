"""Original-operator FP64 teacher certificates for the native AMHF bank."""

from __future__ import annotations

from dataclasses import dataclass
from math import fma, fsum

import numpy as np
from scipy import sparse


STRICT_THRESHOLD = 1e-10
STRICT_TEACHER = "STRICT_TEACHER"
RESIDUAL_ONLY = "RESIDUAL_ONLY"
NUMERICALLY_UNRESOLVED = "NUMERICALLY_UNRESOLVED"
INVALID_PHYSICS = "INVALID_PHYSICS"


@dataclass(frozen=True)
class NumericalCertificate:
    status: str
    stop_reason: str
    physical_constraints_verified: bool | None
    original_absolute_residual: float | None = None
    original_relative_residual: float | None = None
    scaled_relative_residual: float | None = None
    normwise_backward_error: float | None = None
    componentwise_backward_error: float | None = None
    response_amplification: float | None = None
    cancellation_amplification: float | None = None
    scaled_response_rayleigh: float | None = None
    rhs_norm: float | None = None
    initial_original_relative_residual: float | None = None
    refinement_iterations: int = 0
    compensated_rows: int = 0
    compensated_rows_relative_residual: float | None = None


def _norm(columns):
    """Stable column L2 norm, including representable subnormal inputs."""
    maximum = np.max(np.abs(columns), axis=0)
    scaled = columns / np.where(maximum > 0.0, maximum, 1.0)
    return maximum * np.sqrt(np.einsum("ij,ij->j", scaled, scaled))


def _ratio(numerator, denominator):
    """Represent an undefined or unrepresentable result as NaN for JSON null."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = np.divide(numerator, denominator)
    return np.where((denominator > 0.0) & np.isfinite(denominator) & np.isfinite(result),
                    result, np.nan)


def _json_float(value):
    return float(value) if np.isfinite(value) else None


class TeacherQualifier:
    """Reuse the pinned factor and qualify row batches against the original CSR.

    The factor may solve in equilibrated coordinates internally. The strict gate
    always uses the unscaled FP64 sparse action. Compensated evaluation replaces
    the residual only on selected rows of a stagnating trial, and offers a
    diagnostic at the final iterate. It never replaces the gate.
    """

    def __init__(self, matrix, factor, *, max_iterations=8, stagnation_iterations=3,
                 compensated_rows=32):
        if (not sparse.isspmatrix_csr(matrix) or matrix.dtype != np.float64
                or matrix.shape[0] != matrix.shape[1] or not matrix.shape[0]
                or not matrix.has_canonical_format or not np.isfinite(matrix.data).all()):
            raise ValueError("A finite canonical square FP64 CSR operator is required")
        diagonal = matrix.diagonal()
        if np.any(diagonal <= 0):
            raise ValueError("The admitted SPD operator requires a positive diagonal")
        for value in (max_iterations, stagnation_iterations, compensated_rows):
            if type(value) is not int or value < 0:
                raise ValueError("Refinement budgets must be nonnegative integers")
        if stagnation_iterations == 0:
            raise ValueError("The stagnation window must be positive")
        self.matrix = matrix
        self.factor = factor
        self.scale = 1.0 / np.sqrt(diagonal)
        self.absolute_matrix = matrix.copy()
        np.abs(self.absolute_matrix.data, out=self.absolute_matrix.data)
        self.infinity_norm = float(np.max(np.asarray(self.absolute_matrix.sum(axis=1))))
        self.max_iterations = max_iterations
        self.stagnation_iterations = stagnation_iterations
        self.compensated_rows = min(compensated_rows, matrix.shape[0])

    def _compensate(self, rhs, solution, residual):
        amount = self.compensated_rows
        rows = np.argpartition(np.abs(residual), len(residual) - amount)[-amount:]
        corrected = np.empty(amount)
        matrix = self.matrix
        for offset, row in enumerate(rows):
            bounds = slice(matrix.indptr[row], matrix.indptr[row + 1])
            coefficients = matrix.data[bounds]
            values = solution[matrix.indices[bounds]]
            terms = [float(rhs[row])]
            for coefficient, value in zip(coefficients, values, strict=True):
                coefficient, value = float(coefficient), float(value)
                product = -coefficient * value
                terms.extend((product, fma(-coefficient, value, -product)))
            corrected[offset] = fsum(terms)
        return rows, corrected

    def _certificates(self, rhs, solution, initial_errors, iterations, stops, compensation):
        action = self.matrix @ solution
        residual = rhs - action
        abs_residual = _norm(residual)
        rhs_norm = _norm(rhs)
        relative = _ratio(abs_residual, rhs_norm)
        scaled_relative = _ratio(_norm(self.scale[:, None] * residual),
                                 _norm(self.scale[:, None] * rhs))
        absolute_load = self.absolute_matrix @ np.abs(solution)
        component_denominator = absolute_load + np.abs(rhs)
        component = _ratio(np.abs(residual), component_denominator)
        component[(component_denominator == 0.0) & (residual == 0.0)] = 0.0
        componentwise = np.max(component, axis=0)
        normwise = _ratio(np.max(np.abs(residual), axis=0),
                          self.infinity_norm * np.max(np.abs(solution), axis=0)
                          + np.max(np.abs(rhs), axis=0))
        amplification = _ratio(_norm(solution), rhs_norm)
        cancellation = _ratio(_norm(absolute_load), rhs_norm)
        scaled_response = solution / self.scale[:, None]
        response_norm = _norm(scaled_response)
        normalized_response = scaled_response / np.where(response_norm > 0., response_norm, 1.)
        normalized_action = self.scale[:, None] * action / np.where(response_norm > 0., response_norm, 1.)
        rayleigh = np.einsum("ij,ij->j", normalized_response, normalized_action)
        results = []
        for i, err in enumerate(relative):
            strict = bool(err < STRICT_THRESHOLD)
            diagnostic = None
            if compensation[i]:
                _, compensated = self._compensate(rhs[:, i], solution[:, i], residual[:, i])
                diagnostic = _json_float(_ratio(_norm(compensated[:, None])[0], rhs_norm[i]))
            results.append(NumericalCertificate(
                STRICT_TEACHER if strict else NUMERICALLY_UNRESOLVED,
                "STRICT_ORIGINAL_FP64" if strict else str(stops[i]),
                True,
                _json_float(abs_residual[i]),
                _json_float(err),
                _json_float(scaled_relative[i]),
                _json_float(normwise[i]),
                _json_float(componentwise[i]),
                _json_float(amplification[i]),
                _json_float(cancellation[i]),
                _json_float(rayleigh[i]) if response_norm[i] > 0 else None,
                _json_float(rhs_norm[i]),
                _json_float(initial_errors[i]),
                int(iterations[i]),
                self.compensated_rows if compensation[i] else 0,
                diagnostic,
            ))
        return results

    def _refine(self, rhs, initial):
        norms = _norm(rhs)
        iterate = self.factor.solve(rhs) if initial is None else initial.copy()
        remainder = rhs - self.matrix @ iterate
        errors = _ratio(_norm(remainder), norms)
        initial_errors = errors.copy()
        best = iterate.copy()
        best_error = np.where(np.isfinite(errors), errors, np.inf)
        count = rhs.shape[1]
        stagnant = np.zeros(count, dtype=np.int64)
        iterations = np.zeros(count, dtype=np.int64)
        compensation = np.zeros(count, dtype=bool)
        stops = np.full(count, "MAX_REFINEMENT_ITERATIONS", dtype=object)
        for _ in range(self.max_iterations):
            active = np.flatnonzero((best_error >= STRICT_THRESHOLD) & np.isfinite(errors)
                                    & (stagnant < self.stagnation_iterations))
            if not len(active):
                break
            correction_rhs = remainder[:, active].copy()
            if self.compensated_rows:
                stalled = (stagnant[active] == self.stagnation_iterations - 1) & ~compensation[active]
                for local in np.flatnonzero(stalled):
                    index = active[local]
                    rows, values = self._compensate(
                        rhs[:, index], iterate[:, index], correction_rhs[:, local])
                    correction_rhs[rows, local] = values
                    compensation[index] = True
            trial = iterate[:, active] + self.factor.solve(correction_rhs)
            revised = rhs[:, active] - self.matrix @ trial
            trial_error = _ratio(_norm(revised), norms[active])
            retained = trial_error < best_error[active]
            significant = trial_error < 0.99 * best_error[active]
            best[:, active[retained]] = trial[:, retained]
            best_error[active[retained]] = trial_error[retained]
            stagnant[active] = np.where(significant, 0, stagnant[active] + 1)
            iterations[active] += 1
            iterate[:, active] = trial
            remainder[:, active] = revised
            errors[active] = trial_error
        stops[stagnant >= self.stagnation_iterations] = "STAGNATION_ORIGINAL_FP64"
        stops[~np.isfinite(errors)] = "NONFINITE_REFINEMENT"
        return best, self._certificates(rhs, best, initial_errors, iterations, stops, compensation)

    def qualify(self, rhs, initial=None, *, physics_valid=None):
        """Return row-major teacher arrays and one receipt per input row.

        Physical admission belongs to the source contract. True asserts an
        externally witnessed mapping. False records a known physical failure.
        Missing physical evidence does not authorize factor use or promotion.
        """
        vectors = np.asarray(rhs)
        if (vectors.dtype != np.float64 or vectors.ndim != 2
                or not len(vectors) or vectors.shape[1] != self.matrix.shape[0]):
            raise ValueError("RHS must be a nonempty FP64 row batch in the original coordinates")
        if initial is not None:
            initial = np.asarray(initial)
            if initial.shape != vectors.shape or initial.dtype != np.float64:
                raise ValueError("Initial iterates must match the FP64 RHS row layout")
        if physics_valid is None or isinstance(physics_valid, (bool, np.bool_)):
            physical = [physics_valid] * len(vectors)
        else:
            physical = list(physics_valid)
            if len(physical) != len(vectors) or any(
                    value is not None and not isinstance(value, (bool, np.bool_)) for value in physical):
                raise ValueError("Each RHS row requires an explicit physical evidence status")
        output = np.full_like(vectors, np.nan)
        receipts = [None] * len(vectors)
        solve = []
        for i, valid in enumerate(physical):
            if valid is None:
                receipts[i] = NumericalCertificate(
                    NUMERICALLY_UNRESOLVED, "PHYSICAL_EVIDENCE_MISSING", None)
            elif not valid:
                receipts[i] = NumericalCertificate(INVALID_PHYSICS, "PHYSICAL_CONTRACT_FAILED", False)
            elif not np.isfinite(vectors[i]).all():
                receipts[i] = NumericalCertificate(NUMERICALLY_UNRESOLVED, "NONFINITE_RHS", True)
            elif not np.any(vectors[i]):
                receipts[i] = NumericalCertificate(NUMERICALLY_UNRESOLVED, "ZERO_RHS_RELATIVE_UNDEFINED",
                                                   True, rhs_norm=0.0)
            elif initial is not None and not np.isfinite(initial[i]).all():
                receipts[i] = NumericalCertificate(NUMERICALLY_UNRESOLVED, "NONFINITE_INITIAL_ITERATE", True)
            else:
                solve.append(i)
        if solve:
            starting = None if initial is None else initial[solve].T
            qualified, numerics = self._refine(vectors[solve].T, starting)
            output[solve] = qualified.T
            for index, certificate in zip(solve, numerics, strict=True):
                receipts[index] = certificate
        return output, receipts
