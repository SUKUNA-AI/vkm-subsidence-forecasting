"""Fail-closed solver routing for a fingerprinted native numerical subproblem."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re
from time import perf_counter
from typing import Callable

import numpy as np
from scipy import sparse
from scipy.linalg import eigvalsh, norm
from scipy.sparse.linalg import LinearOperator, cg, minres


_SHA = re.compile(r"[a-f0-9]{64}\Z")
_FIXED_CONSTRUCTION = object()


def canonical(matrix):
    """Canonical CSR copy with explicit finite Float64 coefficients."""
    if np.iscomplexobj(matrix):
        raise ValueError("This solver contract accepts real operators")
    result = sparse.csr_matrix(matrix, dtype=np.float64, copy=True)
    if result.shape[0] == 0 or result.shape[0] != result.shape[1]:
        raise ValueError("Nonempty square operator required")
    if not np.isfinite(result.data).all():
        raise ValueError("Finite coefficients required")
    result.sum_duplicates()
    result.eliminate_zeros()
    result.sort_indices()
    if not np.isfinite(result.data).all():
        raise ValueError("Finite assembled coefficients required")
    return result


def matrix_fingerprint(matrix):
    """Hash a canonical sparse operator independent of CSR integer width."""
    result = canonical(matrix)
    digest = hashlib.sha256()
    for array in (
        np.asarray(result.shape, dtype="<i8"), result.indptr.astype("<i8"),
        result.indices.astype("<i8"), result.data.astype("<f8", copy=False),
    ):
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


@dataclass(frozen=True)
class CholeskyBinding:
    """Reported evidence from the audited native factor provider.

    The producer must check exact matrix/factor source identity, prove the
    Cholesky route in the original implementation, and independently compare
    the factor action with the applied operator. Probe errors are consistency
    checks for that proof and cannot substitute for the factor provenance.
    """
    matrix_sha256: str
    factor_sha256: str
    recipe_sha256: str
    evidence_sha256: str
    dt_s: int
    shape: tuple[int, int]
    minimum_scaled_pivot: float
    factor_action_error: float
    evidence_tolerance: float

    def matches(self, fingerprint, shape, dt_s):
        return (
            self.matrix_sha256 == fingerprint and self.shape == shape and self.dt_s == dt_s
            and isinstance(dt_s, int) and dt_s > 0
            and all(_SHA.fullmatch(x) for x in
                    (self.factor_sha256, self.recipe_sha256, self.evidence_sha256))
            and np.isfinite(self.minimum_scaled_pivot) and self.minimum_scaled_pivot > 0
            and np.isfinite(self.factor_action_error) and self.factor_action_error >= 0
            and 0 < self.evidence_tolerance <= 1e-8
            and self.factor_action_error <= self.evidence_tolerance
        )


@dataclass(frozen=True)
class Capability:
    matrix_sha256: str
    system_class: str
    method: str
    proof: str
    lower_bound: float | None
    eigenvalues: tuple[float, float] | None = None
    symmetric_part_defect: float = 0.0


def classify(matrix, *, cholesky=None, dt_s=None, null_margin=1e-12):
    """Certify an applicable route without treating generic symmetry as SPD."""
    a = canonical(matrix)
    fingerprint = matrix_fingerprint(a)
    if not np.isfinite(null_margin) or not 0 < null_margin < 1:
        raise ValueError("Near-null threshold must be in (0, 1)")
    if cholesky is not None and not cholesky.matches(fingerprint, a.shape, dt_s):
        return Capability(fingerprint, "UNQUALIFIED", "DIRECT", "native Cholesky binding mismatch", None)
    defect = 0.0
    if (a - a.T).nnz:
        if cholesky is None:
            return Capability(fingerprint, "NONSYMMETRIC", "DIRECT", "exact asymmetry", None)
        symmetric = ((a + a.T) * 0.5).tocsr()
        scale = np.asarray(abs(a).sum(axis=1)).max()
        defect = float(np.asarray(abs(a - symmetric).sum(axis=1)).max() / scale)
        if not np.isfinite(defect) or defect > 32 * np.finfo(float).eps:
            return Capability(fingerprint, "NONSYMMETRIC", "DIRECT", "asymmetry exceeds roundoff scale", None)
        a = symmetric
    rows = np.asarray(abs(a).sum(axis=1)).ravel()
    scale = float(rows.max())
    margin = max(null_margin, 16 * np.finfo(float).eps * np.diff(a.indptr).max()) * scale
    if not np.isfinite(scale):
        return Capability(fingerprint, "UNQUALIFIED", "DIRECT", "overflow in row scale", None)
    lower = float(np.min(2 * a.diagonal() - rows))
    if lower > margin:
        return Capability(fingerprint, "SPD", "PCG", "strict positive Gershgorin lower bound",
                          lower - margin, symmetric_part_defect=defect)
    if a.shape[0] <= 256:
        values = eigvalsh(a.toarray(), check_finite=False)
        extremal = (float(values[0]), float(values[-1]))
        if np.min(np.abs(values)) <= margin:
            return Capability(fingerprint, "NEAR_NULL", "DIRECT", "spectrum intersects margin", None, extremal)
        if values[0] > margin:
            return Capability(fingerprint, "SPD", "PCG", "full small-system spectrum",
                              extremal[0] - margin, extremal, defect)
        return Capability(fingerprint, "SYMMETRIC_NONSINGULAR_NON_SPD", "MINRES",
                          "full small-system spectrum", None, extremal, defect)
    if cholesky is not None and cholesky.minimum_scaled_pivot > null_margin:
        return Capability(fingerprint, "SPD", "PCG", "verified original sparse Cholesky binding",
                          None, symmetric_part_defect=defect)
    if cholesky is not None:
        return Capability(fingerprint, "NEAR_NULL", "DIRECT", "native factor pivot below margin", None)
    return Capability(fingerprint, "SYMMETRIC_UNQUALIFIED", "DIRECT", "no positivity witness", None)


def iterative_operator(matrix, capability):
    """Reconstruct the classified symmetric part when factor-bound at roundoff."""
    a = canonical(matrix)
    if capability.matrix_sha256 != matrix_fingerprint(a):
        raise ValueError("Solver capability is not bound to this exact operator")
    if capability.symmetric_part_defect:
        return ((a + a.T) * 0.5).tocsr()
    return a


def vector(value, n, name):
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real")
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (n,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite vector of length {n}")
    return result


def truth(matrix, rhs, solution):
    """FP64 residual against the unmodified matrix and RHS."""
    residual = float(norm(rhs - matrix @ solution, check_finite=False))
    rhs_norm = float(norm(rhs, check_finite=False))
    return residual, residual / rhs_norm if rhs_norm else residual


@dataclass(frozen=True)
class FixedPreconditioner:
    matrix_sha256: str
    title: str
    operator: LinearOperator
    _construction: object


def fixed_jacobi(matrix):
    """Construct a fixed SPD preconditioner, checked on its native support."""
    a = canonical(matrix)
    diagonal = a.diagonal()
    if np.any(diagonal <= 0):
        raise ValueError("Jacobi preconditioner needs a positive diagonal")
    reciprocal = 1.0 / diagonal
    if not np.isfinite(reciprocal).all():
        raise ValueError("Jacobi reciprocal overflow")
    return FixedPreconditioner(matrix_fingerprint(a), "Jacobi",
                               LinearOperator(a.shape, matvec=lambda v: reciprocal * v, dtype=a.dtype),
                               _FIXED_CONSTRUCTION)


def fixed_block_jacobi(matrix, labels, *, max_block=32):
    """Invert exact SPD principal blocks; no nonlinear/adaptive inner solve."""
    a = canonical(matrix)
    labels = np.asarray(labels)
    if labels.shape != (a.shape[0],) or labels.dtype.kind not in "iu" or max_block < 1:
        raise ValueError("A fixed integer block assignment is required")
    ordered = np.argsort(labels, kind="stable")
    cuts = np.flatnonzero(np.diff(labels[ordered])) + 1
    groups = np.split(ordered, cuts)
    if max(map(len, groups)) > max_block:
        raise ValueError("Block exceeds declared memory bound")
    sizes = {}
    for indices in groups:
        sizes.setdefault(len(indices), []).append(indices)
    out = sparse.csr_matrix(a.shape, dtype=np.float64)
    for width, blocks in sizes.items():
        addresses = np.stack(blocks)
        rows = np.broadcast_to(addresses[:, :, None], (len(blocks), width, width))
        cols = np.broadcast_to(addresses[:, None, :], rows.shape)
        dense = np.asarray(a[rows.ravel(), cols.ravel()]).reshape(rows.shape)
        factor = np.linalg.cholesky(dense)
        inverse_lower = np.linalg.solve(factor, np.broadcast_to(np.eye(width), factor.shape))
        inverses = np.swapaxes(inverse_lower, -1, -2) @ inverse_lower
        if not np.isfinite(inverses).all():
            raise ValueError("Block preconditioner overflow")
        out += sparse.csr_matrix((inverses.ravel(), (rows.ravel(), cols.ravel())), shape=a.shape)
    return FixedPreconditioner(matrix_fingerprint(a), "fixed exact principal-block Jacobi",
                               sparse.linalg.aslinearoperator(out), _FIXED_CONSTRUCTION)


@dataclass(frozen=True)
class CheckedSolution:
    value: np.ndarray
    method: str
    residual: float
    relative_residual: float
    iterations: int
    fallback: str | None
    seconds: float


def solve(matrix, capability, rhs, *, direct: Callable, initial=None, preconditioner=None,
          rtol=1e-10, atol=0.0, maxiter=None, accept=None):
    """Route a frozen numerical solve, with mandatory native direct fallback.

    Any neural or variable action must occur outside this function as an
    independently safeguarded proposed initial vector. A preconditioner for
    PCG is accepted only from a fixed, operator-bound SPD constructor.
    """
    started = perf_counter()
    a = canonical(matrix)
    working = iterative_operator(a, capability)
    fingerprint = matrix_fingerprint(working)
    if not np.isfinite([rtol, atol]).all() or not 0 < rtol < 1 or atol < 0:
        raise ValueError("Unusable solve tolerances")
    rhs = vector(rhs, a.shape[0], "RHS").copy()
    if initial is not None:
        initial = vector(initial, a.shape[0], "Initial iterate").copy()
    if preconditioner is not None and (
        capability.system_class != "SPD" or not isinstance(preconditioner, FixedPreconditioner)
        or preconditioner._construction is not _FIXED_CONSTRUCTION
        or preconditioner.matrix_sha256 != fingerprint
    ):
        raise ValueError("PCG allows only a fixed operator-bound SPD preconditioner")
    iterations = 0
    target = max(atol, rtol * float(norm(rhs, check_finite=False)))
    if not np.isfinite(target):
        raise ValueError("RHS norm overflow")

    def count(_):
        nonlocal iterations
        iterations += 1

    def checked(candidate):
        result = vector(candidate, a.shape[0], "solution")
        absolute, relative = truth(a, rhs, result)
        admitted = absolute <= target and (accept is None or bool(accept(result.copy())))
        return result, absolute, relative, admitted

    failed = None
    if capability.method in {"PCG", "MINRES"}:
        try:
            if capability.method == "PCG" and capability.system_class == "SPD":
                model = fixed_jacobi(working) if preconditioner is None else preconditioner
                candidate, status = cg(working, rhs, x0=initial, rtol=rtol / 2, atol=atol / 2,
                                       maxiter=maxiter, M=model.operator, callback=count)
            elif capability.method == "MINRES" and capability.system_class == "SYMMETRIC_NONSINGULAR_NON_SPD":
                candidate, status = minres(working, rhs, x0=initial, rtol=rtol / 2,
                                           maxiter=maxiter, callback=count, check=True)
            else:
                raise ValueError("Incompatible certified method and class")
            value, res, relative, passed = checked(candidate)
            if status == 0 and passed:
                return CheckedSolution(value, capability.method, res, relative, iterations, None,
                                       perf_counter() - started)
            failed = f"{capability.method} status={status}, true residual or guard failed"
        except (ValueError, FloatingPointError, RuntimeError) as error:
            failed = f"{capability.method}: {type(error).__name__}: {error}"
    else:
        failed = capability.proof
    value, res, relative, passed = checked(direct(rhs.copy()))
    if not passed:
        raise RuntimeError(f"Authoritative fallback failed the unchanged gate: residual={relative:.3e}")
    return CheckedSolution(value, "AUTHORITATIVE_DIRECT", res, relative, iterations, failed,
                           perf_counter() - started)
