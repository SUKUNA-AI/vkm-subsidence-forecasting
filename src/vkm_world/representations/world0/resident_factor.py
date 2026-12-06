"""Compatibility and lifetime for a non-authoritative resident factor provider."""

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import os
import re
from threading import RLock
from time import perf_counter

import numpy as np
from scipy import sparse

from .event_state_io import array_digest


_HASH = re.compile(r"[a-f0-9]{64}")


def _immutable(value, dtype):
    a = np.asarray(value, dtype=dtype)
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


def _structure_digest(shape, rows, columns):
    digest = hashlib.sha256()
    for array in (shape, rows, columns):
        digest.update(np.asarray(array, dtype="<i8").tobytes())
    return digest


def _scale_congruence(matrix, scaling):
    """Scale each original coefficient once without intermediate exponent loss."""
    weight, exponent = np.frexp(scaling)
    for row_first in range(0, matrix.shape[0], 1024):
        row_last = min(row_first + 1024, matrix.shape[0])
        first, last = matrix.indptr[row_first], matrix.indptr[row_last]
        data = matrix.data[first:last]
        if not len(data):
            continue
        columns = matrix.indices[first:last]
        row_counts = np.diff(matrix.indptr[row_first:row_last + 1])
        row_weight = np.repeat(weight[row_first:row_last], row_counts)
        column_weight = weight[columns]
        combined_exponent = (np.repeat(exponent[row_first:row_last], row_counts)
                             + exponent[columns])
        mantissa, data_exponent = np.frexp(data)
        # A symmetric pair follows the same floating-point operations on both sides.
        with np.errstate(over="ignore", under="ignore"):
            result = np.ldexp((np.minimum(row_weight, column_weight) * mantissa)
                              * np.maximum(row_weight, column_weight), combined_exponent + data_exponent)
        if not np.isfinite(result).all() or np.any((data != 0) & (result == 0)):
            raise ValueError("Congruent matrix is outside the nonzero FP64 range")
        data[:] = result


@dataclass(frozen=True, slots=True)
class FactorScope:
    """Signed physical inputs which must remain compatible for factor reuse."""

    representation_sha256: str
    constraints_sha256: str
    law_sha256: str
    contact_sha256: str
    event_prefix_sha256: str
    recipe_sha256: str
    dt_s: int
    event_cursor: int

    def __post_init__(self):
        hashes = (self.representation_sha256, self.constraints_sha256, self.law_sha256,
                  self.contact_sha256, self.event_prefix_sha256, self.recipe_sha256)
        if (any(not isinstance(value, str) or not _HASH.fullmatch(value) for value in hashes)
                or type(self.dt_s) is not int or self.dt_s <= 0
                or type(self.event_cursor) is not int or self.event_cursor < 0):
            raise ValueError("A factor scope requires exact physical and positive interval identities")


@dataclass(frozen=True, slots=True, eq=False, init=False)
class BoundFactorMatrix:
    """Immutable original and congruent FP64 identities, computed once per assembly."""

    size: int
    rows: np.ndarray
    columns: np.ndarray
    values: np.ndarray
    scale: np.ndarray
    permutation: np.ndarray
    original_sha256: str
    structure_sha256: str
    numerical_sha256: str
    transform_sha256: tuple

    def __init__(self, matrix, *, expected_matrix_sha256=None, scale=None, permutation=None):
        if not sparse.issparse(matrix) or matrix.dtype != np.float64:
            raise ValueError("Bind the original sparse FP64 tangent")
        n = matrix.shape[0]
        limit = np.iinfo(np.int32).max
        if matrix.shape != (n, n) or not 0 < n < limit or not 0 < matrix.nnz < limit:
            raise ValueError("Native factor requires a nonempty square CSR in int32 range")
        a = matrix.tocsr(copy=True)
        a.check_format(full_check=True)
        a.sum_duplicates()
        a.sort_indices()
        if not a.nnz or not np.isfinite(a.data).all():
            raise ValueError("Nonfinite or empty original operator")
        original = _structure_digest(a.shape, a.indptr, a.indices)
        original.update(np.asarray(a.data, dtype="<f8").tobytes())
        original_sha = original.hexdigest()
        if expected_matrix_sha256 is not None and expected_matrix_sha256 != original_sha:
            raise ValueError("The original tangent differs from the native step binding")

        scaling = np.ones(n) if scale is None else np.asarray(scale)
        order = np.arange(n) if permutation is None else np.asarray(permutation)
        if (scaling.shape != (n,) or scaling.dtype != np.float64 or not np.isfinite(scaling).all()
                or np.any(scaling <= 0) or order.shape != (n,) or order.dtype.kind not in "iu"
                or not np.array_equal(np.sort(order), np.arange(n))):
            raise ValueError("Invalid factor scaling or permutation")
        if permutation is not None:
            a = a[order, :][:, order]
            a.sort_indices()
        if scale is not None:
            # Keep the canonical CSR pattern, including explicit stored zeros.
            _scale_congruence(a, scaling[order])
        numerical = _structure_digest(a.shape, a.indptr, a.indices)
        pattern_sha = numerical.hexdigest()
        numerical.update(np.asarray(a.data, dtype="<f8").tobytes())
        scaling = _immutable(scaling, "<f8")
        order = _immutable(order, "<i8")
        for key, value in (
            ("size", n), ("rows", _immutable(a.indptr, "<i4")),
            ("columns", _immutable(a.indices, "<i4")), ("values", _immutable(a.data, "<f8")),
            ("scale", scaling), ("permutation", order), ("original_sha256", original_sha),
            ("structure_sha256", pattern_sha), ("numerical_sha256", numerical.hexdigest()),
            ("transform_sha256", (array_digest(scaling), array_digest(order))),
        ):
            object.__setattr__(self, key, value)


@dataclass(frozen=True, slots=True)
class FactorRequest:
    scope: FactorScope
    device: str
    stream: str
    backend_version: str
    width: int
    reservation_bytes: int
    structure_sha256: str
    transform_sha256: tuple


@dataclass(frozen=True, slots=True)
class ResidentSolve:
    value: np.ndarray
    lifecycle: str
    original_sha256: str
    numerical_sha256: str
    setup_s: float
    solve_s: float
    backend_metrics: tuple[tuple[str, int | float], ...] = ()


@dataclass(slots=True)
class _Factor:
    original_sha256: str
    numerical_sha256: str
    handle: object


class ResidentFactorCache:
    """Bounded process-local factor ownership. Serialized use includes complete solve.

    build(matrix, request) returns a handle with solve(rhs), refactor(matrix)
    and close(). The provider must enforce request.reservation_bytes, from
    allocation through destruction. The caller retains the original guards.
    """

    def __init__(self, byte_limit, build, *, max_factors=1):
        if (type(byte_limit) is not int or byte_limit <= 0 or not callable(build)
                or type(max_factors) is not int or max_factors <= 0):
            raise ValueError("Positive bounded resident cache and provider required")
        self._byte_limit = byte_limit
        self._max_factors = max_factors
        self._build = build
        self._entries = OrderedDict()
        self._lock = RLock()
        self._pid = os.getpid()
        self._closed = False

    def _check_process(self):
        if os.getpid() != self._pid:
            raise RuntimeError("Resident factors must be rebuilt in the current process")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _discard(self, key):
        try:
            self._entries.pop(key).handle.close()
        except Exception:
            # An uncertain release cannot be counted as newly available quota.
            self._closed = True
            raise

    def invalidate(self, scope=None):
        """Invalidate one exact scope or the entire cache after rejected authority."""
        self._check_process()
        with self._lock:
            for key in list(self._entries):
                if scope is None or key.scope == scope:
                    self._discard(key)

    def close(self):
        self._check_process()
        with self._lock:
            self._closed = True
            error = None
            for key in list(self._entries):
                try:
                    self._discard(key)
                except Exception as failure:
                    if error is None:
                        error = failure
            if error is not None:
                raise error

    def solve(self, matrix, rhs, scope, *, reservation_bytes, device, stream, backend_version,
              allow_refactor=False):
        self._check_process()
        if (not isinstance(matrix, BoundFactorMatrix) or not isinstance(scope, FactorScope)
                or type(reservation_bytes) is not int or not 0 < reservation_bytes <= self._byte_limit
                or any(not isinstance(value, str) or not value.strip()
                       for value in (device, stream, backend_version))
                or type(allow_refactor) is not bool):
            raise ValueError("An exact resident factor request and bounded quota are required")
        b = np.asarray(rhs)
        if (b.dtype != np.float64 or b.ndim not in (1, 2) or b.shape[0] != matrix.size
                or not b.size or not np.isfinite(b).all()):
            raise ValueError("Resident solve requires matching finite FP64 right-hand sides")
        d = matrix.scale[matrix.permutation, None]
        original_ordered = b.reshape(matrix.size, -1)[matrix.permutation]
        with np.errstate(over="ignore", under="ignore"):
            ordered = np.asfortranarray(d * original_ordered)
        if not np.isfinite(ordered).all() or np.any((original_ordered != 0) & (ordered == 0)):
            raise ValueError("Congruent RHS is outside the nonzero FP64 range")
        key = FactorRequest(scope, device, stream, backend_version, ordered.shape[1], reservation_bytes,
                            matrix.structure_sha256, matrix.transform_sha256)
        with self._lock:
            if self._closed:
                raise RuntimeError("Resident factor cache is closed")
            start = perf_counter()
            factor = self._entries.get(key)
            lifecycle = "FACTOR_REUSE"
            if factor is not None and (factor.original_sha256, factor.numerical_sha256) != (
                    matrix.original_sha256, matrix.numerical_sha256):
                if allow_refactor:
                    try:
                        factor.handle.refactor(matrix)
                    except Exception:
                        self._discard(key)
                        raise
                    factor.original_sha256 = matrix.original_sha256
                    factor.numerical_sha256 = matrix.numerical_sha256
                    lifecycle = "NUMERIC_REFACTOR"
                else:
                    self._discard(key)
                    factor = None
            if factor is None:
                while (len(self._entries) >= self._max_factors
                       or sum(item.reservation_bytes for item in self._entries) + reservation_bytes
                       > self._byte_limit):
                    self._discard(next(iter(self._entries)))
                handle = self._build(matrix, key)
                factor = _Factor(matrix.original_sha256, matrix.numerical_sha256, handle)
                self._entries[key] = factor
                lifecycle = "COLD_ANALYSIS_FACTOR"
            self._entries.move_to_end(key)
            setup = perf_counter() - start
            start = perf_counter()
            try:
                solved = np.asarray(factor.handle.solve(ordered))
                if solved.shape != ordered.shape or solved.dtype != np.float64 or not np.isfinite(solved).all():
                    raise ArithmeticError("Resident backend returned an invalid solution")
                result = np.empty_like(ordered)
                with np.errstate(over="ignore", under="ignore"):
                    transformed = d * solved
                if not np.isfinite(transformed).all() or np.any((solved != 0) & (transformed == 0)):
                    raise ArithmeticError("Inverse factor coordinates outside the nonzero FP64 range")
                result[matrix.permutation] = transformed
            except Exception:
                self._discard(key)
                raise
            elapsed = perf_counter() - start
            metrics = tuple(getattr(factor.handle, "metrics", ()))
        return ResidentSolve(result.reshape(b.shape), lifecycle, matrix.original_sha256,
                             matrix.numerical_sha256, setup, elapsed, metrics)
