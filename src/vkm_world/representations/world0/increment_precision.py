"""Split FP64 diagnostics for small increments near a native reference state."""

from dataclasses import dataclass
from fractions import Fraction
import math

import numpy as np
from scipy import sparse

from .event_state_io import load_native_fields, save_native_fields


_SCOPE = "amhf-p10-increment-diagnostic/1"
# Below this product scale even an exact binary64 multiply error can fall
# below the smallest subnormal. Preserve it until the reduction is complete.
_FULL_PRODUCT_TAIL_FLOOR = 2.0 ** -968


def _fp64(value):
    a = np.asarray(value)
    if a.ndim != 1 or a.dtype != np.float64 or not np.isfinite(a).all():
        raise ValueError("A finite FP64 vector is required")
    return np.frombuffer(a.tobytes(), dtype=a.dtype)


def _product_terms(first, second):
    product = first * second
    if not math.isfinite(product):
        raise ArithmeticError("FP64 product exceeds the diagnostic range")
    if first and second and abs(product) < _FULL_PRODUCT_TAIL_FLOOR:
        return (Fraction(first) * Fraction(second),)
    if hasattr(math, "fma"):
        error = math.fma(first, second, -product)
    else:
        # Portable diagnostic fallback for Python versions preceding math.fma.
        error = float(Fraction(first) * Fraction(second) - Fraction(product))
    return product, error


def _split_sum(terms):
    if any(isinstance(term, Fraction) for term in terms):
        exact = sum(map(Fraction, terms))
        hi = float(exact)
        return hi, float(exact - Fraction(hi))
    hi = math.fsum(terms)
    return hi, math.fsum((*terms, -hi))


@dataclass(frozen=True, slots=True, eq=False)
class SplitIncrement:
    """Unrounded value hi + lo, with both explicitly bound FP64 parts.

    The instance is a candidate diagnostic. Existing native U/Q arrays and
    their original physical gates remain authoritative.
    """

    hi: np.ndarray
    lo: np.ndarray

    def __post_init__(self):
        hi, lo = _fp64(self.hi), _fp64(self.lo)
        if hi.shape != lo.shape:
            raise ValueError("Split parts must share the same coordinates")
        object.__setattr__(self, "hi", hi)
        object.__setattr__(self, "lo", lo)

    def rounded(self):
        """Explicitly reduce to binary64 where a legacy interface requires it."""
        value = self.hi + self.lo
        if not np.isfinite(value).all():
            raise ArithmeticError("Sum exceeds the single FP64 carrier")
        return value

    def difference(self, other):
        if not isinstance(other, SplitIncrement) or self.hi.shape != other.hi.shape:
            raise ValueError("Difference requires the same coordinates")
        values = [_split_sum((a, b, -c, -d)) for a, b, c, d in
                  zip(self.hi, self.lo, other.hi, other.lo, strict=True)]
        return _from_parts(values)

    def apply_sparse(self, operator):
        """Apply an original FP64 operator, including the low part of every product."""
        if not sparse.issparse(operator) or operator.dtype != np.float64:
            raise ValueError("A sparse FP64 mechanical, port or surface map is required")
        matrix = operator.tocsr()
        matrix.check_format(full_check=True)
        if matrix.shape[1] != len(self.hi) or not np.isfinite(matrix.data).all():
            raise ValueError("Sparse map has incompatible shape or nonfinite values")
        hi = self.hi.tolist()
        lo = self.lo.tolist()
        # Work over the original stored rows without forming a dense operator.
        values = []
        for start, finish in zip(matrix.indptr[:-1], matrix.indptr[1:], strict=True):
            terms = []
            for value, column in zip(matrix.data[start:finish], matrix.indices[start:finish], strict=True):
                coefficient = float(value)
                terms.extend(_product_terms(coefficient, hi[column]))
                terms.extend(_product_terms(coefficient, lo[column]))
            values.append(_split_sum(terms))
        return _from_parts(values)

    def work(self, force):
        effort = _fp64(force)
        if effort.shape != self.hi.shape:
            raise ValueError("Work requires a covector on the same coordinates")
        return _split_sum([term for x, y, f in zip(self.hi, self.lo, effort, strict=True)
                           for v in (x, y) for term in _product_terms(float(f), float(v))])

    def backward_euler(self, drive, ratio):
        """Diagnostic Maxwell update on a known compatible linear segment."""
        if (not isinstance(drive, SplitIncrement) or self.hi.shape != drive.hi.shape
                or not math.isfinite(ratio) or ratio < 0):
            raise ValueError("Compatible known drive and finite nonnegative ratio required")
        if ratio == 0:
            return self
        if ratio <= 1:
            new_weight = (ratio / (1 + ratio),)
            old_weight = _split_sum((1.0, -new_weight[0]))
        else:
            old_weight = (1 / (1 + ratio),)
            new_weight = _split_sum((1.0, -old_weight[0]))
        values = []
        for q, dq, u, du in zip(self.hi, self.lo, drive.hi, drive.lo, strict=True):
            terms = [term for field, coefficients in (((q, dq), old_weight), ((u, du), new_weight))
                     for value in field for weight in coefficients
                     for term in _product_terms(float(value), weight)]
            values.append(_split_sum(terms))
        return _from_parts(values)

    def save(self, path, *, clock_s, identity):
        fields = {"hi": self.hi, "lo": self.lo}
        save_native_fields(path, fields, layout={key: self.hi.shape for key in fields},
                           clock_s=clock_s, identity=identity, scope=_SCOPE)

    @classmethod
    def restore(cls, path, *, size, clock_s, identity):
        fields = load_native_fields(path, layout={"hi": (size,), "lo": (size,)},
                                    clock_s=clock_s, identity=identity, scope=_SCOPE)
        return cls(**fields)


def _from_parts(values):
    split = np.asarray(values, dtype=np.float64).reshape(-1, 2)
    return SplitIncrement(split[:, 0], split[:, 1])
