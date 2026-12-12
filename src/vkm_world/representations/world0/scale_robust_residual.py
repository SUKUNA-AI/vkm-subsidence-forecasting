"""CPU reference for a certified Galerkin residual. No dispatch or training hook.

The inputs are binary64 data. A scaled permutation represents L[order[j], j]
= lift[j]. With no mapping the first argument is already a covector. The
certificate covers the direction and relative amplitude against the exact
real vector diag(inverse_root) L.T source. See the accompanying proof.
"""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
import math

import numpy as np

EPS = float(np.finfo(np.float64).eps)
TINY = float(np.finfo(np.float64).smallest_subnormal)
SMALLEST_NORMAL = float(np.finfo(np.float64).tiny)
RELATIVE_TOLERANCE = 64 * EPS
_U = Fraction(1, 2**53)
_ETA = Fraction(1, 2**1074)


def _ceil_sqrt(n):
    k = math.isqrt(n)
    return k + (k * k < n)


def _up(value):
    """Smallest binary64 majorant. Even a positive sub-TINY term counts."""
    try:
        rounded = float(value)
    except OverflowError:
        return math.inf
    if Fraction(rounded) < value:
        return math.nextafter(rounded, math.inf)
    return rounded


@lru_cache(maxsize=128)
def _norm_error(width):
    # The scaled peak is >= 1/2. Subnormal additions have no rounding
    # error (all addends are multiples of ETA). Squares may underflow.
    depth = (width - 1).bit_length()
    tree = (1 + _U) ** depth
    square_sum = tree * (1 + _U + 4 * width * _ETA) - 1
    scaling = 2 * _ceil_sqrt(width) * _ETA
    # |sqrt(1+t)-1| <= |t|. Include the rounded sqrt and the shift.
    return (1 + scaling) * (1 + square_sum) * (1 + _U) - 1


def _row_error_bound(width, norm, exponent, k_white, k_lift, max_weight):
    """Outward upper bound for a surviving row with normal amplitude."""
    h = _norm_error(width)
    # Backwards from stored y to the exact product. Charge a subnormal
    # restriction error in the WHITENED metric, including its multiplier.
    loss = _ETA * ((1 + _U) * _ceil_sqrt(k_white)
                   + _ceil_sqrt(k_lift) * Fraction(max_weight))
    magnitude = Fraction(norm) * Fraction(2) ** exponent
    r = (1 + _U) ** 2 - 1 + loss * (1 + h) / magnitude
    if r >= 1:
        return math.inf
    # Direction numerator is recomputed without exponent limits. The
    # mantissa products and division contribute at most three roundings.
    direction = (1 + _U) ** 3 * (1 + r) / (1 - h) - 1 + _ceil_sqrt(width) * _ETA
    amplitude = (h + r) / (1 - r)
    return _up(max(direction, amplitude))


def _tree_sum(values, xp):
    """Add corresponding halves, with positive zero padding, no reassociation."""
    rows, width = values.shape
    size = 1 << (width - 1).bit_length()
    if size != width:
        shape = (rows, size - width)
        pad = np.zeros(shape) if xp is np else values.new_zeros(shape)
        values = xp.concatenate((values, pad), 1)
    while size > 1:
        size //= 2
        values = values[:, :size] + values[:, size:]
    return values[:, 0]


def _shift(xp, value, exponent):
    """Single rounding for normalized mantissas, their quotients and norms."""
    if xp is np:
        return np.ldexp(value, exponent)
    # For |value| <= 2 an exponent below -1076 always yields signed
    # zero. Above 1100 a nonzero quotient (at least 2**-36) overflows
    # anyway, possible only on rejected rows. The first product is exact.
    power = exponent.clamp(-1076, 1100).to(xp.int64)
    last = power.clamp(-1000, 1000)
    first = power - last
    return (value * ((first + 1023) << 52).view(xp.float64)
            * ((last + 1023) << 52).view(xp.float64))


def _arithmetic(xp, source, lift, weight):
    covector = source if lift is None else source * lift
    white = covector * weight
    clean = xp.where(xp.isfinite(white), white, xp.zeros_like(white))
    _, exponent = xp.frexp(xp.amax(xp.abs(clean), 1))
    mantissa, component_exp = xp.frexp(clean)
    delta = component_exp - exponent[:, None]
    scaled = _shift(xp, mantissa, delta)
    squares = _tree_sum(scaled * scaled, xp)
    # This CPU PyTorch sqrt can differ by one ulp even at 3.1875.
    # Require the same correctly rounded root after each backend's tree.
    norm = np.sqrt(squares) if xp is np else xp.from_numpy(np.sqrt(squares.numpy()))
    divisor = xp.where(norm > 0, norm, xp.ones_like(norm))
    # Preserve even a representable direction whose ordinary products
    # rounded to zero. The sequential products still govern admission.
    numerator, power = xp.frexp(source)
    if lift is not None:
        factor, shift = xp.frexp(lift)
        numerator, power = numerator * factor, power + shift
    factor, shift = xp.frexp(weight)
    quotient = (numerator * factor) / divisor[:, None]
    direction = _shift(xp, quotient, power + shift - exponent[:, None])
    amplitude = _shift(xp, norm, exponent)
    return covector, white, norm, exponent, direction, amplitude


def _fp64(value):
    array = np.asarray(value)
    if array.dtype.kind not in "iuf" or array.dtype.itemsize > 8:
        raise ValueError("Expected real inputs convertible to FP64")
    return np.asarray(array, dtype=np.float64)


def _normalize(source, inverse_root, order, lift, tolerance, xp):
    if not np.isscalar(tolerance) or not 0 <= tolerance <= RELATIVE_TOLERANCE:
        raise ValueError("Tolerance must be finite and in [0, 64 EPS]")
    if source.ndim != 2 or not source.shape[1]:
        raise ValueError("Expected one nonempty residual per row")
    rows, width = source.shape
    weight = np.broadcast_to(inverse_root, source.shape)
    finite = np.isfinite(source).all(1) & (np.isfinite(weight) & (weight > 0)).all(1)
    if order is not None:
        order = np.asarray(order)
        if (order.dtype.kind not in "iu" or order.shape != (width,)
                or not np.array_equal(np.sort(order), np.arange(width))):
            raise ValueError("Expected a permutation of all source columns")
        if lift is None:
            raise ValueError("A permutation requires lift coefficients")
        source = source[:, order]
    if lift is not None:
        if lift.shape != (width,):
            raise ValueError("Expected one lift coefficient per column")
        finite &= np.isfinite(lift).all() & (lift != 0).all()

    with np.errstate(all="ignore"):
        if (np.multiply(SMALLEST_NORMAL, 0.5) == 0
                or np.ldexp(np.float64(TINY), 1074) != 1):
            raise ArithmeticError("Gradual FP64 underflow is required")
        if xp is np:
            results = _arithmetic(np, source, lift, weight)
        else:
            # Keep products, reductions, shifts and division on CPU tensors.
            def tensor(a):
                return xp.from_numpy(a.copy())

            results = tuple(v.numpy() for v in _arithmetic(
                xp, tensor(source), None if lift is None else tensor(lift), tensor(weight)))
        covector, white, norm, exponent, direction, amplitude = results
        finite &= (np.isfinite(covector).all(1) & np.isfinite(white).all(1)
                   & np.isfinite(amplitude) & np.isfinite(direction).all(1))
        zero = (source == 0).all(1)
        lost = (covector != 0) & (np.abs(white) < SMALLEST_NORMAL)
        k_white = lost.sum(1)
        k_lift = np.zeros(rows, dtype=np.int64)
        max_weight = np.zeros(rows)
        if lift is not None:
            affected = (source != 0) & (np.abs(covector) < SMALLEST_NORMAL)
            k_lift = affected.sum(1)
            max_weight = np.max(weight, axis=1, where=affected, initial=0.)
        bound = np.full(rows, np.inf)
        bound[finite & zero] = 0.
        # Keep the prototype's rejection of wholly subnormal rows.
        eligible = (finite & ~zero & (np.abs(white).max(1) >= SMALLEST_NORMAL)
                    & (norm >= .5) & (amplitude >= SMALLEST_NORMAL))
        for i in np.flatnonzero(eligible):
            bound[i] = _row_error_bound(width, float(norm[i]), int(exponent[i]),
                                        int(k_white[i]), int(k_lift[i]), float(max_weight[i]))
        valid = bound <= tolerance
        direction[~valid] = np.nan
        amplitude[~valid] = np.nan
    return direction, amplitude, valid, bound


def normalize_numpy(covector, inverse_root, *, order=None, lift=None,
                    tolerance=RELATIVE_TOLERANCE):
    """Return direction, amplitude, validity and joint bound, one per row.

    With lift, pass the native residual as covector and optionally supply
    order (identity by default). Structural errors raise ValueError, bad
    numerical rows return NaN outputs and cannot pass the tolerance.
    """
    return _normalize(_fp64(covector), _fp64(inverse_root), order,
                      None if lift is None else _fp64(lift), tolerance, np)


def normalize_torch(covector, inverse_root, *, order=None, lift=None,
                    tolerance=RELATIVE_TOLERANCE):
    """CPU tensor reference, forward only. No device transfers or autograd."""
    import torch

    def array(t):
        if t is None:
            return None
        if t.device.type != "cpu" or t.requires_grad:
            raise ValueError("Expected detached CPU tensors")
        return t.numpy()

    if covector.dtype != torch.float64:
        raise ValueError("Expected FP64 residuals")
    values = _normalize(array(covector), _fp64(array(inverse_root)), array(order),
                        None if lift is None else _fp64(array(lift)), tolerance, torch)
    return tuple(torch.from_numpy(v) for v in values)
