"""Chronological FP64 prefix reference for prescribed diagonal affine drives."""
import numpy as np


def _fp64(value, name):
    a = np.asarray(value)
    if a.dtype != np.float64 or not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite FP64")
    return a


def maxwell_be_affine(ratios, end_drive):
    """Return a,b for a prescribed BE step q_new=a*q_old+b. Shape: time × lanes."""
    h = _fp64(ratios, "Maxwell ratios")
    u = _fp64(end_drive, "prescribed end drive")
    if h.ndim != 2 or h.shape != u.shape or np.any(h < 0):
        raise ValueError("nonnegative Maxwell ratios and matching prescribed drives required")
    denom = 1.0+h
    return 1.0/denom, (h/denom)*u


def affine_prefix_states(a, b, initial):
    """Apply inclusive ordered prefixes T_i∘…∘T_0 to initial (one lane axis).

    This reference is for exogenous coefficients and drives. Carry the last
    state into a later chunk or encode a known reset by a=0, b=reset value.
    """
    a = _fp64(a, "linear coefficient")
    b = _fp64(b, "constant coefficient")
    initial = _fp64(initial, "initial carry")
    if a.ndim != 2 or a.shape != b.shape or initial.shape != (a.shape[1],):
        raise ValueError("affine prefix shapes differ")

    pa, pb = a.copy(), b.copy()
    offset = 1
    with np.errstate(over="ignore", invalid="ignore"):
        while offset < len(pa):
            # Copies on the RHS preserve the complete preceding tree level.
            pb[offset:] = pa[offset:]*pb[:-offset]+pb[offset:]
            pa[offset:] = pa[offset:]*pa[:-offset]
            offset *= 2
        states = pa*initial+pb
    if not np.isfinite(states).all():
        raise ValueError("nonfinite affine prefix")

    np.copyto(states, b, where=a == 0.0)
    identity = (a == 1.0) & (b == 0.0)
    if identity.any():
        # A zero-duration identity must return the actual preceding prefix,
        # including its sign bit, even when tree grouping changes arithmetic.
        index = np.maximum.accumulate(np.where(identity, 0, np.arange(len(a))[:, None]+1), axis=0)
        states = np.take_along_axis(np.vstack((initial, states)), index, axis=0)
    return states
