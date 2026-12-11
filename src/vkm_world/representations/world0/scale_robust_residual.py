"""Scale-robust whitening and normalization of a Galerkin residual (proposal, not routed).

The current contract (``pse_block.normalize_residual``, the PyTorch fallback in
``structured_pse`` and the native ``whiten_residual``/``finish_norm`` kernels)
rejects a row as soon as one non-zero component becomes zero, whether in
whitening or in the final division by peak and norm.  A single ``5e-324``
component of a residual whose amplitude is of order one then stops training,
although its contribution to the unit direction is about ``1e-324``.

This module defines the replacement contract and a NumPy and PyTorch reference:

* scaling by the peak uses an exact power of two (``frexp``/``ldexp``), so the
  scaled vector is the whitened vector with a shifted exponent, bit for bit,
  except where the shift itself lands in the subnormal range;
* every lost or subnormally rounded component is bounded by an absolute error of
  at most ``2**-1074`` (``TINY``) and charged to an explicit error budget;
* a row is valid when the bounded relative error of its unit direction stays
  within ``RELATIVE_TOLERANCE``; non-finite inputs remain invalid;
* nothing is flushed unconditionally: a component that underflows only counts
  when its bounded loss is negligible relative to the whole row.

The same algorithm must be ported to the native CUDA kernels before routing.
That changes route sources and the native library, so it needs a new route
revision and the full R2 qualification chain.
"""

from __future__ import annotations

import numpy as np

EPS = float(np.finfo(np.float64).eps)
TINY = float(np.finfo(np.float64).smallest_subnormal)
SMALLEST_NORMAL = float(np.finfo(np.float64).tiny)
RELATIVE_TOLERANCE = 64. * EPS


def _row_error_bound(width, subnormal_or_lost, norm):
    """Bound ||computed - exact|| / ||exact|| for one unit direction.

    Normal components carry a relative error of a few ulps from the product,
    the scaled norm and the division (``(width + 4) * EPS`` covers the
    recursive sum); every subnormal or lost component adds at most ``TINY``
    absolutely before division by the norm (which is ``>= 1/2`` after exact
    peak scaling).
    """
    return (width + 4.) * EPS + np.sqrt(subnormal_or_lost) * TINY / np.maximum(norm, .5)


def _tree_sum(values, pad, cat):
    """Row sums with one fixed pairwise tree (bitwise identical in every backend).

    The width is padded with zeros to a power of two, then the upper half is
    added to the lower half until one column remains.  The native kernel must
    reduce in the same tree, not in warp-shuffle order.
    """
    width = values.shape[1]
    size = 1
    while size < max(width, 1):
        size *= 2
    if size != width:
        values = cat((values, pad(values.shape[0], size - width)), 1)
    while size > 1:
        size //= 2
        values = values[:, :size] + values[:, size:]
    return values[:, 0]


def normalize_numpy(covector, inverse_root, *, tolerance=RELATIVE_TOLERANCE):
    """Return ``direction, amplitude, valid, error_bound`` for each row."""
    covector = np.asarray(covector, dtype=np.float64)
    inverse_root = np.asarray(inverse_root, dtype=np.float64)
    if covector.ndim != 2:
        raise ValueError("Expected one residual per row")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        whitened = covector * inverse_root
    finite = np.isfinite(covector).all(1) & np.isfinite(inverse_root).all(-1) & np.isfinite(whitened).all(1)
    finite &= np.all(np.broadcast_to(inverse_root, covector.shape) > 0., axis=1)
    whitened = np.where(np.isfinite(whitened), whitened, 0.)
    # Loss in whitening: a non-zero covector that became zero or subnormal.
    lost_whitening = ((covector != 0.) & (np.abs(whitened) < SMALLEST_NORMAL)).sum(1)
    peak = np.abs(whitened).max(1)
    _, exponent = np.frexp(peak)
    scaled = np.ldexp(whitened, -exponent[:, None])
    norm = np.sqrt(_tree_sum(np.square(scaled), lambda rows, extra: np.zeros((rows, extra)),
                             lambda parts, axis: np.concatenate(parts, axis)))
    direction = scaled / np.where(norm > 0., norm, 1.)[:, None]
    lost_normalization = ((whitened != 0.) & (np.abs(direction) < SMALLEST_NORMAL)).sum(1)
    with np.errstate(over="ignore"):
        amplitude = np.ldexp(norm, exponent)
    width = covector.shape[1]
    bound = _row_error_bound(width, lost_whitening + lost_normalization, norm)
    # Whitening loss is relative to the whitened amplitude: re-express it.
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        whitening_relative = np.where(amplitude > 0., np.sqrt(lost_whitening) * TINY / amplitude, 0.)
    bound = bound + np.where(np.isfinite(whitening_relative), whitening_relative, np.inf)
    zero = peak == 0.
    bound = np.where(zero & (lost_whitening > 0), np.inf, bound)
    amplitude = np.where(zero, 0., amplitude)
    valid = finite & np.isfinite(amplitude) & (bound <= tolerance)
    direction = np.where(valid[:, None], direction, np.nan)
    amplitude = np.where(valid, amplitude, np.nan)
    return direction, amplitude, valid, bound


def _torch_ldexp(torch, value, exponent):
    """Exact ``value * 2**exponent`` for |exponent| <= 2100 with a single rounding.

    ``torch.ldexp`` multiplies by ``2.**exponent``, which overflows to
    infinity above 2**1023 even when the product is finite.  Up-scaling is split
    into two exact power-of-two factors; down-scaling uses one factor, which is
    representable down to ``2**-1074``, so the only rounding is the final one.
    """
    exponent = exponent.to(torch.float64)
    first = torch.clamp(exponent, max=1000.)
    second = torch.where(exponent > 1000., exponent - first, torch.zeros_like(exponent))
    return value * torch.pow(2., first) * torch.pow(2., second)


def normalize_torch(covector, inverse_root, *, tolerance=RELATIVE_TOLERANCE):
    """PyTorch twin of :func:`normalize_numpy`; identical operations and order."""
    import torch

    if covector.dtype != torch.float64 or covector.ndim != 2:
        raise ValueError("Expected one FP64 residual per row")
    inverse_root = inverse_root.to(dtype=torch.float64, device=covector.device)
    whitened = covector * inverse_root
    finite = (torch.isfinite(covector).all(1) & torch.isfinite(inverse_root).all(-1)
              & torch.isfinite(whitened).all(1) & (inverse_root.expand_as(covector) > 0.).all(1))
    whitened = torch.where(torch.isfinite(whitened), whitened, torch.zeros_like(whitened))
    lost_whitening = ((covector != 0.) & (whitened.abs() < SMALLEST_NORMAL)).sum(1).double()
    peak = whitened.abs().amax(1)
    _, exponent = torch.frexp(peak)
    scaled = _torch_ldexp(torch, whitened, -exponent[:, None])
    norm = torch.sqrt(_tree_sum(torch.square(scaled),
                                lambda rows, extra: scaled.new_zeros((rows, extra)), torch.cat))
    direction = scaled / torch.where(norm > 0., norm, torch.ones_like(norm))[:, None]
    lost_normalization = ((whitened != 0.) & (direction.abs() < SMALLEST_NORMAL)).sum(1).double()
    amplitude = _torch_ldexp(torch, norm, exponent)
    width = covector.shape[1]
    bound = ((width + 4.) * EPS + torch.sqrt(lost_whitening + lost_normalization) * TINY
             / torch.clamp(norm, min=.5))
    whitening_relative = torch.where(amplitude > 0., torch.sqrt(lost_whitening) * TINY / amplitude,
                                     torch.zeros_like(amplitude))
    bound = bound + torch.where(torch.isfinite(whitening_relative), whitening_relative,
                                torch.full_like(bound, float("inf")))
    zero = peak == 0.
    bound = torch.where(zero & (lost_whitening > 0), torch.full_like(bound, float("inf")), bound)
    amplitude = torch.where(zero, torch.zeros_like(amplitude), amplitude)
    valid = finite & torch.isfinite(amplitude) & (bound <= tolerance)
    direction = torch.where(valid[:, None], direction, torch.full_like(direction, float("nan")))
    amplitude = torch.where(valid, amplitude, torch.full_like(amplitude, float("nan")))
    return direction, amplitude, valid, bound
