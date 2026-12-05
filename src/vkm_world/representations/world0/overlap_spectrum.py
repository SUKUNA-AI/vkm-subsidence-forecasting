"""Finite GenEO directions for separately assembled local and overlap forms."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh


@dataclass(frozen=True)
class LocalOverlapSpectrum:
    eigenvalues: np.ndarray
    functions: np.ndarray
    relative_residuals: np.ndarray
    overlap_rank: int
    common_nullity: int


def _symmetric_local_form(value, name):
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real")
    a = np.asarray(value, dtype=np.float64)
    if a.ndim != 2 or not a.shape[0] or a.shape[0] != a.shape[1] or not np.isfinite(a).all():
        raise ValueError(f"{name} must be a nonempty finite square matrix")
    scale = np.linalg.norm(a, ord=np.inf)
    if np.linalg.norm(a - a.T, ord=np.inf) > 32 * np.finfo(float).eps * scale:
        raise ValueError(f"{name} must be symmetric to roundoff")
    return 0.5 * (a + a.T)


def local_overlap_spectrum(neumann, overlap, weights, *, cutoff, null_rtol=1e-12):
    """Solve A_local p = lambda D A_overlap D p on the finite subspace.

    The caller assembles both forms from element energy on the declared
    regions. D contains partition-of-unity weights, including zero on the
    artificial local boundary. A principal submatrix of the full operator
    alone does not supply these forms.
    """
    a = _symmetric_local_form(neumann, "local form")
    overlap = _symmetric_local_form(overlap, "overlap form")
    weights = np.asarray(weights, dtype=np.float64)
    if overlap.shape != a.shape or weights.shape != (len(a),):
        raise ValueError("Local and overlap forms need the same coordinate basis")
    if np.any(~np.isfinite(weights) | (weights < 0) | (weights > 1)):
        raise ValueError("Invalid partition-of-unity weights")
    if not np.isfinite(cutoff) or cutoff < 0 or not 0 < null_rtol < 1:
        raise ValueError("Invalid spectral cutoff or null tolerance")

    b = weights[:, None] * overlap * weights[None, :]
    b_values, b_basis = eigh(b)
    b_tol = null_rtol * max(abs(b_values[0]), abs(b_values[-1]))
    if b_values[0] < -b_tol:
        raise ValueError("Overlap pencil metric is indefinite")
    finite = b_values > b_tol
    nfinite = int(np.count_nonzero(finite))
    active = b_basis[:, finite]
    zero = b_basis[:, ~finite]
    harmonic = active
    a_scale = np.linalg.norm(a, ord=np.inf)
    a_tol = null_rtol * a_scale
    common_nullity = 0
    if zero.shape[1]:
        kernel_block = zero.T @ a @ zero
        kernel_values, rotation = eigh(0.5 * (kernel_block + kernel_block.T))
        if kernel_values[0] < -a_tol:
            raise ValueError("Local form is indefinite on the overlap kernel")
        zero = zero @ rotation
        kernel_positive = kernel_values > a_tol
        common_nullity = int(np.count_nonzero(~kernel_positive))
        coupling = zero.T @ a @ active
        if common_nullity and np.linalg.norm(coupling[~kernel_positive], ord=np.inf) > a_tol:
            raise ValueError("A common-null direction has inconsistent local coupling")
        harmonic = active - zero[:, kernel_positive] @ (
            coupling[kernel_positive] / kernel_values[kernel_positive, None]
        )
    if nfinite == 0:
        return LocalOverlapSpectrum(
            np.empty(0), np.empty((len(a), 0)), np.empty(0), 0, common_nullity
        )
    whiten = harmonic / np.sqrt(b_values[finite])
    finite_form = whiten.T @ a @ whiten
    values, vectors = eigh(0.5 * (finite_form + finite_form.T))
    if values[0] < -null_rtol * max(1.0, abs(values[-1])):
        raise ValueError("Local finite pencil has negative energy")
    take = values <= cutoff
    full_vectors = whiten @ vectors[:, take]
    selected = np.maximum(0.0, values[take])
    numerator = np.linalg.norm(a @ full_vectors - (b @ full_vectors) * selected, axis=0)
    denominator = np.linalg.norm(full_vectors, axis=0) * (
        a_scale + np.linalg.norm(b, ord=np.inf) * selected
    )
    residual = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    return LocalOverlapSpectrum(selected, full_vectors, residual, nfinite, common_nullity)
