"""R3.2 row selection on the original constrained operator in FP64."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .forecast_learning import measure_seed_gain
from .r3_mechanics import _ray_alpha, energy_certificate
from .solver_capability import vector


_ENERGY_FRACTIONS = (1., .5, .25, .125)


@dataclass(frozen=True)
class RaySelection:
    alpha: float
    alpha_r: float
    work: float
    curvature: float
    reason: str
    guard: np.ndarray
    policy: str
    fraction: float
    free_energy_ok: bool
    alpha_energy: float | None
    gain: dict | None


def _normalized(v):
    exponent = int(np.frexp(np.max(np.abs(v)))[1])
    return np.ldexp(v, -exponent), exponent


def select_ray(matrix, b, x, r, anchor, remaining, h, *, min_gain=1e-8):
    """Select a residual ray, with bounded energy recovery after an energy veto.

    The caller supplies its certified classical anchor and the residuals at
    the stage and after that anchor. All candidates use the stored state
    x + guard and the unmodified load b for admission. The fraction scales
    min(alpha_r, alpha_energy) on the energy route; alpha_energy is w/k.
    """
    if isinstance(min_gain, bool) or not np.isfinite(min_gain) or not 0 <= min_gain < 1:
        raise ValueError("Invalid minimum learned residual gain")
    n = matrix.shape[0]
    if not n or matrix.shape != (n, n):
        raise ValueError("R3.2 requires a nonempty square operator")
    if not sparse.isspmatrix_csr(matrix):
        matrix = sparse.csr_matrix(matrix)
    b = vector(b, n, "load")
    x = vector(x, n, "stage")
    r = vector(r, n, "stage residual")
    anchor = vector(anchor, n, "anchor")
    remaining = vector(remaining, n, "remaining residual")
    h = vector(h, n, "direction")
    base = vector(x + anchor, n, "anchor state")
    actual_anchor = vector(base - x, n, "rounded anchor")
    alpha_r = work = curvature = 0.
    alpha_energy = gain = None
    free_energy_ok = False

    def fallback(reason):
        return RaySelection(0., alpha_r, work, curvature, reason, anchor.copy(),
                            "fallback", 0., free_energy_ok, alpha_energy, gain)

    try:
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            image = vector(matrix @ h, n, "direction image")
            scaled_r, re = _normalized(remaining)
            scaled_h, he = _normalized(h)
            scaled_image, ie = _normalized(image)
            w = float(scaled_r @ scaled_h)
            k = float(scaled_h @ scaled_image)
            # Recover physical units for diagnostics. Keep the signs and
            # exponent difference separately for the ratio.
            with np.errstate(over="ignore"):
                work = float(np.ldexp(w, re + he))
                curvature = float(np.ldexp(k, he + ie))
            alpha_r = _ray_alpha(remaining, image)
    except (ArithmeticError, ValueError):
        return fallback("UNRESOLVED_ARITHMETIC")
    if alpha_r <= 0.:
        return fallback("INACTIVE_RAY")

    def evaluate(alpha):
        try:
            with np.errstate(over="raise", invalid="raise", under="ignore"):
                guard = anchor + alpha * h
                seed = x + guard
                actual = seed - x
                energy = energy_certificate(matrix, r, actual, actual_anchor)
            return guard, energy.against_zero and energy.against_anchor, measure_seed_gain(
                matrix, b, base, seed, min_gain=min_gain)
        except (ArithmeticError, ValueError):
            return None, False, None

    guard, free_energy_ok, gain = evaluate(alpha_r)
    if free_energy_ok:
        if gain["accepted"]:
            return RaySelection(alpha_r, alpha_r, work, curvature, gain["reason"], guard,
                                "free", 1., True, None, gain)
        return fallback(gain["reason"])
    if guard is None:
        return fallback("UNRESOLVED_ARITHMETIC")
    if w <= 0. or k <= 0.:
        return fallback("FREE_ENERGY_REJECTED")

    wm, we = np.frexp(w)
    km, ke = np.frexp(k)
    with np.errstate(over="ignore", under="ignore"):
        alpha_energy = float(np.ldexp(wm / km, re - ie + int(we) - int(ke)))
    cap = min(alpha_r, alpha_energy)
    previous = None
    for fraction in _ENERGY_FRACTIONS:
        alpha = fraction * cap
        if alpha <= 0. or alpha == previous:
            break
        previous = alpha
        guard, energy_ok, candidate_gain = evaluate(alpha)
        if candidate_gain is not None:
            gain = candidate_gain
        if energy_ok and gain["accepted"]:
            return RaySelection(alpha, alpha_r, work, curvature, gain["reason"], guard,
                                "energy", fraction, False, alpha_energy, gain)
    return fallback("ENERGY_SEARCH_EXHAUSTED")
