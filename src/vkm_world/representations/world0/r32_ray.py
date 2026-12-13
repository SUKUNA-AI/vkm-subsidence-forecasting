"""R3.2 row selection on the original constrained operator in FP64."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .forecast_learning import measure_seed_gain
from .r3_mechanics import _energy_comparison
from .solver_capability import vector


_ENERGY_FRACTIONS = (1., .5, .25, .125)


FATAL_RAY_REASONS = frozenset({"UNRESOLVED_ARITHMETIC", "INVALID_VECTOR", "NONFINITE_RESIDUAL"})


def is_fatal_ray_reason(reason: str) -> bool:
    """A fatal decision must stop the caller before any classical retry."""
    return reason in FATAL_RAY_REASONS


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
    min(alpha_r, alpha_energy) on the energy route. The proposal uses
    w=remaining.h, k=h.A.h even for a small skew defect. The certificate
    uses neither this slope nor the idealized motion alpha*h.

    Reject inconsistent inputs and propagate programming errors. A caller
    must check is_fatal_ray_reason before consuming a fallback guard.
    """
    if isinstance(min_gain, bool) or not np.isfinite(min_gain) or not 0 <= min_gain < 1:
        raise ValueError("Invalid minimum learned residual gain")
    n = matrix.shape[0]
    if not n or matrix.shape != (n, n):
        raise ValueError("R3.2 requires a nonempty square operator")
    if not sparse.isspmatrix_csr(matrix):
        matrix = sparse.csr_matrix(matrix)
    if np.iscomplexobj(matrix) or not np.isfinite(matrix.data).all():
        raise ValueError("R3.2 requires a finite real operator")
    if not matrix.has_canonical_format or matrix.dtype != np.float64:
        matrix = matrix.astype(np.float64, copy=True)
        matrix.sum_duplicates()
    b = vector(b, n, "load")
    x = vector(x, n, "stage")
    r = vector(r, n, "stage residual")
    anchor = vector(anchor, n, "anchor")
    remaining = vector(remaining, n, "remaining residual")
    h = vector(h, n, "direction")
    alpha_r = work = curvature = 0.
    alpha_energy = gain = None
    free_energy_ok = False

    def fallback(reason):
        return RaySelection(0., alpha_r, work, curvature, reason, anchor.copy(),
                            "fallback", 0., free_energy_ok, alpha_energy, gain)

    def evaluate(alpha):
        guard = anchor + alpha * h
        seed = x + guard
        energy = compare(seed - x)
        evidence = measure_seed_gain(matrix, b, base, seed, min_gain=min_gain)
        if is_fatal_ray_reason(evidence["reason"]):
            raise ArithmeticError(evidence["reason"])
        return guard, energy.against_zero and energy.against_anchor, evidence

    try:
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            base = x + anchor
            actual_anchor = base - x
            compare = _energy_comparison(matrix, r, actual_anchor, remaining=remaining)
            if not np.any(h) or not np.any(remaining):
                return fallback("INACTIVE_RAY")
            image = matrix @ h
            if not np.isfinite(image).all() or not np.any(image):
                return fallback("UNRESOLVED_ARITHMETIC")
            scaled_r, re = _normalized(remaining)
            scaled_h, he = _normalized(h)
            scaled_image, ie = _normalized(image)
            w = float(scaled_r @ scaled_h)
            k = float(scaled_h @ scaled_image)
            # Physical diagnostics may exceed FP64 even for usable ratios.
            with np.errstate(over="ignore"):
                work = float(np.ldexp(w, re + he))
                curvature = float(np.ldexp(k, he + ie))
            if k <= 0.:
                return fallback("UNRESOLVED_ARITHMETIC")
            numerator = scaled_r @ scaled_image
            if numerator <= 0.:
                return fallback("NONPOSITIVE_RESIDUAL_SLOPE")
            alpha_r = float(np.ldexp(numerator / (scaled_image @ scaled_image), re - ie))
            if alpha_r == 0.:
                return fallback("UNRESOLVED_ARITHMETIC")

            guard, free_energy_ok, gain = evaluate(alpha_r)
            if free_energy_ok:
                if gain["accepted"]:
                    return RaySelection(alpha_r, alpha_r, work, curvature, gain["reason"], guard,
                                        "free", 1., True, None, gain)
                return fallback(gain["reason"])
            if w <= 0.:
                return fallback("FREE_ENERGY_REJECTED")

            wm, we = np.frexp(w)
            km, ke = np.frexp(k)
            alpha_energy = float(np.ldexp(wm / km, re - ie + int(we) - int(ke)))
            cap = min(alpha_r, alpha_energy)
            previous = alpha_r
            refused_gain = None
            for fraction in _ENERGY_FRACTIONS:
                alpha = fraction * cap
                if alpha <= 0.:
                    return fallback("UNRESOLVED_ARITHMETIC")
                if alpha == previous:
                    continue
                previous = alpha
                guard, energy_ok, gain = evaluate(alpha)
                if energy_ok:
                    if gain["accepted"]:
                        return RaySelection(alpha, alpha_r, work, curvature, gain["reason"], guard,
                                            "energy", fraction, False, alpha_energy, gain)
                    refused_gain = gain
            if refused_gain is not None:
                gain = refused_gain
                return fallback(gain["reason"])
            return fallback("ENERGY_SEARCH_EXHAUSTED")
    except ArithmeticError:
        gain = None
        return fallback("UNRESOLVED_ARITHMETIC")
