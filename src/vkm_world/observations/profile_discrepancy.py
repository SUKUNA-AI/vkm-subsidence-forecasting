"""Low-rank, observation-space discrepancy on fixed profile support."""

from dataclasses import dataclass

import numpy as np


def _zero_mean(value):
    return value - value.mean(axis=-1, keepdims=True)


@dataclass(frozen=True)
class ProfileTrend:
    """Linear discrepancy trend in two orthogonalized profile shape modes."""

    basis: np.ndarray
    slope_m_per_year: np.ndarray
    reference_year: int
    last_development_year: int
    epoch_weights_per_year: np.ndarray

    def increment(self, target_year, from_year):
        return (target_year - from_year) * (self.basis @ self.slope_m_per_year)

    def digitization_increment_envelope(self, target_year, from_year, halfwidth_m):
        """Bound translation of an input box through the fitted deterministic map."""
        widths = np.asarray(halfwidth_m, dtype=float)
        if (widths.shape != (len(self.epoch_weights_per_year), len(self.basis))
                or not np.isfinite(widths).all() or np.any(widths < 0)):
            raise ValueError("One finite nonnegative halfwidth per development observation required")
        # The reference observations are shared, so form their net coefficients first.
        projected = (abs(self.epoch_weights_per_year) @ widths) @ abs(self.basis @ self.basis.T)
        return abs(target_year - from_year) * projected


def fit_profile_trend(development_years, coordinate, observed_m, modeled_m, *, shrinkage):
    """Fit a datum-safe linear discrepancy trend in two geometry-only modes.

    `observed_m` and `modeled_m` measure settlement positive down on common
    stations. `coordinate` must increase in station order. The regularizer is
    the prescribed fraction of the unregularized design Gram, the same for
    both orthonormal coefficients.
    """
    years = np.asarray(development_years)
    position = np.asarray(coordinate, dtype=float)
    observed = np.asarray(observed_m, dtype=float)
    modeled = np.asarray(modeled_m, dtype=float)
    if (years.ndim != 1 or len(years) < 2 or years.dtype.kind not in "iu"
            or np.any(years[1:] <= years[:-1])):
        raise ValueError("Development years must be increasing integers")
    if (position.ndim != 1 or len(position) < 3 or not np.isfinite(position).all()
            or np.any(position[1:] <= position[:-1])):
        raise ValueError("At least three finite ordered profile positions required")
    if (observed.shape != (len(years), len(position)) or observed.shape != modeled.shape
            or not np.isfinite(observed).all() or not np.isfinite(modeled).all()):
        raise ValueError("Observation and model must cover the same fixed profile and epochs")
    if not np.isfinite(shrinkage) or shrinkage < 0.:
        raise ValueError("Shrinkage must be finite and nonnegative")
    distance = 2. * (position - position[0]) / (position[-1] - position[0]) - 1.
    design = _zero_mean(np.vstack((distance, distance**2))).T
    basis, upper = np.linalg.qr(design, mode="reduced")
    basis *= np.sign(np.diag(upper))[None, :]
    np.testing.assert_allclose(basis.sum(axis=0), 0., atol=1e-12, rtol=0.)
    delta = (observed - observed[0]) - (modeled - modeled[0])
    time = (years[1:] - years[0]).astype(float)
    weights = time / ((1. + shrinkage) * (time @ time))
    slope = (weights @ _zero_mean(delta[1:])) @ basis
    return ProfileTrend(
        basis, slope, int(years[0]), int(years[-1]), np.r_[-weights.sum(), weights]
    )
