"""Mean-free settlement increments on a fixed, preregistered PL-12 profile."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .operators import difference_covariance, triangle_weights, validate_state


QUANTITY_ID = "PL12_MEAN_FREE_INCREMENT_FROM_2004_M"
DEVELOPMENT_YEARS = (1992, 1995, 2004)
FORECAST_YEARS = (2007, 2010)
STATION_IDS = tuple(f"SKRU1_PL12:rp{i}" for i in range(45, 79) if i not in (58, 59, 77))


def mean_free(values):
    """Remove a common vertical offset on the final, fixed station axis."""
    values = np.asarray(values, dtype=np.float64)
    if not values.ndim or values.shape[-1] < 2 or not np.isfinite(values).all():
        raise ValueError("Expected finite values for at least two fixed stations")
    return values - np.mean(values, axis=-1, keepdims=True)


def _validate_weights(weights):
    weights = np.asarray(weights, dtype=np.float64)
    if (weights.ndim != 2 or weights.shape[0] < 2 or weights.shape[1] == 0
            or not np.isfinite(weights).all()
            or not np.allclose(weights.sum(axis=1), 1.0, rtol=0.0, atol=1e-12)):
        raise ValueError("Station supports must reproduce constant displacement")
    return weights


@dataclass(frozen=True)
class ProfileBinding:
    """One epoch's linear sampling bound to a verified surface and frame."""

    station_ids: tuple[str, ...]
    frame_id: str
    weights: np.ndarray

    def __post_init__(self):
        ids = tuple(self.station_ids)
        if any(not isinstance(key, str) or not key.strip() for key in ids) or len(set(ids)) != len(ids):
            raise ValueError("Station identities must be nonempty and unique")
        if (not isinstance(self.frame_id, str) or not self.frame_id.strip()
                or self.frame_id.strip().upper() == "UNKNOWN"):
            raise ValueError("A verified common frame is required")
        weights = _validate_weights(self.weights)
        if len(weights) != len(ids):
            raise ValueError("Station weights and identities do not align")
        # Back the array with immutable bytes, including against a caller changing the NumPy write flag.
        immutable = np.frombuffer(weights.tobytes(), dtype=weights.dtype).reshape(weights.shape)
        object.__setattr__(self, "station_ids", ids)
        object.__setattr__(self, "weights", immutable)

    @classmethod
    def from_surface(cls, *, station_ids, model_frame_id, station_frame_id,
                     xy_m, triangles, station_xy_m):
        if model_frame_id != station_frame_id:
            raise ValueError("The surface and stations require a verified common frame")
        weights, _ = triangle_weights(xy_m, triangles, station_xy_m)
        return cls(tuple(station_ids), model_frame_id, weights)

    def station_settlement(self, displacement, *, state_frame_id, unit):
        state = validate_state(np.asarray(displacement)[None, ...], frame_id=state_frame_id,
                               observation_frame_id=self.frame_id, unit=unit)[0]
        if state.shape[0] != self.weights.shape[1]:
            raise ValueError("Displacement and profile binding use different nodes")
        return -(self.weights @ state[:, 2])


def profile_increment(current: ProfileBinding, origin: ProfileBinding, current_u, origin_u,
                      *, state_frame_id, unit):
    """Evaluate D(s(t) − s(t₀)), with settlement positive down and identical station IDs."""
    _require_common_support(current, origin)
    current_s = current.station_settlement(current_u, state_frame_id=state_frame_id, unit=unit)
    origin_s = origin.station_settlement(origin_u, state_frame_id=state_frame_id, unit=unit)
    return mean_free(current_s - origin_s)


def _require_common_support(current, origin):
    if current.station_ids != origin.station_ids or current.frame_id != origin.frame_id:
        raise ValueError("Epochs must use the same ordered station support and frame")


def profile_increment_adjoint(current: ProfileBinding, origin: ProfileBinding, residual):
    """Apply the transpose to the current and origin vertical displacement DOFs."""
    _require_common_support(current, origin)
    residual = mean_free(residual)
    if residual.shape != (len(current.station_ids),):
        raise ValueError("Residual does not use the fixed station support")
    return -(current.weights.T @ residual), origin.weights.T @ residual


def profile_increment_covariance(covariance, station_count):
    """Propagate a covariance ordered [current stations, origin stations]."""
    if station_count < 2:
        raise ValueError("A relative observation needs at least two stations")
    centering = np.eye(station_count) - 1.0 / station_count
    return difference_covariance(covariance, np.hstack((centering, -centering)))


def development_matrix(rows):
    """Load exactly the frozen development cohort from a role-isolated view, in metres."""
    values = {}
    for row in rows:
        key = (row["epoch_year"], row["station_id"])
        if (row["role"] != "DEVELOPMENT" or key[0] not in DEVELOPMENT_YEARS
                or key[1] not in STATION_IDS or key in values):
            raise ValueError("Found a non-development, foreign, or duplicate observation")
        values[key] = float(row["settlement_mm"]) / 1000.0
    if len(values) != len(DEVELOPMENT_YEARS) * len(STATION_IDS):
        raise ValueError("Development station-year support is incomplete")
    matrix = np.array([[values[year, station] for station in STATION_IDS]
                       for year in DEVELOPMENT_YEARS])
    if not np.isfinite(matrix).all():
        raise ValueError("Development observations must be finite")
    return matrix


def profile_baselines(settlement_m):
    """B0 persistence and B1 OLS slope anchored to the observed 2004 profile."""
    settlement_m = np.asarray(settlement_m, dtype=np.float64)
    if settlement_m.shape != (len(DEVELOPMENT_YEARS), len(STATION_IDS)):
        raise ValueError("Expected the frozen development station-year matrix")
    development = mean_free(settlement_m - settlement_m[-1])
    years = np.array(DEVELOPMENT_YEARS, dtype=np.float64)
    centered_years = years - years.mean()
    slope = (centered_years @ development) / (centered_years @ centered_years)
    extrapolation = (np.array(FORECAST_YEARS) - DEVELOPMENT_YEARS[-1])[:, None] * slope
    return {"B0": np.zeros_like(extrapolation), "B1": mean_free(extrapolation)}
