"""R32F baseline from two past observation intervals."""

import numpy as np


_MIDPOINTS = (np.arange(96) + 0.5) / 96
_DECAY = 10.0 ** (-3 + 3 * _MIDPOINTS[None, :])
_PERSIST = _MIDPOINTS[:, None]


def _log_rate(decay, start, end):
    interval = decay * (end - start)
    if np.ndim(interval) == 0 and interval == 0:
        return 0.0
    return -decay * start + np.log(-np.expm1(-interval) / interval)


def _log_mix(start, end):
    return np.logaddexp(
        np.log(_PERSIST), np.log1p(-_PERSIST) + _log_rate(_DECAY, start, end)
    )


def _shape_decay(early, recent, first, second):
    observed_log_ratio = np.log(early) - np.log(recent)

    def log_ratio(decay):
        return _log_rate(decay, -first - second, -second) - _log_rate(decay, -second, 0)

    lower, upper = 0.0, 20.0
    while log_ratio(upper) < observed_log_ratio:
        upper *= 2
    for _ in range(80):
        middle = (lower + upper) / 2
        if log_ratio(middle) < observed_log_ratio:
            lower = middle
        else:
            upper = middle
    return (lower + upper) / 2


def reference(early_mm_per_year, recent_mm_per_year, first_years, second_years,
              horizon_years, position):
    """Forecast residual settlement (mm), with positive values directed down."""
    early = np.asarray(early_mm_per_year, dtype=float)
    recent = np.asarray(recent_mm_per_year, dtype=float)
    x = np.asarray(position, dtype=float)
    if (early.shape != x.shape or recent.shape != x.shape or x.ndim != 1
            or x.size < 2 or not (np.diff(x) > 0).all()
            or not np.isfinite([early, recent, x]).all()):
        raise ValueError("two finite rates aligned to at least two ordered positions are required")
    durations = np.asarray([first_years, second_years, horizon_years], dtype=float)
    if not np.isfinite(durations).all() or (durations <= 0).any():
        raise ValueError("past intervals and future horizon must be positive and finite")

    first, second, horizon = durations
    mean_early, mean_recent = early.mean(), recent.mean()
    if not mean_early > mean_recent > 0:
        return horizon * recent

    recent_mixture = _log_mix(-second, 0)
    log_early = np.log(mean_recent) - recent_mixture + _log_mix(-first - second, -second)
    soft_scale = 0.25 * max(abs(mean_early), 1.0)
    with np.errstate(over="ignore"):
        mismatch = (np.exp(log_early) - mean_early) / soft_scale
        weights = 1.0 / (1.0 + mismatch**2)
    forward_rates = mean_recent * np.exp(_log_mix(0, horizon) - recent_mixture)
    mean_forecast = horizon * np.average(forward_rates, weights=weights)

    coordinates = 2 * (x - x[0]) / (x[-1] - x[0]) - 1
    basis = np.column_stack((coordinates, coordinates**2))
    basis -= basis.mean(axis=0)
    spans = np.array([first, first + second])
    centered_early = first * (early - mean_early)
    centered_total = centered_early + second * (recent - mean_recent)
    raw_shape = spans @ np.stack((centered_early, centered_total)) / (1.25 * (spans @ spans))
    coefficients = np.linalg.lstsq(basis, raw_shape, rcond=1e-10)[0]
    shape = basis @ coefficients
    shape -= shape.mean()
    decay = _shape_decay(mean_early, mean_recent, first, second)
    return mean_forecast + horizon * np.exp(_log_rate(decay, 0, horizon)) * shape
