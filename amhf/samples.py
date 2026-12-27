"""Assemble survey windows from past profiles and build disjoint synthetic cases."""

from dataclasses import dataclass

import numpy as np

from .baseline import reference


def _validate_id(value):
    allowed = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
    if not isinstance(value, str) or not value or any(char not in allowed for char in value):
        raise ValueError("sample_id must contain only ASCII letters, digits, hyphens or underscores")


@dataclass(frozen=True)
class History:
    sample_id: str
    epoch_offset_years: float
    available_years: np.ndarray
    observations_mm: np.ndarray
    half_width_mm: np.ndarray

    @classmethod
    def read(cls, record, history_years, station_count):
        names = {
            "sample_id", "epoch_offset_years", "available_years",
            "observations_mm", "half_width_mm",
        }
        if not isinstance(record, dict) or set(record) != names:
            raise ValueError("history must contain exactly the defined past-profile fields")
        sample_id = record["sample_id"]
        _validate_id(sample_id)
        offset = float(record["epoch_offset_years"])
        available = np.asarray(record["available_years"], dtype=float)
        obs = np.asarray(record["observations_mm"], dtype=float)
        widths = np.asarray(record["half_width_mm"], dtype=float)
        if (available.shape != history_years.shape or not np.isfinite(available).all()
                or (available < history_years).any() or (available > history_years[-1]).any()
                or not np.isfinite(offset)):
            raise ValueError(f"{sample_id}: all history must be available by the forecast origin")
        if (obs.shape != (len(history_years), station_count) or obs.shape != widths.shape
                or not np.isfinite(obs).all() or not np.isfinite(widths).all() or (widths < 0).any()):
            raise ValueError(f"{sample_id}: invalid past profiles or measurement half-widths")
        return cls(sample_id, offset, available, obs, widths)

    def record(self):
        return {
            "sample_id": self.sample_id,
            "epoch_offset_years": self.epoch_offset_years,
            "available_years": self.available_years.tolist(),
            "observations_mm": self.observations_mm.tolist(),
            "half_width_mm": self.half_width_mm.tolist(),
        }


@dataclass(frozen=True)
class Outcomes:
    sample_id: str
    available_years: np.ndarray
    increments_mm: np.ndarray

    @classmethod
    def read(cls, record, target_years, station_count):
        names = {"sample_id", "available_years", "increments_mm"}
        if not isinstance(record, dict) or set(record) != names:
            raise ValueError("outcomes must contain exactly the defined target fields")
        sample_id = record["sample_id"]
        _validate_id(sample_id)
        available = np.asarray(record["available_years"], dtype=float)
        values = np.asarray(record["increments_mm"], dtype=float)
        if (available.shape != target_years.shape or not np.isfinite(available).all()
                or (available < target_years).any() or values.shape != (len(target_years), station_count)
                or not np.isfinite(values).all()):
            raise ValueError(f"{sample_id}: invalid target profiles or availability")
        return cls(sample_id, available, values)

    def record(self):
        return {
            "sample_id": self.sample_id,
            "available_years": self.available_years.tolist(),
            "increments_mm": self.increments_mm.tolist(),
        }


def build_window(history, past_mechanical, future_mechanical, durations,
                 station_x, survey_x, lift, *, target_mm=None):
    """Return a graph input and the comparison using the recent measured rate."""
    from .graph import SurveyWindow

    first, second, horizon = durations
    early, recent = np.diff(history.observations_mm - past_mechanical, axis=0) / np.array(
        [[first], [second]]
    )
    center_early = early - early.mean()
    center_recent = recent - recent.mean()
    scale = max(
        1.0, np.median(np.abs(recent)),
        np.median(history.half_width_mm[1:].sum(axis=0)) / second,
    )
    baseline = future_mechanical + reference(early, recent, first, second, horizon, station_x)
    signals = np.stack([np.interp(survey_x, station_x, rate) for rate in (early, recent)]) / 1000
    x = 2 * (station_x - survey_x[0]) / (survey_x[-1] - survey_x[0]) - 1
    features = np.column_stack((
        early / scale, recent / scale, center_early / scale, center_recent / scale,
        x, baseline / (horizon * scale),
        np.broadcast_to(np.log1p(durations), (len(x), 3)),
    ))
    # A degenerate recent shape should have effectively zero correction amplitude.
    scales = np.array([horizon * scale, horizon * max(recent.std(), 1e-12)])
    window = SurveyWindow(
        signals_m=signals, lift=lift, features=np.clip(features, -5, 5),
        baseline_mm=baseline, scales_mm=scales, target_mm=target_mm,
    )
    rate = (history.observations_mm[-1] - history.observations_mm[-2]) * (horizon / second)
    return window, rate


def _synthetic_profile(model, split, number, seed, years, max_step_years):
    from .mechanics import WorldParameters

    stream_id = {"development": 1, "test": 2}[split]
    random = np.random.default_rng(np.random.SeedSequence([seed, stream_id, number]))
    world = WorldParameters(
        law=str(random.choice(["soft", "stiff", "norton"])),
        cut_fraction=float(random.uniform(0.33, 0.48)),
        backfill=bool(number % 2),
        front="forward" if number % 2 == 0 else "reverse",
        deep_start=float(random.uniform(8.5, 9.5)),
    )
    profile = model.simulate(world, years, max_step_years=max_step_years).profiles_mm
    xx = model.geometry.station_xyz_m[:, 0]
    coordinate = 2 * (xx - xx[0]) / (xx[-1] - xx[0]) - 1
    gradient = random.uniform(-0.15, 0.15)
    curvature = random.uniform(-0.16, 0.28)
    offset_rate = random.uniform(0.15, 0.5)
    decay = random.uniform(0.07, 0.16)
    initial_rate = random.uniform(2.0, 5.0)
    trend = initial_rate * -np.expm1(-decay * years) / decay + offset_rate * years
    shape = 1 + gradient * coordinate + curvature * (coordinate**2 - 1 / 3)
    # An additional smooth trend gives the synthetic observation generator its own law.
    return profile + trend[:, None] * shape


def synthetic_histories(model, split, count, seed, history_years, target_years, max_step_years):
    """Return past profiles only. Test generation stops at the forecast origin."""
    offset = -float(target_years[-1]) - 10.0 if split == "development" else 0.0
    prefix = "DEV" if split == "development" else "TEST"
    return [
        History(
            sample_id=f"{prefix}-{number + 1:02d}", epoch_offset_years=offset,
            available_years=history_years.copy(),
            observations_mm=_synthetic_profile(model, split, number, seed, history_years, max_step_years),
            half_width_mm=np.full((len(history_years), len(model.geometry.station_xyz_m)), 0.05),
        )
        for number in range(count)
    ]


def synthetic_outcomes(model, split, histories, seed, history_years, target_years, max_step_years):
    """Generate targets separately from the available past profiles."""
    years = np.concatenate((history_years, target_years))
    return [
        Outcomes(
            sample_id=history.sample_id, available_years=target_years.copy(),
            increments_mm=(
                _synthetic_profile(model, split, index, seed, years, max_step_years)[len(history_years):]
                - history.observations_mm[-1]
            ),
        )
        for index, history in enumerate(histories)
    ]
