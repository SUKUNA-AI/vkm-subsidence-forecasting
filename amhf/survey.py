"""Прогноз по трём эпохам и независимое сравнение сохранённых приращений."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .baseline import reference


@dataclass(frozen=True)
class Survey:
    markers: tuple[str, ...]
    distance_m: np.ndarray
    years: np.ndarray
    observations_mm: np.ndarray
    half_width_mm: np.ndarray
    xy_m: np.ndarray | None


_DATES = ("year_1", "year_2", "year_3")
_LEVELS = tuple(f"settlement_{i}_mm" for i in range(1, 4))
_WIDTHS = tuple(f"half_width_{i}_mm" for i in range(1, 4))
_XY = ("x_m", "y_m")
_HISTORY = ("marker", "distance_m", *_DATES, *_LEVELS, *_WIDTHS)


def _read(path, required, *groups):
    """Каждая дополнительная группа столбцов допустима только целиком."""
    rows = []
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        fields = next(reader, [])
        expected = set(required)
        for group in groups:
            if set(group).intersection(fields):
                expected.update(group)
        if len(fields) != len(expected) or set(fields) != expected:
            raise ValueError(f"{path}: неверные столбцы, ожидаются {', '.join(sorted(expected))}")
        for values in reader:
            if len(values) != len(fields) or not all(v.strip() for v in values):
                raise ValueError(f"{path}, строка {reader.line_num}: пропуск или лишнее поле")
            row = {}
            for name, value in zip(fields, values):
                if name == "marker":
                    if not value.isprintable():
                        raise ValueError(f"{path}, строка {reader.line_num}: непечатный знак в имени репера")
                    row[name] = value.strip()
                    continue
                try:
                    number = float(value)
                except ValueError as exc:
                    raise ValueError(f"{path}, строка {reader.line_num}: проверьте {name}") from exc
                if not np.isfinite(number):
                    raise ValueError(f"{path}, строка {reader.line_num}: проверьте {name}")
                row[name] = number
            rows.append(row)
    if not rows:
        raise ValueError(f"{path}: нет данных")
    return rows


def load_survey(path):
    """Строки идут в порядке строго возрастающего расстояния вдоль линии."""
    rows = _read(path, _HISTORY, _XY)

    def profiles(fields):
        return np.array([[r[k] for r in rows] for k in fields])

    markers = tuple(r["marker"] for r in rows)
    distance = np.array([r["distance_m"] for r in rows])
    dates = profiles(_DATES)
    widths = profiles(_WIDTHS)
    if len(set(markers)) != len(markers) or len(markers) < 2:
        raise ValueError("Нужны хотя бы два репера с уникальными именами")
    if not (np.diff(distance) > 0).all():
        raise ValueError("Расстояния вдоль линии должны строго возрастать")
    years = dates[:, 0]
    if not (dates == years[:, None]).all() or not (np.diff(years) > 0).all():
        raise ValueError("Нужны три общие эпохи в хронологическом порядке")
    if (widths < 0).any():
        raise ValueError("Полуширины интервалов должны быть неотрицательными")
    xy = profiles(_XY).T if "x_m" in rows[0] else None
    if xy is not None and np.unique(xy, axis=0).shape[0] != len(markers):
        raise ValueError("Разные реперы имеют одинаковые координаты на плане")
    return Survey(markers, distance, years, profiles(_LEVELS), widths, xy)


_FORECAST = ("marker", "distance_m", "years", "rate_mm", "forecast_mm")
_EXTRA = ("mechanical_mm", "baseline_mm", "common_mm", "spatial_mm")


def _prepare(output):
    folder = Path(output)
    folder.mkdir(exist_ok=True, parents=True)
    if any(folder.iterdir()):
        raise ValueError(f"{folder}: укажите новую или пустую папку")
    return folder


def _write(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def forecast(input_path, output, horizons):
    """Сохранить приращения после третьей эпохи без доступа к контролю."""
    line = load_survey(input_path)
    horizons = np.asarray(horizons, dtype=float)
    if (horizons.ndim != 1 or not horizons.size or not np.isfinite(horizons).all()
            or (horizons <= 0).any() or np.unique(horizons).size != horizons.size):
        raise ValueError("Укажите разные положительные конечные сроки в годах")
    durations = np.diff(line.years)
    early, recent = np.diff(line.observations_mm, axis=0) / durations[:, None]
    rows = []
    for years in horizons:
        rate = years * recent
        prediction = reference(early, recent, *durations, years, line.distance_m)
        if not np.isfinite([rate, prediction]).all():
            raise ValueError("Результат прогноза вышел за пределы числового диапазона")
        for i, marker in enumerate(line.markers):
            row = {
                "marker": marker, "distance_m": line.distance_m[i], "years": years,
                "rate_mm": rate[i], "forecast_mm": prediction[i],
            }
            if line.xy_m is not None:
                row["x_m"], row["y_m"] = line.xy_m[i]
            rows.append(row)
    path = _prepare(output) / "forecast.csv"
    _write(path, rows)
    return path


def _index(rows, path):
    indexed = {}
    for row in rows:
        key = row["marker"], row["years"]
        if key[1] <= 0 or key in indexed:
            raise ValueError(f"{path}: неположительный срок или повтор пары {key}")
        indexed[key] = row
    return indexed


def _validate_profiles(rows):
    by_year = {}
    geometry = {}
    for row in rows:
        marker = row["marker"]
        location = (row["distance_m"], row.get("x_m"), row.get("y_m"))
        if geometry.setdefault(marker, location) != location:
            raise ValueError(f"Между сроками изменилось положение репера {marker}")
        by_year.setdefault(row["years"], set()).add(marker)
    if any(markers != geometry.keys() for markers in by_year.values()):
        raise ValueError("Для каждого срока нужен один и тот же набор реперов")
    if len(geometry) < 2 or len({p[0] for p in geometry.values()}) != len(geometry):
        raise ValueError("Нужны хотя бы два репера с разными расстояниями вдоль линии")
    if "x_m" in rows[0] and len({p[1:] for p in geometry.values()}) != len(geometry):
        raise ValueError("Разные реперы имеют одинаковые координаты на плане")


def score(forecast_path, observed_path, output):
    """Оценить сохранённые приращения по тем же парам репер–срок."""
    predictions = _read(forecast_path, _FORECAST, _XY, _EXTRA)
    frozen = _index(predictions, forecast_path)
    _validate_profiles(predictions)
    observed = _index(_read(observed_path, ("marker", "years", "observed_mm")), observed_path)
    if frozen.keys() != observed.keys():
        raise ValueError("Наборы пар репер–срок в прогнозе и контроле должны совпадать")
    # Общая и пространственная поправки сами по себе не прогнозируют приращение.
    methods = [name for name in ("rate", "mechanical", "baseline", "forecast")
               if f"{name}_mm" in predictions[0]]
    errors = []
    by_year = {}
    for key, row in frozen.items():
        value = observed[key]["observed_mm"]
        result = {**row, "observed_mm": value}
        for method in methods:
            result[f"{method}_error_mm"] = row[f"{method}_mm"] - value
        errors.append(result)
        by_year.setdefault(row["years"], []).append(result)

    metrics = []
    for years, group in by_year.items():
        for method in methods:
            err = np.array([row[f"{method}_error_mm"] for row in group])
            summary = {
                "bias_mm": err.mean(), "mae_mm": np.abs(err).mean(),
                "rmse_mm": np.sqrt(np.mean(err**2)), "max_abs_mm": np.abs(err).max(),
            }
            if not np.isfinite(list(summary.values())).all():
                raise ValueError("Ошибка вышла за пределы числового диапазона")
            metrics.append({"years": years, "method": method, "n": len(group), **summary})
    folder = _prepare(output)
    _write(folder / "errors.csv", errors)
    _write(folder / "metrics.csv", metrics)
    return folder
