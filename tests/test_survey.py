import csv
from pathlib import Path

import numpy as np
import pytest

from amhf import survey
from amhf.baseline import reference


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
LINE = EXAMPLES / "line.csv"
CONTROL = EXAMPLES / "observed.csv"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_example_matches_reference_and_rate(tmp_path):
    line = survey.load_survey(LINE)
    assert line.markers[0] == "R01"
    assert line.observations_mm.shape == line.half_width_mm.shape == (3, 9)
    np.testing.assert_array_equal(line.years, [2010, 2013, 2022])
    np.testing.assert_array_equal(line.xy_m[1], [127, 236])
    assert np.unique(np.diff(line.distance_m)).size > 1

    frozen = survey.forecast(LINE, tmp_path, [1.5, 6])
    rows = read(frozen)
    assert len(rows) == 18
    first, second, third = line.observations_mm
    early, recent = (second - first) / 3, (third - second) / 9
    for years in (1.5, 6):
        group = [r for r in rows if float(r["years"]) == years]
        assert [r["marker"] for r in group] == list(line.markers)
        np.testing.assert_allclose([float(r["rate_mm"]) for r in group], recent * years)
        np.testing.assert_allclose(
            [float(r["forecast_mm"]) for r in group],
            reference(early, recent, 3, 9, years, line.distance_m),
        )
        np.testing.assert_allclose([[float(r["x_m"]), float(r["y_m"])] for r in group], line.xy_m)


def test_no_plan_fractional_dates_and_negative_rate(tmp_path):
    rows = read(LINE)[:2]
    for row in rows:
        del row["x_m"], row["y_m"]
        row.update(year_2=2011.25, year_3=2013.75, settlement_3_mm=-1)
    path = write(tmp_path / "line.csv", rows)
    assert survey.load_survey(path).xy_m is None
    output = read(survey.forecast(path, tmp_path / "f", [2]))
    assert set(output[0]) == {"marker", "distance_m", "years", "rate_mm", "forecast_mm"}
    for row in output:
        assert row["rate_mm"] == row["forecast_mm"]
    assert float(output[0]["forecast_mm"]) == -4


@pytest.mark.parametrize("changes", [
    {"marker": "R01"}, {"marker": " "}, {"settlement_3_mm": ""},
    {"distance_m": "0"}, {"distance_m": "-1"}, {"year_2": "2012"},
    {"half_width_2_mm": "-1"}, {"x_m": "nan"}, {"settlement_1_mm": "inf"},
])
def test_bad_row(tmp_path, changes):
    rows = read(LINE)
    rows[1].update(changes)
    with pytest.raises(ValueError):
        survey.load_survey(write(tmp_path / "bad.csv", rows))


@pytest.mark.parametrize("changes", [
    {"observed_mm": 1}, {"year_2": 2010}, {"year_3": 2009},
])
def test_future_column_or_unordered_dates(tmp_path, changes):
    rows = read(LINE)
    for row in rows:
        row.update(changes)
    with pytest.raises(ValueError):
        survey.load_survey(write(tmp_path / "bad.csv", rows))


@pytest.mark.parametrize("horizons", [[], [0], [-1], [3, 3], [float("nan")], [np.inf]])
def test_bad_horizons(tmp_path, horizons):
    with pytest.raises(ValueError):
        survey.forecast(LINE, tmp_path, horizons)
    assert not list(tmp_path.iterdir())


def test_score_uses_only_saved_values_by_marker_and_horizon(tmp_path, monkeypatch):
    frozen = survey.forecast(LINE, tmp_path / "f", [3, 6])
    previous = frozen.read_bytes()
    observed = write(tmp_path / "control.csv", read(CONTROL)[::-1])
    with pytest.raises(ValueError):
        survey.forecast(LINE, frozen.parent, [1])
    monkeypatch.setattr(survey, "reference", lambda *args: pytest.fail("Повторный прогноз"))
    folder = survey.score(frozen, observed, tmp_path / "s")
    assert frozen.read_bytes() == previous
    errors = read(folder / "errors.csv")
    assert len(errors) == 18
    assert errors[0]["observed_mm"] == "1.4"
    assert float(errors[0]["forecast_error_mm"]) == float(errors[0]["forecast_mm"]) - 1.4
    metrics = read(folder / "metrics.csv")
    assert len(metrics) == 4
    assert all(int(r["n"]) == 9 for r in metrics)
    with pytest.raises(ValueError):
        survey.score(frozen, observed, folder)
    assert frozen.read_bytes() == previous


def test_full_score_distinguishes_methods(tmp_path):
    methods = ["rate", "mechanical", "baseline", "forecast"]
    rows = [{"marker": marker, "distance_m": d, "years": 3,
             "common_mm": 1.5, "spatial_mm": -0.5,
             **{f"{name}_mm": i + 1 for i, name in enumerate(methods)}}
            for marker, d in [("A", 0), ("B", 75)]]
    targets = [{"marker": "A", "years": 3, "observed_mm": 0},
               {"marker": "B", "years": 3, "observed_mm": 4}]
    folder = survey.score(write(tmp_path / "f.csv", rows), write(tmp_path / "o.csv", targets),
                          tmp_path / "s")
    metrics = {r["method"]: r for r in read(folder / "metrics.csv")}
    assert set(metrics) == set(methods)
    row = read(folder / "errors.csv")[0]
    assert (row["common_mm"], row["spatial_mm"]) == ("1.5", "-0.5")
    assert "common_error_mm" not in row and "spatial_error_mm" not in row
    for i, name in enumerate(methods):
        assert float(metrics[name]["bias_mm"]) == i - 1
    assert float(metrics["rate"]["mae_mm"]) == 2
    assert float(metrics["rate"]["rmse_mm"]) == pytest.approx(np.sqrt(5))
    assert float(metrics["rate"]["max_abs_mm"]) == 3


@pytest.mark.parametrize("file", ["forecast", "observed"])
@pytest.mark.parametrize("issue", ["missing", "duplicate", "unexpected"])
def test_score_invalid_keys(tmp_path, file, issue):
    frozen = survey.forecast(LINE, tmp_path / "f", [3, 6])
    observed = write(tmp_path / "control.csv", read(CONTROL))
    bad = frozen if file == "forecast" else observed
    rows = read(bad)
    if issue == "missing":
        rows.pop()
    elif issue == "duplicate":
        rows.append(rows[0])
    else:
        rows[0]["marker"] = "unknown"
    write(bad, rows)
    with pytest.raises(ValueError):
        survey.score(frozen, observed, tmp_path / "s")
    assert not (tmp_path / "s").exists()


@pytest.mark.parametrize("changes", [
    {"marker": "R\x0102"}, {"x_m": 100, "y_m": 200},
])
def test_bad_plan_or_name(tmp_path, changes):
    rows = read(LINE)
    rows[1].update(changes)
    with pytest.raises(ValueError):
        survey.load_survey(write(tmp_path / "line.csv", rows))


@pytest.mark.parametrize("field", ["x_m", "y_m"])
def test_shared_single_coordinate_is_valid(tmp_path, field):
    rows = read(LINE)
    for row in rows:
        row[field] = 100
    frozen = survey.forecast(write(tmp_path / "line.csv", rows), tmp_path / "f", [3, 6])
    survey.score(frozen, CONTROL, tmp_path / "s")


@pytest.mark.parametrize("issue", [
    "missing", "distance_m", "x_m", "y_m", "duplicate_xy", "duplicate_distance", "name",
])
def test_score_requires_identical_line_even_when_control_matches(tmp_path, issue):
    frozen = survey.forecast(LINE, tmp_path / "f", [3, 6])
    rows = read(frozen)
    if issue == "missing":
        rows.pop()
    elif issue == "name":
        for row in rows:
            row["marker"] += "\x01"
    elif issue == "duplicate_xy":
        for row in rows:
            row.update(x_m=100, y_m=200)
    elif issue == "duplicate_distance":
        for row in rows:
            row["distance_m"] = 0
    else:
        rows[-1][issue] = 1000
    observed = [{"marker": r["marker"], "years": r["years"], "observed_mm": 1} for r in rows]
    with pytest.raises(ValueError):
        survey.score(write(frozen, rows), write(tmp_path / "obs.csv", observed), tmp_path / "s")
