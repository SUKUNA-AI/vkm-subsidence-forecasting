"""Fit, freeze predictions, then evaluate the portable R32F example."""

import csv
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np

from . import __version__
from .samples import History, Outcomes, build_window, synthetic_histories, synthetic_outcomes


_METHODS = ("rate", "mechanical", "baseline", "head_only", "forecast_only", "network")
_TRAINING_MODES = {"head_only": "fields", "forecast_only": "forecast_only", "network": "joint"}
_DEFAULT = {
    "schema_version": 1,
    "synthetic": True,
    "seed": 216201,
    "geometry": {"nx": 8, "ny": 3, "dx_m": 65.0, "dy_m": 55.0},
    "survey": {"history_years": [0.0, 3.0, 12.0], "horizons_years": [3.0, 6.0]},
    "mechanics": {
        "max_step_years": 0.25,
        "probe_years": [9.0, 12.0],
        "worlds": [
            {"law": "soft", "cut_fraction": 0.40, "backfill": True, "front": "forward"},
            {"law": "stiff", "cut_fraction": 0.38, "backfill": False, "front": "reverse"},
            {"law": "norton", "cut_fraction": 0.42, "backfill": True, "front": "forward"},
        ],
    },
    "fixtures": {"development_count": 4, "test_count": 2},
    "training": {"pretrain_steps": 1, "head_steps": 2, "joint_steps": 4, "batch_size": 2},
}


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _write_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _settings(path):
    settings = json.loads(json.dumps(_DEFAULT))
    if path is not None:
        external = _read_json(path)
        if not isinstance(external, dict) or set(external) - settings.keys():
            raise ValueError("configuration contains unknown fields")
        for name, value in external.items():
            if isinstance(settings[name], dict):
                if not isinstance(value, dict) or set(value) - settings[name].keys():
                    raise ValueError(f"{name}: unknown settings")
                settings[name].update(value)
            else:
                settings[name] = value
    if settings["schema_version"] != 1 or settings["synthetic"] is not True:
        raise ValueError("only schema version 1 and synthetic data are supported")
    for section in (settings["fixtures"], settings["training"]):
        if any(type(value) is not int or value < 1 for value in section.values()):
            raise ValueError("fixture counts and training settings must be positive integers")
    if type(settings["seed"]) is not int or not 0 <= settings["seed"] < 2**32:
        raise ValueError("seed must be an integer from 0 to 2**32-1")
    return settings


def _load_samples(path):
    obj = _read_json(path)
    if (not isinstance(obj, dict) or set(obj) != {"schema_version", "synthetic", "samples"}
            or obj["schema_version"] != 1 or obj["synthetic"] is not True
            or not isinstance(obj["samples"], list) or not obj["samples"]):
        raise ValueError("expected a nonempty synthetic sample file (schema version 1)")
    return obj["samples"]


def _write_samples(path, samples):
    _write_json(path, {"schema_version": 1, "synthetic": True, "samples": samples})


def _with_ids(samples):
    index = {sample.sample_id: sample for sample in samples}
    if len(index) != len(samples):
        raise ValueError("duplicate sample_id in survey split")
    return index


def _predictions(history, horizons, model, prior, history_years, trained):
    markers = model.geometry.station_xyz_m[:, 0]
    survey_x = model.survey_xyz_m[:, 0]
    past = prior[:len(history_years)]
    first, second = np.diff(history_years)
    rows = []
    for index, horizon in enumerate(horizons):
        mechanical = prior[len(history_years) + index] - past[-1]
        window, rate = build_window(
            history, past, mechanical, (first, second, horizon),
            markers, survey_x, model.survey_weights,
        )
        values = {
            "rate": rate, "mechanical": mechanical, "baseline": window.baseline_mm,
            **{name: result.predict(window) for name, result in trained.items()},
        }
        if not all(value.shape == markers.shape and np.isfinite(value).all() for value in values.values()):
            raise ValueError("a prediction did not provide a finite value at each station")
        for station_index, distance in enumerate(markers - markers[0]):
            rows.append({
                "sample_id": history.sample_id, "horizon_id": f"H{index + 1}",
                "years": float(horizon), "marker": f"R{station_index + 1:02d}",
                "distance_m": float(distance),
                **{f"{name}_mm": float(values[name][station_index]) for name in _METHODS},
            })
    return rows


def _score(frozen, outcomes, horizons, station_count):
    with frozen.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    errors = {}
    profile_errors = {}
    for row in rows:
        horizon_index = int(row["horizon_id"][1:]) - 1
        station_index = int(row["marker"][1:]) - 1
        observed = outcomes[row["sample_id"]].increments_mm[horizon_index, station_index]
        row["observed_mm"] = float(observed)
        row["years"] = float(row["years"])
        row["distance_m"] = float(row["distance_m"])
        for method in _METHODS:
            column = f"{method}_mm"
            row[column] = float(row[column])
            error = row[column] - observed
            row[f"{method}_error_mm"] = float(error)
            group = (row["horizon_id"], method)
            profile_errors.setdefault(group, {}).setdefault(row["sample_id"], []).append(error)
            for key in ("ALL", row["marker"]):
                errors.setdefault((*group, key), []).append(error)
    metrics = []
    for index, horizon in enumerate(horizons):
        horizon_id = f"H{index + 1}"
        for method in _METHODS:
            profiles = [
                np.asarray(values) for values in profile_errors[horizon_id, method].values()
            ]
            shape = np.concatenate([profile - profile.mean() for profile in profiles])
            for marker in ["ALL", *(f"R{i + 1:02d}" for i in range(station_count))]:
                values = np.asarray(errors[horizon_id, method, marker])
                metrics.append({
                    "horizon_id": horizon_id, "years": float(horizon), "marker": marker,
                    "method": method, "n": int(len(values)),
                    "rmse_mm": float(np.sqrt(np.mean(values**2))),
                    "bias_mm": float(values.mean()),
                    "shape_sd_mm": float(np.sqrt(np.mean(shape**2))) if marker == "ALL" else None,
                    "mae_mm": float(np.abs(values).mean()), "max_abs_mm": float(np.abs(values).max()),
                })
    return rows, metrics


def run(output, *, config=None, development=None, test_history=None, test_truth=None):
    """Run on a new or empty output directory; target file access is deferred until scoring."""
    import torch

    from .graph import PhysicsPacket
    from .mechanics import MechanicalModel, WorldParameters, synthetic_geometry
    from .training import fit

    if (test_history is None) != (test_truth is None):
        raise ValueError("provide --test-history and --test-truth together")
    output = Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("output must be a new or empty directory")
    settings = _settings(config)
    years = np.asarray(settings["survey"]["history_years"], dtype=float)
    horizons = np.asarray(settings["survey"]["horizons_years"], dtype=float)
    if (years.shape != (3,) or not np.isfinite(years).all() or years[0] < 0
            or not (np.diff(years) > 0).all() or horizons.shape != (2,)
            or not np.isfinite(horizons).all() or not 0 < horizons[0] < horizons[1]):
        raise ValueError("three ascending nonnegative history years and two ascending positive horizons are required")
    target_years = years[-1] + horizons
    timeline = np.concatenate((years, target_years))
    model = MechanicalModel(synthetic_geometry(**settings["geometry"]))
    station_count = len(model.geometry.station_xyz_m)
    mechanics = settings["mechanics"]
    step = float(mechanics["max_step_years"])
    probes = np.asarray(mechanics["probe_years"], dtype=float)
    if (not np.isfinite(step) or step <= 0 or probes.ndim != 1 or not probes.size
            or not np.isfinite(probes).all() or (probes <= 0).any() or (probes > years[-1]).any()
            or len(set(probes)) != len(probes) or not mechanics["worlds"]):
        raise ValueError("require a positive integration step, unique past probe years and at least one world")
    seed = settings["seed"]
    fixture = settings["fixtures"]
    if development is None:
        dev = synthetic_histories(model, "development", fixture["development_count"], seed, years, target_years, step)
        dev_target = synthetic_outcomes(model, "development", dev, seed, years, target_years, step)
    else:
        records = _load_samples(development)
        if any(not isinstance(item, dict) or set(item) != {"history", "outcomes"} for item in records):
            raise ValueError("each development sample requires a history and outcomes")
        dev = [History.read(item["history"], years, station_count) for item in records]
        dev_target = [Outcomes.read(item["outcomes"], target_years, station_count) for item in records]
    if [item.sample_id for item in dev] != [item.sample_id for item in dev_target]:
        raise ValueError("development histories and outcomes must have matching sample IDs")
    if test_history is None:
        test = synthetic_histories(model, "test", fixture["test_count"], seed, years, target_years, step)
    else:
        test = [History.read(item, years, station_count) for item in _load_samples(test_history)]
    if _with_ids(dev).keys() & _with_ids(test).keys():
        raise ValueError("development and test sample IDs must be disjoint")
    if max(h.epoch_offset_years + t.available_years.max() for h, t in zip(dev, dev_target)) > min(
        h.epoch_offset_years + years[-1] for h in test
    ):
        raise ValueError("development outcomes must be available by every test forecast origin")

    output.mkdir(parents=True, exist_ok=True)
    _write_json(output / "config.json", settings)
    _write_samples(output / "development.json", [
        {"history": history.record(), "outcomes": target.record()} for history, target in zip(dev, dev_target)
    ])
    _write_samples(output / "test_history.json", [history.record() for history in test])

    mechanical_years = np.union1d(timeline, probes)
    runs = [
        model.simulate(WorldParameters(**world), mechanical_years, max_step_years=step, probe_times=probes.tolist())
        for world in mechanics["worlds"]
    ]
    past_probes = [result.probes[float(year)] for result in runs for year in probes]
    packets = [PhysicsPacket(**probe.physics_kwargs()) for probe in past_probes]
    stiffness = np.mean([probe.surface_stiffness for probe in past_probes], axis=0)
    prior = np.mean([result.profiles_mm[np.searchsorted(result.years, timeline)] for result in runs], axis=0)
    _write_json(output / "mechanical_diagnostics.json", [
        {"parameters": parameters, "diagnostics": result.diagnostics}
        for parameters, result in zip(mechanics["worlds"], runs)
    ])
    first, second = np.diff(years)
    development_windows = [
        build_window(
            history, prior[:len(years)], prior[len(years) + index] - prior[len(years) - 1],
            (first, second, horizon), model.geometry.station_xyz_m[:, 0],
            model.survey_xyz_m[:, 0], model.survey_weights,
            target_mm=target.increments_mm[index],
        )[0]
        for history, target in zip(dev, dev_target) for index, horizon in enumerate(horizons)
    ]
    trained = {}
    model_metadata = {}
    frozen_files = ["config.json", "development.json", "test_history.json", "mechanical_diagnostics.json"]
    for name, mode in _TRAINING_MODES.items():
        result = fit(
            stiffness, model.survey_xyz_m, development_windows, packets,
            mode=mode, seed=seed, **settings["training"],
        )
        result.save(output / f"{name}.pt")
        _write_csv(output / f"training_{name}.csv", result.history)
        trained[name] = result
        model_metadata[name] = result.metadata
        frozen_files.extend((f"{name}.pt", f"training_{name}.csv"))
    _write_json(output / "training_metadata.json", model_metadata)
    frozen_files.append("training_metadata.json")
    frozen = output / "predictions_frozen.csv"
    _write_csv(frozen, [
        row for history in test for row in _predictions(history, horizons, model, prior, years, trained)
    ])
    frozen_files.append(frozen.name)
    freeze = {name: _sha256(output / name) for name in frozen_files}
    _write_json(output / "freeze.json", freeze)

    # Read or generate test outcomes for the first time after the model and forecasts are sealed.
    if test_truth is None:
        answers = synthetic_outcomes(model, "test", test, seed, years, target_years, step)
    else:
        answers = [Outcomes.read(item, target_years, station_count) for item in _load_samples(test_truth)]
    outcomes = _with_ids(answers)
    if outcomes.keys() != _with_ids(test).keys():
        raise ValueError("test outcomes must match the test histories exactly")
    if any(_sha256(output / name) != checksum for name, checksum in freeze.items()):
        raise RuntimeError("an artifact changed after the forecast freeze")
    _write_samples(output / "test_truth.json", [target.record() for target in answers])
    predictions, metrics = _score(frozen, outcomes, horizons, station_count)
    _write_csv(output / "predictions.csv", predictions)
    _write_csv(output / "metrics.csv", metrics)
    totals = [metric for metric in metrics if metric["marker"] == "ALL"]
    _write_json(output / "demo.json", {
        "schema_version": 1, "synthetic": True,
        "units": {"settlement": "mm", "coordinates": "m", "time": "years"},
        "method": "AMHF R32F: механический сценарий, базовая модель замедления и графовая поправка",
        "provenance": {"dataset": "AMHF synthetic fixture v1" if test_truth is None else "external synthetic fixture",
                       "seed": seed, "sign": "down_positive"},
        "horizons": [
            {
                "id": f"H{index + 1}", "label": f"Срок {horizon:g} г.", "years": float(horizon),
                "rows": [row for row in predictions if row["horizon_id"] == f"H{index + 1}"],
            }
            for index, horizon in enumerate(horizons)
        ],
    })
    summary = {
        "schema_version": 1, "pipeline_version": __version__, "synthetic": True,
        "validation_scope": "synthetic_diagnostic", "units": "mm_down_positive", "seed": seed,
        "device": "cpu", "python": platform.python_version(), "numpy": np.__version__,
        "scipy": version("scipy"), "torch": str(torch.__version__),
        "physicsnemo": version("nvidia-physicsnemo"),
        "development_ids": [history.sample_id for history in dev],
        "test_ids": [history.sample_id for history in test],
        "development_window_count": len(development_windows), "physics_packet_count": len(packets),
        "station_count": station_count, "horizons_years": horizons.tolist(),
        "metrics": totals, "freeze_sha256": _sha256(output / "freeze.json"),
        "test_truth_sha256": _sha256(output / "test_truth.json"),
        "method_definitions": {
            "rate": "Recent measured rate, extrapolated without decay",
            "mechanical": "Mean increment of the configured forward scenarios",
            "baseline": "Mechanical increment plus two-interval R32F residual forecast",
            "head_only": "Baseline plus limited feature-head correction",
            "forecast_only": "Baseline plus graph correction, refined on surveys after mechanics pretraining",
            "network": "Baseline plus jointly trained graph correction",
        },
    }
    _write_json(output / "summary.json", summary)
    return summary
