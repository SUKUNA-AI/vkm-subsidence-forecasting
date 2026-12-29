"""Run the portable R32F mechanics and forecast graph on an explicit local site."""

from contextlib import contextmanager
import csv
from dataclasses import dataclass, fields
import hashlib
import json
from pathlib import Path
from pickle import UnpicklingError
from tempfile import TemporaryDirectory

import numpy as np

from .mechanics import MechanicalModel, WorldParameters
from .pipeline import _read_json, _sha256, _write_csv, _write_json
from .samples import History, build_window
from .spatial import Geometry
from .survey import load_survey

_SITE_FIELDS = {
    "schema_version", "synthetic", "reference_year", "graph_year",
    "profile", "geometry", "host", "mechanics",
}
_GRID_FIELDS = {field.name for field in fields(Geometry)} - {"station_xyz_m"}
_WORLD_FIELDS = {field.name for field in fields(WorldParameters)}
_HOST_FIELDS = {
    "host_modulus_pa", "host_shear_ratio", "base_anchor_m", "density_kg_m3",
    "gravity_m_s2", "horizontal_weights",
}
_STEPS = {"max_step_years", "probe_step_years", "probe_increment_years"}
_CONTRACT = "amhf-r32f-site-v2"


def _keys(data, expected, label):
    if not isinstance(data, dict):
        raise ValueError(f"{label}: expected an object")
    missing, extra = expected - data.keys(), data.keys() - expected
    if missing or extra:
        raise ValueError(f"{label}: missing {sorted(missing)}, unknown {sorted(extra)}")
    return data


def _number(value, label, *, positive=False):
    if type(value) in (int, float):
        try:
            number = float(value)
        except OverflowError:
            number = np.inf
        if np.isfinite(number) and (not positive or number > 0):
            return number
    qualifier = "positive finite" if positive else "finite"
    raise ValueError(f"{label}: expected a {qualifier} number")


def _world(data):
    parameters = dict(_keys(data, _WORLD_FIELDS, "scenario parameters"))
    shallow = parameters["shallow_times"]
    if not isinstance(shallow, list) or len(shallow) != 2:
        raise ValueError("shallow_times must provide the two ordered excavation dates")
    parameters["shallow_times"] = [_number(year, "shallow excavation year") for year in shallow]
    time_keys = {"deep_start", "deep_duration"}
    for key in _WORLD_FIELDS - {"law", "front", "backfill", "shallow_times"}:
        parameters[key] = _number(parameters[key], key, positive=key not in time_keys | {"cut_fraction"})
    if min(parameters["deep_start"], *parameters["shallow_times"]) < 0:
        raise ValueError("excavation dates cannot precede the in-situ reference state")
    if not isinstance(parameters["law"], str) or not isinstance(parameters["front"], str):
        raise ValueError("constitutive law and excavation front must be strings")
    return WorldParameters(**parameters)


@dataclass(frozen=True)
class _Site:
    source: dict
    reference: float
    graph_year: float
    graph_id: str
    x_offset: float
    geometry: dict
    host: dict
    steps: dict
    worlds: tuple
    weights: np.ndarray

    @classmethod
    def read(cls, path):
        data = _keys(_read_json(path), _SITE_FIELDS, "site")
        if type(data["schema_version"]) is not int or data["schema_version"] != 1:
            raise ValueError("site: expected schema_version 1")
        if type(data["synthetic"]) is not bool:
            raise ValueError("site: synthetic must be a boolean")
        geometry = dict(_keys(data["geometry"], _GRID_FIELDS, "geometry"))
        if type(geometry["nx"]) is not int or geometry["nx"] < 3:
            raise ValueError("geometry: the profile graph needs at least three columns")
        if type(geometry["ny"]) is not int or geometry["ny"] < 2:
            raise ValueError("geometry: ny must be an integer of at least two rows")
        for key in ("dx_m", "dy_m"):
            geometry[key] = _number(geometry[key], key, positive=True)
        host = _keys(data["host"], _HOST_FIELDS, "host")
        profile = _keys(data["profile"], {"x_at_distance_zero_m"}, "profile")
        offset = _number(profile["x_at_distance_zero_m"], "x_at_distance_zero_m")
        mechanics = _keys(data["mechanics"], _STEPS | {"scenarios"}, "mechanics")
        steps = {key: _number(mechanics[key], key, positive=True) for key in sorted(_STEPS)}
        reference = _number(data["reference_year"], "reference_year")
        graph_year = _number(data["graph_year"], "graph_year")
        if graph_year - reference < steps["probe_increment_years"]:
            raise ValueError("graph probe lookback precedes the in-situ reference state")
        scenarios = mechanics["scenarios"]
        if not isinstance(scenarios, list) or not scenarios:
            raise ValueError("site: at least one mechanical scenario is required")
        worlds, weights = [], []
        for record in scenarios:
            _keys(record, {"parameters", "weight"}, "scenario")
            worlds.append(_world(record["parameters"]))
            weights.append(_number(record["weight"], "scenario weight", positive=True))
        weights = np.array(weights, dtype=float)
        weights /= weights.max()
        if np.any(weights == 0):
            raise ValueError("scenario weight range cannot be represented")
        canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return cls(data, reference, graph_year, hashlib.sha256(canonical.encode()).hexdigest(),
                   offset, geometry, host, steps, tuple(worlds), weights / weights.sum())

    def model(self, survey):
        x = self.x_offset + np.asarray(survey.distance_m)
        centre_y = (self.geometry["ny"] // 2) * self.geometry["dy_m"]
        xyz = np.column_stack((x, np.full_like(x, centre_y), np.zeros_like(x)))
        return MechanicalModel(Geometry(**self.geometry, station_xyz_m=xyz), **self.host)

    def profiles(self, model, years):
        results = [
            model.simulate(world, years - self.reference, max_step_years=self.steps["max_step_years"])
            for world in self.worlds
        ]
        mean = np.average([result.profiles_mm for result in results], weights=self.weights, axis=0)
        return mean, [result.diagnostics for result in results]

    def probes(self, model, year):
        elapsed = year - self.reference
        return [model.simulate(world, [elapsed], probe_times=[elapsed], **self.steps).probes[elapsed]
                for world in self.worlds]

    def stiffness(self, model):
        probes = self.probes(model, self.graph_year)
        return np.average([probe.surface_stiffness for probe in probes], weights=self.weights, axis=0)


def _check_output(output):
    output = Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("output must be a new or empty directory")
    return output


@contextmanager
def _new_output(output):
    """Publish a complete result after every calculation and file write succeeds."""
    output = _check_output(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".amhf-", dir=output.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        yield stage
        if output.exists():
            output.rmdir()  # Never replace an unrelated file or a non-empty directory.
        stage.rename(output)


def _history(survey, sample_id):
    return History.read({
        "sample_id": sample_id,
        "epoch_offset_years": 0.0,
        "available_years": survey.years,
        "observations_mm": survey.observations_mm,
        "half_width_mm": survey.half_width_mm,
    }, np.asarray(survey.years), len(survey.markers))


def _window(survey, history, model, profile, horizon, *, target=None):
    past = profile[:3]
    increment = profile[3] - past[-1]
    return build_window(
        history, past, increment, (*np.diff(survey.years), horizon),
        model.geometry.station_xyz_m[:, 0], model.survey_xyz_m[:, 0], model.survey_weights,
        target_mm=target,
    )


def _require_origin(site, origin):
    if site.graph_year > origin:
        raise ValueError("mechanical graph epoch cannot be later than a forecast origin")


def _checkpoint_digest(digest):
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdefABCDEF" for c in digest):
        raise ValueError("a checkpoint requires its 64-digit SHA-256")
    return digest.lower()


def _weights_available_through(metadata):
    required = {
        "development_available_through", "source_checkpoint_sha256",
        "parent_weights_available_through", "weights_available_through",
    }
    if (not isinstance(metadata, dict) or metadata.get("site_contract") != _CONTRACT
            or metadata.get("mode") != "joint" or not required <= metadata.keys()):
        raise ValueError("checkpoint has unknown training ancestry; fit from explicit windows without it")
    local = _number(metadata["development_available_through"], "checkpoint local availability")
    parent = metadata["parent_weights_available_through"]
    digest = metadata["source_checkpoint_sha256"]
    if (digest is None) != (parent is None):
        raise ValueError("checkpoint ancestry requires both the parent SHA-256 and its availability")
    expected = local
    if digest is not None:
        _checkpoint_digest(digest)
        expected = max(local, _number(parent, "parent checkpoint availability"))
    effective = _number(metadata["weights_available_through"], "checkpoint weights availability")
    if effective != expected:
        raise ValueError("checkpoint weights availability disagrees with its training ancestry")
    return effective


def _parent_availability(path, digest):
    from .training import CHECKPOINT_FORMAT, _read_weights

    if path is None:
        if digest is not None:
            raise ValueError("a checkpoint SHA-256 requires the corresponding checkpoint file")
        return None
    digest = _checkpoint_digest(digest)
    try:
        saved = _read_weights(path, digest)
    except (RuntimeError, EOFError, UnpicklingError) as error:
        raise ValueError(f"incompatible R32F checkpoint: {error}") from error
    if not isinstance(saved, dict) or saved.get("format") != CHECKPOINT_FORMAT:
        raise ValueError("unrecognized R32F inference checkpoint")
    return _weights_available_through(saved.get("metadata"))


def _checkpoint(path, digest, site, stiffness, xyz, origin):
    from .graph import SURVEY_CHANNELS
    from .training import load
    import torch

    digest = _checkpoint_digest(digest)
    try:
        trained = load(path, expected_sha256=digest)
    except (KeyError, TypeError, AttributeError, RuntimeError, EOFError, UnpicklingError) as error:
        raise ValueError(f"incompatible R32F checkpoint: {error}") from error
    metadata = trained.metadata
    available = _weights_available_through(metadata)
    if metadata.get("site_sha256") != site.graph_id:
        raise ValueError("checkpoint was not fitted for this explicit site; fit the site first")
    if available > origin:
        raise ValueError("checkpoint includes outcomes unavailable at this forecast origin")
    for tensor, shape, label in (
        (trained.head, (9 + SURVEY_CHANNELS + 1, 2), "head"),
        (trained.location, (SURVEY_CHANNELS,), "normalization centre"),
        (trained.scale, (SURVEY_CHANNELS,), "normalization scale"),
    ):
        if tensor.shape != shape or tensor.dtype != torch.float64 or not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"checkpoint has incompatible {label}")
    if not bool((trained.scale > 0).all()) or not all(
        bool(torch.isfinite(value).all()) for value in trained.model.state_dict().values()
    ):
        raise ValueError("checkpoint has invalid scales or model weights")
    for stored, current, label in (
        (trained.survey_stiffness, stiffness, "stiffness in N/m"),
        (trained.survey_xyz_m, xyz, "node coordinates in m"),
    ):
        if stored.shape != current.shape or not np.allclose(stored, current, rtol=1e-10, atol=1e-10):
            raise ValueError(f"checkpoint disagrees with computed graph {label}")
    # Reuse the current mechanical inputs rather than the serialized matrix.
    trained.survey_stiffness = stiffness
    trained.survey_xyz_m = xyz
    return trained


def run_full(output, *, survey, site, horizons, checkpoint, checkpoint_sha256):
    """Forecast at requested horizons (years after the third survey) from a pinned local model."""
    _check_output(output)
    config = _Site.read(site)
    record = load_survey(survey)
    origin = float(record.years[-1])
    _require_origin(config, origin)
    horizons = np.asarray(horizons, dtype=float)
    if (horizons.ndim != 1 or not horizons.size or not np.isfinite(horizons).all()
            or np.any(horizons <= 0) or np.any(np.diff(horizons) <= 0)):
        raise ValueError("positive finite horizons must be in strictly increasing order")
    model = config.model(record)
    trained = _checkpoint(checkpoint, checkpoint_sha256, config, config.stiffness(model),
                          model.survey_xyz_m, origin)
    history = _history(record, "forecast")
    rows = []
    diagnostics = []
    for horizon in horizons:
        # Additional requested horizons must not introduce solver step boundaries.
        profile, mechanical = config.profiles(model, np.r_[record.years, origin + horizon])
        diagnostics.append({"years": float(horizon), "scenarios": mechanical})
        window, rate = _window(record, history, model, profile, horizon)
        components = trained.predict_components(window)
        columns = {
            "rate_mm": rate,
            "mechanical_mm": profile[3] - profile[2],
            **{name: components[name] for name in ("baseline_mm", "common_mm", "spatial_mm", "forecast_mm")},
        }
        if not all(values.shape == rate.shape and np.isfinite(values).all() for values in columns.values()):
            raise ValueError("forecast must give finite values at every marker")
        for i, marker in enumerate(record.markers):
            row = {"marker": marker, "distance_m": float(record.distance_m[i]), "years": float(horizon)}
            row.update({name: float(values[i]) for name, values in columns.items()})
            if record.xy_m is not None:
                row["x_m"], row["y_m"] = map(float, record.xy_m[i])
            rows.append(row)
    summary = {
        "mode": "full", "schema_version": 1, "synthetic": config.source["synthetic"],
        "station_count": len(record.markers), "origin_year": origin, "horizons_years": horizons.tolist(),
        "graph_epoch_year": config.graph_year, "scenario_count": len(config.worlds),
        "units": "mm_down_positive", "site_sha256": config.graph_id, "survey_sha256": _sha256(Path(survey)),
        "checkpoint_sha256": checkpoint_sha256.lower(),
        "weights_available_through": trained.metadata["weights_available_through"],
    }
    with _new_output(output) as stage:
        _write_csv(stage / "forecast.csv", rows)
        _write_json(stage / "mechanical_diagnostics.json", diagnostics)
        _write_json(stage / "summary.json", summary)
    return summary


def _targets(path, survey):
    """Read absolute fourth-survey ordinates and align their increments by marker."""
    target = np.full(len(survey.markers), np.nan)
    positions = {marker: i for i, marker in enumerate(survey.markers)}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != ["marker", "observed_mm"]:
            raise ValueError("fourth survey CSV requires marker,observed_mm (absolute downward settlement)")
        for row in reader:
            marker = row["marker"]
            index = positions.get(marker)
            if None in row or index is None or np.isfinite(target[index]) or row["observed_mm"] is None:
                raise ValueError("invalid, duplicate or unrecognized marker in fourth survey")
            value = float(row["observed_mm"])
            if not np.isfinite(value):
                raise ValueError("fourth survey observations must be finite")
            increment = value - float(survey.observations_mm[-1, index])
            if not np.isfinite(increment):
                raise ValueError("fourth survey increment must be finite")
            target[index] = increment
    if not np.isfinite(target).any():
        raise ValueError("a training window needs at least one fourth-survey observation")
    return target


def fit_full(output, *, site, development, checkpoint=None, checkpoint_sha256=None):
    """Fit R32F on explicit same-site development windows and save its inference checkpoint."""
    from .graph import PhysicsPacket
    from .training import fit

    _check_output(output)
    config = _Site.read(site)
    parent_available = _parent_availability(checkpoint, checkpoint_sha256)
    manifest = Path(development)
    settings = _keys(_read_json(manifest),
                     {"schema_version", "seed", "training", "windows"}, "development")
    if type(settings["schema_version"]) is not int or settings["schema_version"] != 1:
        raise ValueError("development: expected schema_version 1")
    seed = settings["seed"]
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("development seed must be an integer from 0 to 2**32-1")
    counts = _keys(settings["training"], {"pretrain_steps", "head_steps", "joint_steps", "batch_size"},
                   "training")
    if any(type(value) is not int or value < int(key != "pretrain_steps") for key, value in counts.items()):
        raise ValueError("training requires integer counts and positive head, joint and batch sizes")
    records = settings["windows"]
    if not isinstance(records, list) or not records:
        raise ValueError("development: at least one explicit training window is required")
    windows, weights, provenance = [], [], []
    ids = set()
    for item in records:
        _keys(item, {"id", "survey", "outcomes", "target_year", "available_year", "weight"}, "training window")
        survey_path = manifest.parent / item["survey"]
        target_path = manifest.parent / item["outcomes"]
        survey = load_survey(survey_path)
        _require_origin(config, survey.years[-1])
        target_year = _number(item["target_year"], "target_year")
        available = _number(item["available_year"], "available_year")
        if not survey.years[-1] < target_year <= available:
            raise ValueError("the fourth survey must follow the forecast origin and precede its availability")
        history = _history(survey, item["id"])
        if item["id"] in ids:
            raise ValueError("duplicate training window id")
        ids.add(item["id"])
        model = config.model(survey)
        profile, _ = config.profiles(model, np.r_[survey.years, target_year])
        window, _ = _window(survey, history, model, profile, target_year - survey.years[-1],
                            target=_targets(target_path, survey))
        windows.append(window)
        weights.append(_number(item["weight"], "training window weight", positive=True))
        provenance.append({"id": item["id"], "target_year": target_year, "available_year": available,
                           "survey_sha256": _sha256(survey_path), "outcomes_sha256": _sha256(target_path)})
    probes = config.probes(model, config.graph_year)
    stiffness = np.average([probe.surface_stiffness for probe in probes], weights=config.weights, axis=0)
    trained = fit(stiffness, model.survey_xyz_m, windows, [
        PhysicsPacket(**probe.physics_kwargs()) for probe in probes
    ], mode="joint", seed=seed, survey_weights=weights, checkpoint=checkpoint,
        checkpoint_sha256=None if checkpoint is None else _checkpoint_digest(checkpoint_sha256), **counts)
    local_available = max(item["available_year"] for item in provenance)
    trained.metadata.update({
        "site_contract": _CONTRACT, "site_sha256": config.graph_id,
        "development_available_through": local_available,
        "parent_weights_available_through": parent_available,
        "weights_available_through": local_available if parent_available is None
        else max(local_available, parent_available),
    })
    summary = {
        "mode": "full_fit", "schema_version": 1, "synthetic": config.source["synthetic"],
        "training_window_count": len(windows), "graph_epoch_year": config.graph_year,
        "mechanical_packet_count": len(probes), "site_sha256": config.graph_id,
        "development_sha256": _sha256(manifest), "windows": provenance, "training": trained.metadata,
        "validation_scope": "training_only",
    }
    with _new_output(output) as stage:
        summary["checkpoint_sha256"] = trained.save(stage / "checkpoint.pt")
        _write_csv(stage / "training.csv", trained.history)
        _write_json(stage / "summary.json", summary)
    return summary
