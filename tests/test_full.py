import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from amhf.full import fit_full, run_full
from amhf.training import load


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture(scope="module")
def trained_site(tmp_path_factory):
    workspace = tmp_path_factory.mktemp("site-full")
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        summary = fit_full(
            workspace / "model", site=EXAMPLES / "site.json", development=EXAMPLES / "fit.json",
        )
        yield workspace, summary
    finally:
        torch.set_num_threads(previous_threads)


def test_full_example_trains_and_forecasts(trained_site):
    workspace, fit = trained_site
    model_dir = workspace / "model"
    assert fit["training_window_count"] == 1
    assert fit["mechanical_packet_count"] == 2
    assert fit["training"]["initialization"] == "mechanics_pretrained"
    assert fit["training"]["network_changed_parameters"] > 0
    assert fit["training"]["weights_available_through"] == 2012.0
    assert fit["training"]["source_checkpoint_sha256"] is None
    assert fit["validation_scope"] == "training_only"
    with (model_dir / "training.csv").open(newline="", encoding="utf-8") as stream:
        training = list(csv.DictReader(stream))
    assert [row["phase"] for row in training] == ["pretrain", "head", "joint"]
    assert float(training[-1]["physics_weight"]) > 0

    out = workspace / "forecast"
    summary = run_full(
        out, site=EXAMPLES / "site.json", survey=EXAMPLES / "site-line.csv",
        horizons=[3, 6], checkpoint=model_dir / "checkpoint.pt",
        checkpoint_sha256=fit["checkpoint_sha256"],
    )
    assert summary["station_count"] == 5
    assert summary["synthetic"] is True
    assert summary["origin_year"] == 2015
    assert summary["checkpoint_sha256"] == fit["checkpoint_sha256"]
    with (out / "forecast.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        assert tuple(reader.fieldnames) == (
            "marker", "distance_m", "years", "rate_mm", "mechanical_mm", "baseline_mm",
            "common_mm", "spatial_mm", "forecast_mm", "x_m", "y_m",
        )
        rows = list(reader)
    assert len(rows) == 10
    for years in (3, 6):
        group = [row for row in rows if float(row["years"]) == years]
        assert [row["marker"] for row in group] == ["D01", "D02", "D03", "D04", "D05"]
        assert group[-1]["x_m"] == "650250.0"
        common = np.array([float(row["common_mm"]) for row in group])
        shape = np.array([float(row["spatial_mm"]) for row in group])
        assert np.ptp(common) == 0
        assert np.abs(shape.sum()) < 1e-10
        assert any(abs(float(row["mechanical_mm"])) > 1e-6 for row in group)
        for row in group:
            assert float(row["forecast_mm"]) == pytest.approx(
                sum(float(row[key]) for key in ("baseline_mm", "common_mm", "spatial_mm")), abs=1e-9,
            )


def test_full_refuses_incompatible_or_late_checkpoint(trained_site, tmp_path):
    workspace, fit = trained_site
    inputs = {
        "site": EXAMPLES / "site.json", "survey": EXAMPLES / "site-line.csv",
        "horizons": [3], "checkpoint": workspace / "model" / "checkpoint.pt",
        "checkpoint_sha256": fit["checkpoint_sha256"],
    }
    out = tmp_path / "must-not-publish"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        run_full(out, **dict(inputs, checkpoint_sha256="0" * 64))
    with pytest.raises(ValueError, match="outcomes unavailable"):
        run_full(out, **dict(inputs, survey=EXAMPLES / "site-training-line.csv"))

    site = json.loads(inputs["site"].read_text(encoding="utf-8"))
    site["host"]["host_modulus_pa"] *= 1.1
    edited = tmp_path / "different-site.json"
    edited.write_text(json.dumps(site), encoding="utf-8")
    with pytest.raises(ValueError, match="not fitted for this explicit site"):
        run_full(out, **dict(inputs, site=edited))
    assert not out.exists()


def test_refit_inherits_entire_checkpoint_cutoff(trained_site, tmp_path):
    workspace, trained = trained_site
    parent = load(workspace / "model" / "checkpoint.pt", expected_sha256=trained["checkpoint_sha256"])
    parent.metadata.update({
        "development_available_through": 2018.0,
        "source_checkpoint_sha256": "a" * 64,
        "parent_weights_available_through": 2020.0,
        "weights_available_through": 2020.0,
    })
    source = tmp_path / "later-ancestor.pt"
    digest = parent.save(source)

    refitted = tmp_path / "refitted-model"
    fit = fit_full(
        refitted, site=EXAMPLES / "site.json", development=EXAMPLES / "fit.json",
        checkpoint=source, checkpoint_sha256=digest.upper(),
    )
    assert fit["training"]["development_available_through"] == 2012.0
    assert fit["training"]["parent_weights_available_through"] == 2020.0
    assert fit["training"]["weights_available_through"] == 2020.0
    assert fit["training"]["source_checkpoint_sha256"] == digest
    out = tmp_path / "forecast-too-early"
    with pytest.raises(ValueError, match="outcomes unavailable"):
        run_full(out, site=EXAMPLES / "site.json", survey=EXAMPLES / "site-line.csv",
                 horizons=[6], checkpoint=refitted / "checkpoint.pt",
                 checkpoint_sha256=fit["checkpoint_sha256"])
    assert not out.exists()


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"site_contract": "amhf-r32f-site-v1"}, "unknown training ancestry"),
        ({"parent_weights_available_through": 2020.0}, "requires both the parent"),
        ({"weights_available_through": 2010.0}, "disagrees with its training ancestry"),
    ],
)
def test_refit_rejects_unknown_or_inconsistent_ancestry(trained_site, tmp_path, changes, message):
    workspace, trained = trained_site
    source = load(workspace / "model" / "checkpoint.pt", expected_sha256=trained["checkpoint_sha256"])
    source.metadata.update(changes)
    checkpoint = tmp_path / "bad-lineage.pt"
    digest = source.save(checkpoint)
    out = tmp_path / "bad-refit"
    with pytest.raises(ValueError, match=message):
        fit_full(out, site=EXAMPLES / "site.json", development=EXAMPLES / "fit.json",
                 checkpoint=checkpoint, checkpoint_sha256=digest)
    assert not out.exists()


def test_one_horizon_is_independent_of_other_requested_outputs(trained_site, tmp_path):
    workspace, fit = trained_site
    outputs = []
    for i, horizons in enumerate(([6], [2.7, 6])):
        out = tmp_path / f"forecast-{i}"
        run_full(out, site=EXAMPLES / "site.json", survey=EXAMPLES / "site-line.csv",
                 horizons=horizons, checkpoint=workspace / "model" / "checkpoint.pt",
                 checkpoint_sha256=fit["checkpoint_sha256"])
        with (out / "forecast.csv").open(newline="", encoding="utf-8") as stream:
            outputs.append([row for row in csv.DictReader(stream) if float(row["years"]) == 6])
    assert len(outputs[0]) == 5
    assert outputs[0] == outputs[1]


@pytest.mark.parametrize(
    ("section", "key", "value", "message"),
    [
        ("geometry", "ny", None, "ny must be an integer"),
        ("geometry", "ny", 1, "ny must be an integer"),
        ("scenario", "deep_start", -1, "cannot precede the in-situ reference"),
        ("scenario", "cut_fraction", 1.1, "cut_fraction must lie between zero and one"),
        ("scenario", "deep_tau_years", 0, "deep_tau_years: expected a positive"),
        ("scenario", "shallow_times", [3, 1], "the two ordered excavation dates"),
    ],
)
def test_geometry_and_scenarios_fail_at_input_validation(tmp_path, section, key, value, message):
    site = json.loads((EXAMPLES / "site.json").read_text(encoding="utf-8"))
    fields = site["geometry"] if section == "geometry" else site["mechanics"]["scenarios"][0]["parameters"]
    fields[key] = value
    path = tmp_path / "invalid-site.json"
    path.write_text(json.dumps(site), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        fit_full(tmp_path / "invalid-output", site=path, development=EXAMPLES / "fit.json")
