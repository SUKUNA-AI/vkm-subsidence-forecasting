import csv
import hashlib
import json

import numpy as np
import pytest

from amhf import pipeline
from amhf.baseline import reference
from amhf.samples import History, Outcomes


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_baseline_rate_fallback_and_spatial_projection():
    positions = np.array([0.0, 0.1, 0.7, 1.0])
    recent = np.array([3.0, 4.0, 2.0, 1.0])
    np.testing.assert_array_equal(reference(recent - 1, recent, 3, 9, 6, positions), 6 * recent)

    decaying = reference(2 * recent, recent, 3, 9, 6, positions)
    assert 0 < decaying.mean() < 6 * recent.mean()
    assert np.ptp(decaying) > 0
    uniform = reference(np.full(4, 5.0), np.full(4, 2.0), 3, 9, 6, positions)
    np.testing.assert_allclose(uniform, uniform[0])


def test_history_rejects_targets_and_late_values():
    years = np.array([0.0, 3.0, 12.0])
    record = {
        "sample_id": "TEST-01", "epoch_offset_years": 0.0,
        "available_years": years.tolist(), "observations_mm": [[0.0, 0.0]] * 3,
        "half_width_mm": [[0.05, 0.05]] * 3,
    }
    with pytest.raises(ValueError, match="past-profile fields"):
        History.read(dict(record, increments_mm=[[1.0, 2.0]]), years, 2)
    with pytest.raises(ValueError, match="available by the forecast origin"):
        History.read(dict(record, available_years=[0.0, 3.0, 12.1]), years, 2)


@pytest.mark.parametrize("profiles, shape_rmse", [
    ([[1.0, 1.0], [-1.0, -1.0]], 0.0),
    ([[1.0, -1.0], [-1.0, -1.0]], np.sqrt(0.5)),
])
def test_shape_metric_centers_each_profile(tmp_path, profiles, shape_rmse):
    stations = 2
    horizons = np.array([3.0, 6.0])
    frozen = tmp_path / "predictions_frozen.csv"
    outcomes = {
        sample_id: Outcomes(sample_id, horizons, np.zeros((len(horizons), stations)))
        for sample_id in ("TEST-A", "TEST-B")
    }
    pipeline._write_csv(frozen, [
        {
            "sample_id": sample_id, "horizon_id": f"H{horizon_id}", "years": horizon,
            "marker": f"R{marker_id:02d}", "distance_m": float(marker_id),
            **{f"{method}_mm": error for method in pipeline._METHODS},
        }
        for sample_id, profile in zip(outcomes, profiles)
        for horizon_id, horizon in enumerate(horizons, start=1)
        for marker_id, error in enumerate(profile, start=1)
    ])
    _, metrics = pipeline._score(frozen, outcomes, horizons, stations)
    for metric in metrics:
        assert metric["rmse_mm"] == pytest.approx(1.0)
        if metric["marker"] == "ALL":
            assert metric["shape_sd_mm"] == pytest.approx(shape_rmse)
        else:
            assert metric["shape_sd_mm"] is None


def test_synthetic_forecasts_unchanged_when_separate_truth_changes(tmp_path, monkeypatch):
    import torch

    initial = tmp_path / "initial"
    replay = tmp_path / "replay"
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        original_generator = pipeline.synthetic_outcomes

        def verify_before_generating(model, split, *args):
            if split == "test":
                assert (initial / "freeze.json").is_file()
                assert (initial / "network.pt").is_file()
            return original_generator(model, split, *args)

        monkeypatch.setattr(pipeline, "synthetic_outcomes", verify_before_generating)
        summary = pipeline.run(initial)
        assert set(summary["development_ids"]).isdisjoint(summary["test_ids"])
        assert summary["physics_packet_count"] > 0
        assert summary["horizons_years"] == [3.0, 6.0]
        metadata = _json(initial / "training_metadata.json")
        assert metadata["network"]["network_changed_parameters"] > 0
        with (initial / "training_network.csv").open(newline="", encoding="utf-8") as stream:
            log = list(csv.DictReader(stream))
        assert {record["phase"] for record in log} == {"pretrain", "head", "joint"}
        assert any(float(record["mechanical_loss"]) > 0 for record in log if record["phase"] == "joint")
        for name, digest in _json(initial / "freeze.json").items():
            assert hashlib.sha256((initial / name).read_bytes()).hexdigest() == digest

        modified = tmp_path / "altered_truth.json"
        truth = _json(initial / "test_truth.json")
        for sample in truth["samples"]:
            sample["increments_mm"] = (np.array(sample["increments_mm"]) + 100.0).tolist()
        modified.write_text(json.dumps(truth), encoding="utf-8")
        original_read = pipeline._read_json

        def verify_before_reading(path):
            if path == modified:
                assert (replay / "freeze.json").is_file()
                assert (replay / "network.pt").is_file()
            return original_read(path)

        monkeypatch.setattr(pipeline, "_read_json", verify_before_reading)
        replay_summary = pipeline.run(
            replay, config=initial / "config.json", development=initial / "development.json",
            test_history=initial / "test_history.json", test_truth=modified,
        )
    finally:
        torch.set_num_threads(threads)
    assert (initial / "predictions_frozen.csv").read_bytes() == (replay / "predictions_frozen.csv").read_bytes()
    assert summary["test_truth_sha256"] != replay_summary["test_truth_sha256"]
    np.testing.assert_allclose(
        [after["bias_mm"] - before["bias_mm"] for before, after in zip(summary["metrics"], replay_summary["metrics"])],
        -100.0,
    )
    with (initial / "metrics.csv").open(newline="", encoding="utf-8") as stream:
        metrics = list(csv.DictReader(stream))
    assert len(metrics) == 2 * 6 * (summary["station_count"] + 1)
    demo = _json(initial / "demo.json")
    assert all(
        len(horizon["rows"]) == len(summary["test_ids"]) * summary["station_count"]
        for horizon in demo["horizons"]
    )
