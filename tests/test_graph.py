"""Small CPU witnesses for the signed graph, physical loss and checkpoint replay."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from amhf.graph import MechanicalProbe, PhysicsPacket, SurveyGraph, SurveyWindow, new_model
from amhf.training import fit, load


@pytest.fixture(scope="module")
def problem():
    position = np.linspace(0.0, 1.0, 8)
    coordinates = np.column_stack((400 * position, np.zeros(8), np.zeros(8)))
    difference = np.diff(np.eye(8), axis=0)
    stiffness = 2.5e7 * (np.diag(1.0 + position) + difference.T @ difference)
    displacement = 0.008 * np.sin(np.pi * position)
    increment = 0.002 * np.sin(np.pi * position)
    physical = PhysicsPacket(
        stiffness, coordinates, position > 0.3, np.full(8, 24.0), displacement / 2,
        displacement / 3, 1e5 * position, 0.001 * position, stiffness @ displacement,
        increment, stiffness @ increment, duration_s=3944619.375, increment_duration_s=7889238.75,
    )
    features = np.column_stack([np.cos(i * np.pi * position) for i in range(1, 10)])
    windows = []
    for step in (1, 2, 3):
        signals = np.stack((increment * step / 7, increment * step / 4))
        baseline = 3 + step * position
        windows.append(SurveyWindow(
            signals, np.eye(8), features + step / 10, baseline, np.array([4.0, 3.0]),
            baseline + 0.5 + 0.2 * np.sin(position * 4 + step),
        ))
    return stiffness, coordinates, windows, physical


def test_signed_r32f_graph_preserves_parameter_layout_and_batch_shape(problem):
    stiffness, coordinates, windows, physical = problem
    model = new_model(19)
    assert len(model.state_dict()) == 194
    assert sum(parameter.numel() for parameter in model.parameters()) == 60722
    surface = SurveyGraph(model, stiffness, coordinates)
    pair = surface.prepare(windows[0])
    with torch.no_grad():
        batched = surface.forward(model, [pair, surface.prepare(windows[1])])
        single = surface.forward(model, [pair])
        silent = surface.forward(model, [surface.prepare(replace(windows[0], signals_m=np.zeros((2, 8))))])
        losses = MechanicalProbe(model, physical).losses(model)
    assert batched.shape == (2, 8, 100)
    assert batched.dtype == torch.float64 and batched.isfinite().all() and batched.abs().max() > 0
    torch.testing.assert_close(batched[:1], single, atol=1e-8, rtol=1e-8)
    assert torch.count_nonzero(silent) == 0
    assert losses.shape == (2,) and losses.isfinite().all() and (losses >= 0).all()


def test_joint_training_reaches_both_paths_and_replays(tmp_path, problem):
    stiffness, coordinates, windows, physical = problem
    result = fit(stiffness, coordinates, windows[:2], [physical], seed=19,
                 pretrain_steps=1, head_steps=2, joint_steps=2, batch_size=2)
    assert [entry["phase"] for entry in result.history] == ["pretrain", "head", "head", "joint", "joint"]
    assert result.metadata["initialization"] == "mechanics_pretrained"
    for name in ("survey_gradient_norm", "mechanical_gradient_norm", "node_decoder_changed_parameters",
                 "bistride_processor_changed_parameters"):
        assert result.metadata[name] > 0
    forecast_input = replace(windows[2], target_mm=None)
    forecast = result.predict_components(forecast_input)
    assert np.isclose(forecast["spatial_mm"].mean(), 0)
    assert np.linalg.norm(forecast["correction_mm"]) > 0
    np.testing.assert_allclose(forecast["forecast_mm"], forecast["baseline_mm"] + forecast["correction_mm"])
    np.testing.assert_array_equal(result.predict(windows[2]), forecast["forecast_mm"])
    checkpoint = tmp_path / "fit.pt"
    digest = result.save(checkpoint)
    reloaded = load(checkpoint, expected_sha256=digest)
    np.testing.assert_array_equal(reloaded.predict(forecast_input), forecast["forecast_mm"])
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load(checkpoint, expected_sha256="0" * 64)
    trusted = fit(stiffness, coordinates, windows[:2], [physical], checkpoint=checkpoint,
                  checkpoint_sha256=digest, seed=19, head_steps=1, joint_steps=1, batch_size=2)
    assert trusted.metadata["initialization"] == "trusted_checkpoint"
    assert trusted.history[0]["phase"] == "head"


def test_fields_control_and_absent_development_truth(problem):
    stiffness, coordinates, windows, _ = problem
    result = fit(stiffness, coordinates, windows[:2], [], mode="fields", seed=19,
                 head_steps=1, joint_steps=1, batch_size=2)
    assert result.metadata["network_changed_parameters"] == 0
    changed = replace(windows[2], signals_m=2 * windows[2].signals_m)
    np.testing.assert_array_equal(result.predict(changed), result.predict(windows[2]))
    with pytest.raises(ValueError, match="target_mm"):
        fit(stiffness, coordinates, [replace(windows[0], target_mm=None)], [], mode="fields")
