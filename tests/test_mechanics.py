from dataclasses import replace

import numpy as np
import pytest

from amhf.mechanics import MechanicalModel, WorldParameters, _norton_stress, synthetic_geometry


@pytest.fixture(scope="module")
def model():
    return MechanicalModel(synthetic_geometry(6, 3))


def test_geometry_and_energy_minimizing_lift(model):
    g = model.geometry
    assert np.all(g.floor_depth_m[0] - g.thickness_m[0] > g.floor_depth_m[1])
    field = 1.0 + g.xy_m[:, 0] * 2.0 - 0.75 * g.xy_m[:, 1]
    expected = 1.0 + g.station_xyz_m[:, 0] * 2.0 - 0.75 * g.station_xyz_m[:, 1]
    np.testing.assert_allclose(g.observation_weights @ field, expected)
    np.testing.assert_allclose(model.B @ model.T, np.eye(2 * model.n), atol=1e-12)
    # Any common translation of a seam pair leaves both closures unchanged.
    q = np.random.default_rng(108).normal(size=(3, model.n))
    variation = q[[0, 0, 1, 1, 2]].ravel()
    np.testing.assert_allclose(variation @ model.R @ model.T, 0, atol=1e-4)
    assert np.any(np.abs(model.H[:model.n, model.n:]) > 1e4)


def test_excavation_events_and_probe_semantics(model):
    times = (0.0, 1.49, 1.5, 3.0, 8.99, 9.0, 10.0, 13.0, 22.0, 28.0)
    world = WorldParameters(law="norton", backfill=True)
    run = model.simulate(world, times, probe_times=(13.0, 22.0))
    n = model.n
    np.testing.assert_array_equal(run.fractions[:2], 0)
    assert np.all(run.fractions[2, n:] > 0)
    np.testing.assert_array_equal(run.fractions[:5, :n], 0)
    assert np.count_nonzero(run.fractions[5, :n]) == model.geometry.ny
    assert np.all(run.fractions[-1, :n] > 0)
    assert np.all(run.closure_m[2, n:] > 0)
    assert np.any(run.memory_m[3, n:] != 0)
    assert np.any(run.memory_m[-1, :n] != 0)
    assert np.any(run.compaction_m[-1] > 0)
    assert np.all(np.diff(run.compaction_m, axis=0) >= 0)
    np.testing.assert_allclose(run.profiles_mm, 1000 * run.surface_m @ model.geometry.observation_weights.T)

    probe = run.probes[22.0]
    assert np.linalg.eigvalsh(probe.stiffness).min() > 0
    assert np.linalg.eigvalsh(probe.surface_stiffness).min() > 0
    n_line = model.geometry.nx
    np.testing.assert_array_equal(probe.norton[:n_line], True)
    np.testing.assert_array_equal(probe.active[:n_line], False)
    np.testing.assert_array_equal(probe.active[n_line:], True)
    assert probe.stiffness.shape == (2 * n_line, 2 * n_line)
    assert probe.surface_stiffness.shape == (n_line, n_line)
    assert np.linalg.norm(probe.rhs_n) > 0
    assert probe.physics_kwargs()["increment_duration_s"] == 0.25 * 365.2425 * 86400
    for metric in ("condensed_balance", "full_balance", "energy_balance", "energy_ledger"):
        assert run.diagnostics[metric] < 1e-7
    assert run.diagnostics["dissipation_j"] > 0


def test_material_stage_and_backfill_affect_trajectories(model):
    times = (3.0, 9.0, 16.0, 22.0, 28.0)
    soft = WorldParameters(backfill=False)
    no_fill = model.simulate(soft, times)
    filled = model.simulate(replace(soft, backfill=True), times)
    stiff = model.simulate(replace(soft, law="stiff"), times)
    norton = model.simulate(replace(soft, law="norton"), times)
    reverse = model.simulate(replace(soft, front="reverse"), times)
    np.testing.assert_array_equal(no_fill.compaction_m, 0)
    assert filled.profiles_mm[-1].mean() < no_fill.profiles_mm[-1].mean()
    assert stiff.profiles_mm[-1].mean() < no_fill.profiles_mm[-1].mean()
    assert not np.allclose(norton.profiles_mm[-1], stiff.profiles_mm[-1])
    assert not np.allclose(reverse.profiles_mm[1], no_fill.profiles_mm[1])


def test_signed_norton_implicit_law():
    trial = np.array([-120.0, -5.0, 0.0, 5.0, 120.0])
    coefficient = np.repeat(0.000018, len(trial))
    stress = _norton_stress(trial, coefficient)
    np.testing.assert_allclose(stress + coefficient * stress**5, trial, rtol=2e-13, atol=1e-14)
    np.testing.assert_array_equal(stress, -stress[::-1])
    assert np.all(np.abs(stress) <= np.abs(trial))


def test_temporal_refinement_preserves_station_increments(model):
    world = WorldParameters(law="norton")
    times = (13.0, 22.0, 28.0)
    runs = [model.simulate(world, times, max_step_years=h) for h in (0.25, 0.125, 0.0625)]
    increments = [np.diff(run.profiles_mm, axis=0) for run in runs]
    coarse_error = np.max(np.abs(increments[1] - increments[0]))
    fine_error = np.max(np.abs(increments[2] - increments[1]))
    assert fine_error < coarse_error
    assert fine_error < 0.05


def test_invalid_geometry_and_missing_excavation_history_fail(model):
    bad_depths = model.geometry.floor_depth_m[::-1]
    with pytest.raises(ValueError, match="depth order"):
        replace(model.geometry, floor_depth_m=bad_depths)
    with pytest.raises(ValueError, match="skip active excavation history"):
        model.simulate(WorldParameters(), (5.0, 8.0), start_year=2.0)
