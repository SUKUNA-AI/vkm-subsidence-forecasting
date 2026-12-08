from dataclasses import replace

import numpy as np
import pytest
from scipy import sparse

from scripts.amhf_p12 import hp_directions as hp
from scripts.amhf_p12.native_bank import NativeKinematics
from vkm_world.representations.world0.solver_capability import classify


class FixtureFactor:
    def __init__(self, matrix):
        self.matrix = matrix.toarray()

    def solve(self, rhs):
        return np.linalg.solve(self.matrix, rhs)


def _system():
    diagonal = np.geomspace(1., 20., 12)
    matrix = sparse.diags([-.3, diagonal, -.3], [-1, 0, 1], shape=(len(diagonal), len(diagonal)), format="csr")
    return matrix, FixtureFactor(matrix), classify(matrix)


def test_physical_effort_respects_mask_signed_trace_and_geometry():
    coordinates = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 1, 3], [1, 2, 3], [2, 0, 1]])
    scale = np.linspace(.2, 2., coordinates.size)
    trace = sparse.diags(np.where(np.arange(coordinates.size) % 2, -1., 1.), format="csc")
    kinematics = NativeKinematics.bind(trace, np.arange(coordinates.size), scale, len(coordinates))
    allowed = np.ones_like(coordinates, dtype=bool)
    allowed[3, 1] = False
    kwargs = dict(variants=2, work_mask=allowed, force_range_N=(2., 2.))
    items = list(hp.physical_directions(kinematics, coordinates, [0, 1], 123, **kwargs))
    repeated = list(hp.physical_directions(kinematics, coordinates, [0, 1], 123, **kwargs))
    assert {item.metadata["kind"] for item in items} == {
        "distributed_resultant", "nodal", "balanced_dipole", "balanced_multipole", "physical_patch",
        "long_wave", "short_wave", "global_local_mix", "interface_patch",
    }
    for item, replay in zip(items, repeated, strict=True):
        np.testing.assert_array_equal(item.rhs, replay.rhs)
        assert item.metadata == replay.metadata
        physical = (item.rhs / kinematics.lift.diagonal()).reshape(-1, 3)
        assert not np.any(physical[~allowed])
        assert np.linalg.norm(physical) == pytest.approx(2.)
        assert item.metadata["virtual_work_defect"] < 2e-14
        if item.metadata["kind"] == "balanced_dipole":
            np.testing.assert_allclose(physical.sum(axis=0), 0., atol=1e-15)
            assert np.count_nonzero(physical) == 2
        if item.metadata["kind"] == "balanced_multipole":
            np.testing.assert_allclose(physical.sum(axis=0), 0., atol=1e-14)
            np.testing.assert_allclose(physical.T @ coordinates, 0., atol=1e-14)
        if item.metadata["kind"] == "interface_patch":
            np.testing.assert_array_equal(physical[2:], 0.)


def test_ritz_directions_measure_full_defect_and_original_closure():
    matrix, factor, capability = _system()
    scale = np.linspace(.2, .8, matrix.shape[0])
    mask = np.arange(len(scale)) < 4
    directions = list(hp.spectral_directions(matrix, scale, 456, factor=factor, capability=capability,
        trial_loads=(np.arange(12, dtype=float),), interface_mask=mask,
        modes_per_band=2, basis_size=12, depth=2, mixes=6))
    assert {"low", "intermediate", "high", "interface", "post_preconditioned"} <= {
        item.metadata["spectral_band"] for item in directions
    }
    for item in directions:
        if item.prescribed_motion is None:
            assert item.metadata["preconditioner"] == "Jacobi"
            continue
        np.testing.assert_array_equal(item.rhs, matrix @ item.prescribed_motion)
        q = item.prescribed_motion / scale
        q /= np.linalg.norm(q)
        applied = scale * (matrix @ (scale * q))
        value = q @ applied
        assert item.metadata["rayleigh_value"] == pytest.approx(value)
        assert item.metadata["absolute_ritz_residual"] == pytest.approx(np.linalg.norm(applied - value * q))
        if item.metadata["spectral_band"] == "interface":
            assert item.metadata["interface_mass_fraction"] == pytest.approx(1.)
    with pytest.raises(ValueError, match="exact admitted native"):
        list(hp.manufactured_directions(matrix, scale, 123, capability=replace(capability, matrix_sha256="0" * 64)))


def test_goal_directions_preserve_adjoint_identity_and_work_budget():
    matrix, factor, capability = _system()
    scale = 1. / np.sqrt(matrix.diagonal())
    goals = np.eye(12)[[0, 5]]
    sources = [dict(source_id=f"goal_{i}", observation_mapping=f"fixture_covector_{i}", unit="m") for i in range(2)]
    directions = list(hp.goal_directions(matrix, factor, goals, sources, 789, capability=capability,
                                        diagonal_scale=scale, variants=3))
    assert len(directions) == 10
    for item in directions:
        weights = {part["source_id"]: part["weight"] for part in item.metadata["goal_sources"]}
        goal = weights.get("goal_0", 0.) * goals[0] + weights.get("goal_1", 0.) * goals[1]
        adjoint = factor.solve(goal)
        solution = factor.solve(item.rhs)
        assert goal @ solution == pytest.approx(adjoint @ item.rhs)
        if item.metadata["kind"] == "adjoint_force":
            assert adjoint @ item.rhs == pytest.approx(np.linalg.norm(adjoint / scale))
            assert np.linalg.norm(scale * item.rhs) == pytest.approx(1.)
        else:
            np.testing.assert_array_equal(item.rhs, matrix @ item.prescribed_motion)
            assert np.linalg.norm(item.prescribed_motion) == pytest.approx(1e-3)
            assert goal @ item.prescribed_motion == pytest.approx(item.metadata["goal_response"])
        assert item.metadata["original_adjoint_relative_residual"] < 1e-10
    exclusions = []
    with pytest.raises(ValueError, match="requires a source id"):
        list(hp.goal_directions(matrix, factor, goals, [{}, {}], 789, capability=capability, diagonal_scale=scale))

    class BadFactor:
        def solve(self, rhs):
            return np.zeros_like(rhs)

    assert not list(hp.goal_directions(matrix, BadFactor(), goals, sources, 789, capability=capability,
                                      diagonal_scale=scale, rejections=exclusions))
    assert len(exclusions) == len(goals)


def test_local_goal_components_use_only_exact_vertical_trace():
    xyz = np.column_stack((np.arange(60, dtype=float), np.zeros((60, 2))))
    trace = sparse.eye(xyz.size, format="csc")
    kinematics = NativeKinematics.bind(trace, np.arange(xyz.size), np.ones(xyz.size), len(xyz))
    goal = np.zeros(xyz.size)
    goal[2::3] = np.where(xyz[:, 0] < 30, -0.5, 0.5)
    goal[27] = 1.  # A horizontal coordinate may not enter the vertical component.
    mapping = dict(source_id="original", observation_mapping="parent_vector", unit="m")
    local, sources = hp.local_goal_covectors(goal[None, :], [mapping], kinematics, xyz)
    assert 4 <= len(sources) == len(local) <= 6
    for row, source in zip(local, sources, strict=True):
        assert source["unit"] == "m"
        assert source["observation_mapping"]["parent"] == "parent_vector"
        assert np.all((row * goal) >= 0.)
        assert not row[27]
        assert 4 <= np.count_nonzero(row) < len(xyz)
        assert np.all(abs(row) <= abs(goal))


def test_manufactured_goal_motion_obeys_physical_support_and_exact_action():
    xyz = np.column_stack((np.arange(60, dtype=float), np.zeros((60, 2))))
    diagonal = np.geomspace(.1, 200., xyz.size)
    matrix = sparse.diags(diagonal, format="csr")
    capability = classify(matrix)
    signs = np.where(np.arange(xyz.size) % 2, -1., 1.)
    signs[-1] = 0.  # This goal coordinate has no physical trace.
    trace = sparse.diags(signs, format="csc")
    kinematics = NativeKinematics.bind(trace, np.arange(xyz.size), diagonal, len(xyz))
    goals = np.zeros((2, xyz.size))
    goals[0, -1] = 1.
    goals[1, 2::3] = np.sin(np.linspace(.1, 2. * np.pi - .1, len(xyz)))
    sources = [dict(source_id=f"goal_{i}", observation_mapping=f"fixture_covector_{i}", unit="m") for i in range(2)]
    allowed = np.ones_like(xyz, dtype=bool)
    allowed[7, 2] = False
    excluded = np.zeros(xyz.size, dtype=bool)
    excluded[11] = True
    rejections = []
    probes = list(hp.goal_response_probes(matrix, goals, sources, kinematics, xyz, 42,
        capability=capability, excluded_native_mask=excluded, work_mask=allowed,
        physical_motion_l2_m=2e-5, rejections=rejections))
    assert 4 <= len(probes) <= 7
    assert rejections[0]["reason"] == "no_exact_physical_goal_support"
    assert rejections[0]["goal_source"] == "goal_0"
    for probe in probes:
        assert probe.metadata["kind"] == "manufactured_goal_response"
        assert probe.metadata["goal_response_unit"] == "m"
        assert not probe.prescribed_motion[11]
        assert not probe.prescribed_motion[-1]
        np.testing.assert_array_equal(probe.rhs, matrix @ probe.prescribed_motion)
        physical = (kinematics.lift @ probe.prescribed_motion).reshape(-1, 3)
        assert not np.any(physical[~allowed])
        assert not np.any(physical[:, :2])
        assert np.linalg.norm(physical) == pytest.approx(2e-5)
        assert probe.metadata["goal_response"] == pytest.approx(goals[1] @ probe.prescribed_motion)
        assert probe.metadata["goal_response"] <= probe.metadata["maximum_response_at_l2_budget"] * (1 + 1e-14)
