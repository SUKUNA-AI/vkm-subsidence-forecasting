import numpy as np
import pytest

from vkm_world.representations.world0.local_refinement_solver import DirectSPDBorder
from vkm_world.representations.world0.local_tet_refinement import (
    enriched_surface_hat,
    native_wedge_surface_enrichment,
)


def test_conforming_tet_enrichment_preserves_source_and_has_independent_surface():
    xyz = np.array([[0, 0, 0], [3, 0, .1], [1, 2, .4], [0, 0, 1], [3, 0, .9], [1, 2, 1.7]])
    active = native_wedge_surface_enrichment(xyz, 150e6, .22, 2100., maxwell_active=True)
    elastic = native_wedge_surface_enrichment(xyz, 150e6, .22, 2100., maxwell_active=False)
    np.testing.assert_array_equal(active.K, elastic.K)
    assert np.count_nonzero(elastic.S) == 0
    assert np.linalg.norm(active.S[18:, 18:]) > 0.0
    np.testing.assert_allclose(active.child_volumes_m3.sum(), active.volume_m3)
    assert np.min(active.child_quality) > 0.0
    np.testing.assert_allclose(active.points_m[6], xyz[3:].mean(axis=0))
    hat = enriched_surface_hat(np.vstack((np.eye(3), np.full((1, 3), 1.0 / 3), [[0.0, 0.5, 0.5]])))
    np.testing.assert_array_equal(hat, [0.0, 0.0, 0.0, 1.0, 0.0])
    np.testing.assert_allclose(active.max_tet_strain(np.r_[xyz.ravel(), np.zeros(3)]), np.sqrt(3.0))
    with pytest.raises(ValueError):
        native_wedge_surface_enrichment(xyz[[1, 0, 2, 4, 3, 5]], 150e6, .22, 2100., maxwell_active=True)


def test_direct_bordered_solve_and_compliance_keep_exact_exterior():
    a = np.array([[6., 1.], [1., 7.]])
    b = np.array([[1., 2.], [1., -1.]])
    c = 5.0 * np.eye(2)
    joined = np.block([[a, b], [b.T, c]])
    solved = DirectSPDBorder.factor(lambda rhs: np.linalg.solve(a, rhs), b, c)
    v = np.array([3., 1., -2., 2.])
    np.testing.assert_allclose(joined @ solved.solve(v), v, rtol=1e-14, atol=1e-14)
    old = np.linalg.solve(a, np.eye(2))
    complete = solved.complete(old, np.zeros((2, 2)))
    np.testing.assert_allclose(joined @ complete, np.eye(4)[:, :2], rtol=1e-14, atol=1e-14)
    with pytest.raises(np.linalg.LinAlgError):
        DirectSPDBorder.factor(lambda rhs: np.linalg.solve(a, rhs), b, -c)


def test_actual_boundary_normals_cancel_constant_stress_flux():
    from vkm_world.representations.world0.local_refinement_traction import sampled_cauchy_tractions

    xyz = np.array([[0, 0, 0], [3, 0, .1], [1, 2, .4], [0, 0, 1], [3, 0, .9], [1, 2, 1.7]])
    test = native_wedge_surface_enrichment(xyz, 150e6, .22, 2100., maxwell_active=False)
    u = np.r_[xyz.ravel() * 1e-3, np.zeros(3)]
    faces = sampled_cauchy_tractions(test.points_m, test.children, u, 150e6, .22)
    assert sum(x['kind']=='FREE_C1_SURFACE' for x in faces)==3
    assert all(np.linalg.norm(face['normal_xyz']) == pytest.approx(1.0) for face in faces)
    total = sum(face['integrated_cauchy_force_N'] for face in faces)
    np.testing.assert_allclose(total, 0.0, atol=1e-8)
