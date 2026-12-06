import numpy as np
import pytest

from vkm_world.representations.world0.local_tet_hierarchy import retained_tet_forms


VERTICES = np.array([[0, 0, 0], [4, 0, 0], [0, 3, 0], [0, 0, 2]], dtype=float)
PARAMETERS = dict(young_pa=130e6, poisson=0.28, density_kg_m3=2500, maxwell_active=True,
                  acceleration_m_s2=[0, 0, -9.80665])


def test_hierarchical_injection_preserves_affine_kinematics_and_virtual_work():
    full = retained_tet_forms(VERTICES, [(0, 1), (2, 3)], **PARAMETERS)
    coarse = retained_tet_forms(VERTICES, [], **PARAMETERS)
    displacement = VERTICES[:, [1, 0, 2]].reshape(-1) / 10
    memory = np.arange(12.0) / 50
    u, q = full.embed_affine(np.stack((displacement, memory)))
    expected_strain = np.tile([0, 0, 0.1, 0.2, 0, 0], (4, 1))
    np.testing.assert_allclose(full.strain_at_vertices @ u, expected_strain, atol=1e-16)
    np.testing.assert_allclose(full.volume, 4.0)
    np.testing.assert_allclose(full.mass[:12, :12], coarse.mass)
    np.testing.assert_allclose(full.stiffness[:12, :12], coarse.stiffness)
    np.testing.assert_allclose(full.maxwell_stiffness[:12, :12], coarse.maxwell_stiffness)
    np.testing.assert_allclose(q @ (full.stiffness @ u - full.maxwell_stiffness @ q - full.body_force),
                               memory @ (coarse.stiffness @ displacement
                                         - coarse.maxwell_stiffness @ memory - coarse.body_force))
    assert np.linalg.norm((full.stiffness @ u)[12:]) > 0
    assert np.linalg.norm((full.maxwell_stiffness @ q)[12:]) > 0


def test_cut_support_uses_frozen_affine_gram_and_retained_volume():
    retained = np.eye(4)
    retained[1] = [0.5, 0.5, 0.0, 0.0]
    volume = 2.0
    moment2 = retained.T @ (volume / 20 * (np.ones((4, 4)) + np.eye(4))) @ retained
    args = dict(retained_tets_barycentric=retained[[0, 2, 1, 3]][None],
                frozen_barycentric_moment2=moment2)
    forms = retained_tet_forms(VERTICES, [(0, 1)], **(PARAMETERS | {"maxwell_active": False}), **args)
    np.testing.assert_allclose(forms.volume, volume)
    np.testing.assert_allclose(forms.barycentric_moment2, moment2)
    np.testing.assert_allclose(forms.maxwell_stiffness, 0)
    translation = forms.embed_affine(np.tile([1.0, 0.0, 0.0], 4))
    np.testing.assert_allclose(translation @ forms.mass @ translation, volume * PARAMETERS['density_kg_m3'])
    np.testing.assert_allclose(forms.stiffness @ translation, 0, atol=1e-7)
    args['frozen_barycentric_moment2'] = moment2 * 1.01
    with pytest.raises(ValueError, match='differs from frozen affine Gram'):
        retained_tet_forms(VERTICES, [(0, 1)], **PARAMETERS, **args)


def test_native_negative_orientation_preserves_physical_node_order():
    order = [0, 2, 1, 3]
    old = retained_tet_forms(VERTICES, [(0, 2)], **PARAMETERS)
    new = retained_tet_forms(VERTICES[order], [(0, 1)], **PARAMETERS)
    dofs = np.r_[(3 * np.array(order)[:, None] + np.arange(3)).ravel(), np.arange(12, 15)]
    np.testing.assert_allclose(new.stiffness, old.stiffness[np.ix_(dofs, dofs)], atol=1e-8)
    np.testing.assert_allclose(new.body_force, old.body_force[dofs], atol=1e-10)
