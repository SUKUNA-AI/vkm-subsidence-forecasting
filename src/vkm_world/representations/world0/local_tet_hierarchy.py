"""Local hierarchical P2 forms on the retained support of a physical tetrahedron."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from vkm_world.representations.world0.local_tet_refinement import (
    _engineering,
    _orient,
    _tet_geometry,
    _tet_quad,
    _vector_mass,
)
from vkm_world.representations.world0.multiseam import elastic_matrix


@dataclass(frozen=True)
class RetainedTetForms:
    edge_modes: tuple[tuple[int, int], ...]
    volume: float
    barycentric_moment2: np.ndarray
    stiffness: np.ndarray
    maxwell_stiffness: np.ndarray
    mass: np.ndarray
    body_force: np.ndarray
    strain_at_vertices: np.ndarray

    def embed_affine(self, coefficients):
        """Inject existing affine coefficients along the final, 12-component axis."""
        affine = np.asarray(coefficients)
        if affine.ndim == 0 or affine.shape[-1] != 12 or not np.isfinite(affine).all():
            raise ValueError('Expected finite local affine vector blocks')
        correction = np.zeros((*affine.shape[:-1], 3 * len(self.edge_modes)), dtype=affine.dtype)
        return np.concatenate((affine, correction), axis=-1)


def retained_tet_forms(
    vertices_m, edge_modes, *, young_pa, poisson, density_kg_m3, maxwell_active,
    acceleration_m_s2, retained_tets_barycentric=None, frozen_barycentric_moment2=None,
):
    """Assemble K, S, M and body force on one parent and its certified cut support.

    A cut input must be a nonoverlapping tetrahedralization of the frozen retained
    support. The independently supplied P1 Gram is checked here. Edge modes must
    already respect the assembled trace space and the active port maps.
    """
    xyz = np.asarray(vertices_m, dtype=float)
    acceleration = np.asarray(acceleration_m_s2, dtype=float)
    parameters = np.asarray([young_pa, poisson, density_kg_m3], dtype=float)
    if (xyz.shape != (4, 3) or acceleration.shape != (3,) or not np.isfinite(xyz).all()
            or not np.isfinite(acceleration).all() or not np.isfinite(parameters).all()
            or not (young_pa > 0 and -1 < poisson < 0.5 and density_kg_m3 > 0)):
        raise ValueError('Invalid physical tetrahedron or material input')

    edges = tuple(tuple(pair) for pair in edge_modes)
    if len(set(edges)) != len(edges) or not set(edges) <= set(combinations(range(4), 2)):
        raise ValueError('Edge modes must be distinct canonical parent edges')
    left, right = np.asarray(edges, dtype=np.intp).reshape(-1, 2).T

    elastic = elastic_matrix(young_pa, poisson)
    maxwell = np.zeros((6, 6))
    if maxwell_active:
        maxwell = elastic.copy()
        maxwell[:3, :3] -= young_pa / (3.0 * (1.0 - 2.0 * poisson))

    order = _orient(xyz, np.arange(4))
    parent_volume, oriented_gradient = _tet_geometry(xyz[order])
    gradient = np.empty_like(oriented_gradient)
    gradient[order] = oriented_gradient
    full_moment2 = parent_volume / 20.0 * (np.ones((4, 4)) + np.eye(4))
    retained = np.eye(4)[None]
    expected_moment2 = full_moment2
    if retained_tets_barycentric is not None:
        retained = np.asarray(retained_tets_barycentric, dtype=float)
        expected_moment2 = np.asarray(frozen_barycentric_moment2, dtype=float)
        if (retained.ndim != 3 or not retained.shape[0] or retained.shape[1:] != (4, 4)
                or not np.isfinite(retained).all() or (retained < -1e-12).any()
                or not np.allclose(retained.sum(axis=-1), 1.0, rtol=0, atol=1e-12)
                or expected_moment2.shape != (4, 4) or not np.isfinite(expected_moment2).all()):
            raise ValueError('Cut support requires parent barycentric tetrahedra and frozen P1 Gram')
    elif frozen_barycentric_moment2 is not None:
        raise ValueError('Frozen cut Gram provided without cut support')

    def basis(barycentric):
        shape = np.column_stack((barycentric, 4.0 * barycentric[:, left] * barycentric[:, right]))
        edge_gradient = 4.0 * (barycentric[:, left, None] * gradient[right]
                               + barycentric[:, right, None] * gradient[left])
        local_gradient = np.concatenate((np.broadcast_to(gradient, (len(shape), 4, 3)), edge_gradient), axis=1)
        return shape, _engineering(local_gradient)

    size = 3 * (4 + len(edges))
    stiffness = np.zeros((size, size))
    maxwell_stiffness = np.zeros_like(stiffness)
    moment2 = np.zeros((size // 3, size // 3))
    moment1 = np.zeros(size // 3)
    vertex_strain_maps = []
    volume = 0.0
    for sub in retained:
        # Center at the parent vertex before cutting to avoid losing small lengths.
        points = sub @ (xyz - xyz[0])
        order = _orient(points, np.arange(4))
        _, local_shape, weights = _tet_quad(points[order], 4)
        shape, strain = basis(local_shape @ sub[order])
        weighted_strain = strain * weights[:, None, None]
        stiffness += np.einsum('qji,qjk->ik', weighted_strain, elastic @ strain)
        maxwell_stiffness += np.einsum('qji,qjk->ik', weighted_strain, maxwell @ strain)
        moment2 += (shape.T * weights) @ shape
        moment1 += shape.T @ weights
        volume += float(weights.sum())
        vertex_strain_maps.append(basis(sub)[1])

    reference_volume = float(expected_moment2.sum())
    if (not 0 < reference_volume <= parent_volume * (1.0 + 1e-12)
            or not np.allclose(moment2[:4, :4], expected_moment2, rtol=2e-11,
                               atol=2e-13 * reference_volume)):
        raise ValueError('Retained support differs from frozen affine Gram')

    return RetainedTetForms(
        edges, volume, moment2[:4, :4].copy(), stiffness, maxwell_stiffness,
        density_kg_m3 * _vector_mass(moment2),
        (density_kg_m3 * moment1[:, None] * acceleration).ravel(),
        np.concatenate(vertex_strain_maps),
    )
