"""Conforming physical P1 tetrahedral enrichment of a native vertical WEDGE6."""
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from numpy.polynomial.legendre import leggauss

from vkm_world.representations.world0.multiseam import elastic_matrix
from vkm_world.representations.world0.native_prism import native_prism_element_data, native_prism_quadrature


_GRAVITY = 9.80665


def _engineering(gradients):
    g = np.asarray(gradients)
    b = np.zeros((*g.shape[:-2], 6, 3 * g.shape[-2]))
    b[..., 0, 0::3] = b[..., 3, 1::3] = b[..., 5, 2::3] = g[..., 0]
    b[..., 1, 1::3] = b[..., 3, 0::3] = b[..., 4, 2::3] = g[..., 1]
    b[..., 2, 2::3] = b[..., 4, 1::3] = b[..., 5, 0::3] = g[..., 2]
    return b


def _tet_geometry(points):
    edges = points[1:] - points[0]
    j = np.linalg.det(edges)
    if j <= 0.0:
        raise ValueError('Tetrahedron must be positively oriented')
    grad = np.linalg.inv(edges).T
    return j / 6.0, np.vstack((-grad.sum(axis=0), grad))


def _orient(points, tet):
    tet = np.asarray(tet, dtype=np.int64).copy()
    v = points[tet]
    if np.linalg.det(v[1:] - v[0]) < 0.0:
        tet[[1, 2]] = tet[[2, 1]]
    return tet


def _wedge_basis(wedge, points):
    edge = wedge[1:3, :2] - wedge[0, :2]
    g2 = np.linalg.inv(edge).T
    grad_lambda = np.vstack((-g2.sum(axis=0), g2))
    shift = points[:, :2] - wedge[0, :2]
    other = shift @ g2.T
    bary = np.column_stack((1.0 - other.sum(axis=1), other))
    za, dz = wedge[:3, 2], wedge[3:, 2] - wedge[:3, 2]
    height = bary @ dz
    s = (points[:, 2] - bary @ za) / height
    ds = np.column_stack((-((za + s[:, None] * dz) @ grad_lambda) / height[:, None], 1.0 / height))
    grad0 = np.pad(grad_lambda, ((0, 0), (0, 1)))
    grad = np.concatenate(((1.0 - s[:, None, None]) * grad0 - bary[:, :, None] * ds[:, None, :],
                           s[:, None, None] * grad0 + bary[:, :, None] * ds[:, None, :]), axis=1)
    return np.column_stack(((1.0 - s[:, None]) * bary, s[:, None] * bary)), grad


def _tet_quad(points, order):
    z, w = leggauss(order)
    z, w = (z + 1.0) / 2.0, w / 2.0
    u, v, s = np.meshgrid(z, z, z, indexing='ij')
    q = np.stack((u, (1.0 - u) * v, (1.0 - u) * (1.0 - v) * s), axis=-1).reshape(-1, 3)
    shape = np.column_stack((1.0 - q.sum(axis=1), q))
    volume, _ = _tet_geometry(points)
    weights = (6.0 * volume * np.einsum('i,j,k->ijk', w, w, w) * (1.0 - u)**2 * (1.0 - v)).ravel()
    return shape @ points, shape, weights


def _vector_mass(scalar):
    return np.kron(scalar, np.eye(3))


@dataclass(frozen=True)
class VerticalWedgeEnrichment:
    """Six source nodes followed by one physical free-surface node per parent."""

    points_m: np.ndarray
    children: np.ndarray
    parent_tets: np.ndarray
    top_subtriangles: np.ndarray
    K: np.ndarray
    S: np.ndarray
    F: np.ndarray
    M: np.ndarray
    volume_m3: float
    child_volumes_m3: np.ndarray
    child_quality: np.ndarray
    maxwell_support_active: bool

    def max_tet_strain(self, displacement_m):
        """Maximum sampled physical strain on every straight child; samples on either side of edges."""
        component = np.array([1., 1., 1., np.sqrt(.5), np.sqrt(.5), np.sqrt(.5)])
        values = []
        for tet in self.children:
            vertices = self.points_m[tet]
            _, shape, _ = _tet_quad(vertices, 3)
            points = np.vstack((vertices, shape @ vertices))
            _, coarse = _wedge_basis(self.points_m[:6], points)
            _, grad = _tet_geometry(vertices)
            idx = np.flatnonzero(tet == 6)
            hat = grad[idx[0]] if len(idx) else np.zeros(3)
            b = _engineering(np.concatenate((coarse, np.broadcast_to(hat, (len(points), 1, 3))), axis=1))
            values.append(np.linalg.norm((b @ displacement_m) * component, axis=1).max())
        return float(max(values))


def native_wedge_surface_enrichment(wedge_m, young_pa, poisson, density_kg_m3, *, maxwell_active, order=6):
    """Keep the source WEDGE block and enrich its physical top-face TET by a P1 hat.

    S uses the existing deviatoric Maxwell bilinear form when the source marks it active.
    The hat vanishes on the original exterior sides and bottom and has no support off this WEDGE.
    F and M are the gravity force and consistent mass using the original WEDGE rule on old modes.
    """
    wedge = np.asarray(wedge_m, dtype=float)
    if (wedge.shape != (6, 3) or not np.isfinite(wedge).all() or
            not np.array_equal(wedge[:3, :2], wedge[3:, :2]) or np.any(wedge[3:, 2] <= wedge[:3, 2]) or
            order < 2 or density_kg_m3 <= 0.0):
        raise ValueError('Expected positive vertical source WEDGE6 with ordered layers and quadrature')
    if np.linalg.det(wedge[1:3, :2] - wedge[0, :2]) <= 0.0:
        raise ValueError('Native WEDGE horizontal orientation is not positive')
    points = np.vstack((wedge, wedge[3:].mean(axis=0)))
    shell = np.array([_orient(points, r) for r in ((0, 3, 4, 5), (0, 1, 4, 5), (0, 1, 2, 5))])
    faces = np.array([(3, 4, 6), (4, 5, 6), (5, 3, 6)], dtype=np.int64)
    children = np.vstack((np.array([_orient(points, (0, *r)) for r in faces]), shell[1:]))
    constitutive = elastic_matrix(young_pa, poisson)
    bulk = np.zeros((6, 6))
    bulk[:3, :3] = young_pa / (3.0 * (1.0 - 2.0 * poisson))
    shear = constitutive - bulk if maxwell_active else np.zeros_like(constitutive)
    old_k, volume, _, _ = native_prism_element_data(wedge[None], constitutive[None])
    if maxwell_active:
        old_s, _, _, _ = native_prism_element_data(wedge[None], shear[None])
    else:
        old_s = np.zeros_like(old_k)
    g = np.zeros(7)
    m = np.zeros((7, 7))
    for dx, shape, weight in native_prism_quadrature():
        dw = np.linalg.det(wedge.T @ dx) * weight
        g[:6] += shape * dw
        m[:6, :6] += np.outer(shape, shape) * dw
    k = np.zeros((21, 21))
    s = np.zeros_like(k)
    k[:18, :18], s[:18, :18] = old_k[0], old_s[0]
    volumes = []
    quality = []
    for tet in children:
        vertices = points[tet]
        v, grad = _tet_geometry(vertices)
        volumes.append(v)
        edge_sum = sum(np.dot(vertices[i] - vertices[j], vertices[i] - vertices[j])
                       for i, j in combinations(range(4), 2))
        quality.append(12.0 * (3.0 * v)**(2.0 / 3.0) / edge_sum)
        loc = np.flatnonzero(tet == 6)
        if not len(loc):
            continue
        xyz, hat, weights = _tet_quad(vertices, order)
        inherited_shape, inherited_gradient = _wedge_basis(wedge, xyz)
        hat = hat[:, loc[0]]
        b0, b1 = _engineering(inherited_gradient), _engineering(grad[loc])
        for a, law in ((k, constitutive), (s, shear)):
            a[:18, 18:] += np.einsum('qia,ij,jb,q->ab', b0, law, b1, weights, optimize=True)
            a[18:, 18:] += v * (b1.T @ law @ b1)
        g[6] += v / 4.0
        m[:6, 6] += np.einsum('q,qa,q->a', hat, inherited_shape, weights, optimize=True)
        m[6, 6] += v / 10.0
    for a in (k, s):
        a[18:, :18] = a[:18, 18:].T
    m[6, :6] = m[:6, 6]
    f = np.zeros(21)
    f[2::3] = -_GRAVITY * density_kg_m3 * g
    return VerticalWedgeEnrichment(points, children, shell, faces, k, s, f, density_kg_m3 * _vector_mass(m),
                                   float(volume[0]), np.asarray(volumes), np.asarray(quality), bool(maxwell_active))


def enriched_surface_hat(parent_barycentric):
    """Physical surface displacement weight at the free face-centroid mode."""
    weights = np.asarray(parent_barycentric, dtype=float)
    if (weights.shape[-1] != 3 or not np.isfinite(weights).all() or np.min(weights) < -1e-8 or
            not np.allclose(weights.sum(axis=-1), 1.0, rtol=0.0, atol=1e-8)):
        raise ValueError('Invalid native surface barycentric coordinates')
    return np.maximum(0.0, 3.0 * np.min(weights, axis=-1))
