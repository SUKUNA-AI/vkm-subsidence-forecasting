"""Reference-plan kinematics for a continuous piecewise-linear surface."""
import numpy as np

from .operators import _surface_triangles


def surface_kinematics(xy_m, triangles, displacement_m):
    """Derive surface quantities in metres on a common right-handed XYZ frame.

    Z is upward, so settlement is minus the Z displacement. Slopes and
    infinitesimal horizontal strains are constant within each face. The weak
    Laplacian is integrated along interior edges (metres). It measures the
    jump of the normal settlement gradient, without assigning a point
    curvature to a piecewise-linear field or imposing boundary data.
    """
    xy, connectivity, vertices, basis = _surface_triangles(xy_m, triangles)
    displacement = np.asarray(displacement_m, dtype=float)
    if displacement.shape != (len(xy), 3) or not np.isfinite(displacement).all():
        raise ValueError("Expected a finite XYZ displacement for each surface node")
    local = displacement[connectivity]
    gradient = np.linalg.solve(basis.transpose(0, 2, 1), local[:, 1:] - local[:, :1])
    slope = -gradient[:, :, 2]
    horizontal = gradient[:, :, :2]
    horizontal_strain = 0.5 * (horizontal + horizontal.transpose(0, 2, 1))
    edges, laplacian = _interior_laplacian(xy, connectivity, vertices, slope)
    return {
        "settlement_m": -displacement[:, 2],
        "horizontal_displacement_m": displacement[:, :2].copy(),
        "slope_xy": slope,
        "horizontal_strain": horizontal_strain,
        "interior_edges": edges,
        "integrated_laplacian_m": laplacian,
    }


def _interior_laplacian(xy, triangles, vertices, slope):
    edges = np.sort(np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]],
                                    triangles[:, [2, 0]])), axis=1)
    unique, index, counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    if np.any(counts > 2):
        raise ValueError("Surface has a nonmanifold edge")
    order = np.argsort(index, kind="stable")
    offsets = (np.cumsum(counts) - counts)[counts == 2]
    left, right = order[offsets] % len(triangles), order[offsets + 1] % len(triangles)
    interior = unique[counts == 2]
    start, end = xy[interior[:, 0]], xy[interior[:, 1]]
    direction = end - start
    # Rotated edge tangent carries edge length, giving the integrated jump.
    normal = np.column_stack((-direction[:, 1], direction[:, 0]))
    centers = vertices.mean(axis=1)
    left_side = np.einsum("ij,ij->i", centers[left]-start, normal)
    right_side = np.einsum("ij,ij->i", centers[right]-start, normal)
    opposite = ((left_side < 0) & (right_side > 0)) | ((left_side > 0) & (right_side < 0))
    if not np.all(opposite):
        raise ValueError("Adjacent faces must lie on opposite sides of the interior edge")
    jump = np.einsum("ij,ij->i", slope[right]-slope[left], normal) * np.sign(right_side)
    return interior, jump
