"""Physical signed Cauchy traction diagnostic on the boundary of the owned C1 tetrahedra."""
from collections import defaultdict
from itertools import combinations

import numpy as np
from numpy.polynomial.legendre import leggauss

from vkm_world.representations.world0.local_tet_refinement import _engineering, _tet_geometry, _wedge_basis
from vkm_world.representations.world0.multiseam import elastic_matrix


def physical_surface_quadrature(points_m, children, *, order):
    """Use actual exterior triangles and deterministic positive quadrature weights in m²."""
    owners = defaultdict(list)
    for i, tet in enumerate(children):
        for face in combinations(tet, 3):
            owners[tuple(sorted(face))].append(i)
    z, w = leggauss(order)
    z, w = (z + 1.) / 2., w / 2.
    a, b = np.meshgrid(z, z, indexing='ij')
    a, b = a.ravel(), b.ravel()
    interpolation = np.column_stack((1.0-a-(1.0-a)*b, a, (1.0-a)*b))
    weights = np.outer(w,w).ravel()*(1.0-a)
    for face, owner in sorted(owners.items()):
        if len(owner) == 2:
            continue
        if len(owner) != 1:
            raise ValueError('Nonmanifold physical local boundary')
        tet = children[owner[0]]
        xyz = points_m[list(face)]
        normal = np.cross(xyz[1]-xyz[0],xyz[2]-xyz[0])
        area2=np.linalg.norm(normal)
        normal=normal/area2
        other=next(j for j in tet if j not in face)
        if float(normal@(points_m[other]-xyz[0])) > 0.0:
            normal=-normal
        kind='FREE_C1_SURFACE' if all(j>=3 for j in face) else 'TIED_OLD_INTERFACE'
        yield face,tet,kind,normal,interpolation@xyz,weights*area2


def sampled_cauchy_tractions(points_m, children, elastic_u_m, young_pa, poisson, *, order=6):
    """Cauchy traction from constitutive stress, separately from the discrete weak nodal force."""
    item=[]
    C=elastic_matrix(young_pa,poisson)
    trial=np.asarray(elastic_u_m)
    for face,tet,kind,normal,points,weights in physical_surface_quadrature(points_m,children,order=order):
        _, coarse = _wedge_basis(points_m[:6], points)
        _, grad = _tet_geometry(points_m[tet])
        hat = grad[tet == 6]
        if len(hat) == 0:
            hat=np.zeros((1,3))
        b = _engineering(np.concatenate((coarse, np.broadcast_to(hat,(len(points),1,3))),axis=1))
        stress=(b@trial)@C.T
        ten=stress[:,[[0,3,5],[3,1,4],[5,4,2]]]
        tr=ten@normal
        item.append(dict(face_nodes_local=face,kind=kind,normal_xyz=normal,quadrature_points_m=points,
                         quadrature_weights_m2=weights,cauchy_traction_Pa=tr,integrated_cauchy_force_N=weights@tr))
    return item
