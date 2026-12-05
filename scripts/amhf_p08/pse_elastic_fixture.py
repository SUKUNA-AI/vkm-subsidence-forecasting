"""Independent 3D vector tetrahedral mechanics for the shared native feature schema."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations, permutations, product

import numpy as np
from scipy import sparse

from vkm_world.representations.world0.p03_neural import SparseOperatorGraph
from vkm_world.representations.world0.physical_ports import PackedPhysicalPorts, PortBoundary, PortField, PortIncidence
from vkm_world.representations.world0.pse_block import PackedBlockMechanics
from vkm_world.representations.world0.pse_decoder import PhysicalDecoder
from vkm_world.representations.world0.pse_features import FiberLayout, SignedValues
from vkm_world.representations.world0.pse_schema import physical_pse_schema
from vkm_world.representations.world0.solver_capability import matrix_fingerprint
from vkm_world.representations.world0.step_context import StepContext
from vkm_world.representations.world0.structured_pse import PhysicalGraphBinding


FAMILIES = ("laminated", "skew", "staggered", "slope", "twist", "pinched", "arch", "offset")
COMPONENTS = ("ux", "uy", "uz")
VOIGT = ("xx", "yy", "zz", "xy", "yz", "zx")
DT_S = 3_524_220


def mesh(shape, family, rng):
    grid = np.indices(tuple(n + 1 for n in shape)).reshape(3, -1).T
    unit = grid / np.asarray(shape)
    x, y, z = unit.T
    family_index = FAMILIES.index(family)
    warp = (
        (0. * z, 0. * z, 0. * z), (0.24 * z, 0.13 * x, 0. * z),
        (0.09 * np.cos(3 * z), 0.05 * np.sin(3 * x), 0.09 * y * z),
        (0.1 * y, 0.15 * z * x, 0.2 * x * z),
        (0.18 * z * y, -0.18 * x * z, 0.05 * y * x),
        (-0.20 * (x - 0.5) * z, -0.30 * (y - 0.5) * z, 0.03 * x),
        (0.08 * y * z, 0.07 * x, 0.27 * np.sin(np.pi * x) * z),
        (0.28 * z**2, 0.16 * z * y, 0.17 * x * y),
    )[family_index]
    physical = (unit + np.column_stack(warp)) * rng.uniform(2., 4., size=3)
    physical += rng.uniform(-0.02, 0.02, size=physical.shape)
    numbering = np.arange(len(grid)).reshape(tuple(n + 1 for n in shape))
    reflection = np.where((family_index >> np.arange(3)) & 1, -1, 1)
    pre = reflection < 0
    tetra = []
    for cell in product(*(range(n) for n in shape)):
        for perm in permutations(range(3)):
            path = np.r_[np.zeros((1, 3), dtype=int), np.cumsum(np.eye(3, dtype=int)[list(perm)], axis=0)]
            xyz = np.asarray(cell) + pre + path * reflection
            tetra.append(numbering[tuple(xyz.T)])
    return physical, np.asarray(tetra), grid[:, 2] == 0


def assemble(vertices, tetra, shear, bulk):
    element_x = vertices[tetra]
    simplex = np.concatenate((np.ones((*element_x.shape[:2], 1)), element_x), axis=2)
    volumes = np.abs(np.linalg.det(simplex)) / 6.
    if not np.isfinite(volumes).all() or volumes.min() <= 1e-8:
        raise ValueError("Manufactured tetrahedron degenerated")
    gradients = np.linalg.inv(simplex)[:, 1:, :]
    B = np.zeros((len(tetra), 6, 12))
    gx, gy, gz = np.moveaxis(gradients, 1, 0)
    B[:, 0, 0::3], B[:, 1, 1::3], B[:, 2, 2::3] = gx, gy, gz
    B[:, 3, 0::3], B[:, 3, 1::3] = gy, gx
    B[:, 4, 1::3], B[:, 4, 2::3] = gz, gy
    B[:, 5, 2::3], B[:, 5, 0::3] = gx, gz
    C = np.zeros((len(tetra), 6, 6))
    C[:, :3, :3] = (bulk - 2. * shear / 3.)[:, None, None]
    diagonal = np.arange(6)
    C[:, diagonal, diagonal] += shear[:, None] * np.array([2., 2., 2., 1., 1., 1.])
    element = (B.transpose(0, 2, 1) @ C @ B) * volumes[:, None, None]
    element = (element + element.transpose(0, 2, 1)) * 0.5
    dofs = (3 * tetra[:, :, None] + np.arange(3)).reshape(-1, 12)
    n = 3 * len(vertices)
    a = sparse.csr_matrix((element.ravel(), (np.repeat(dofs, 12, 1).ravel(), np.tile(dofs, (1, 12)).ravel())),
                          shape=(n, n))
    a = ((a + a.T) * 0.5).tocsr()
    a.eliminate_zeros()
    return a, B, C, dofs


@dataclass(frozen=True)
class ElasticCase:
    binding: object
    mechanics: object
    schema: object
    vertices: np.ndarray
    tetra: np.ndarray
    free: np.ndarray
    raw_owned: np.ndarray
    q_rows: np.ndarray
    coordinate_rates: np.ndarray
    shear: np.ndarray
    rates: np.ndarray
    B: np.ndarray
    C: np.ndarray
    tet_dofs: np.ndarray
    face_owners: np.ndarray
    normals: np.ndarray
    areas: np.ndarray
    port_component: np.ndarray

    def sample(self, seed):
        a = self.binding.decoder.matrix
        rng = np.random.default_rng(seed)
        coords = self.vertices[self.free // 3]
        phase = coords @ rng.uniform(-1.5, 1.5, size=3)
        component = rng.normal(size=3)[self.free % 3]
        u = 0.004 * np.sin(phase + rng.uniform(-np.pi, np.pi)) * component
        du = 0.003 * np.cos(phase) * component
        h = self.coordinate_rates * DT_S
        beta = np.zeros_like(h)
        active = h > 0.
        beta[active] = 1. + np.expm1(-h[active]) / h[active]
        q = np.exp(-h) * rng.uniform(-0.004, 0.004, size=len(u)) - np.expm1(-h) * (u - du) + beta * du
        q[~active] = 0.
        teacher = 0.005 * np.cos(phase + rng.uniform(-np.pi, np.pi)) * component + 0.25 * q
        teacher += rng.uniform(-0.001, 0.001, size=len(u))
        decoder = self.binding.decoder
        ctx = StepContext("FULL", 0, DT_S, decoder.operator_sha256, decoder.operator_sha256, 0,
                          {"U": u, "Q": q, "D": np.ones_like(u)})
        data = self.frame(ctx, du)
        return data, a @ teacher, teacher

    def frame(self, context, increment):
        u, q = context.scaled_uq()
        raw = np.zeros(self.vertices.shape[0] * 3)
        raw[self.free] = u
        port = self.binding.ports
        eps = np.einsum("ijk,ik->ij", self.B, raw[self.tet_dofs])
        stress = np.einsum("ijk,ik->ij", self.C, eps)
        f = self.face_owners
        tensor = stress[f][:, ((0, 3, 5), (3, 1, 4), (5, 4, 2))]
        traction = (tensor @ self.normals[:, :, None])[:, :, 0] * self.areas[:, None] / 3.
        incidence_count = len(f)
        port_owner = np.repeat(np.arange(incidence_count), port.widths)
        strain_ptr = 6 * np.arange(incidence_count + 1)
        voigt = VOIGT * incidence_count
        packet = port.sample(u, dt_s=context.dt_s, fields={
            "increment": PortField.available(port.gather(increment), "m"),
            "velocity": PortField.available(port.gather(increment) / context.dt_s, "m/s"),
            "memory_trace": PortField.available(port.gather(q), "m"),
            "effort": PortField.available(traction[port_owner, self.port_component], "N"),
            "strain": PortField.available(eps[f].ravel(), "1", offsets=strain_ptr, row_labels=voigt),
            "stress": PortField.available(stress[f].ravel(), "Pa", offsets=strain_ptr, row_labels=voigt),
        })
        valid = np.ones(len(self.rates), dtype=bool)
        absent = SignedValues.unknown(len(self.rates))
        fields = dict(local_U=SignedValues(u[self.raw_owned], np.ones(len(self.raw_owned), dtype=bool)),
                      local_Q=SignedValues(q[self.q_rows], np.ones(len(self.q_rows), dtype=bool)),
                      shear_modulus=SignedValues(self.shear, valid),
                      maxwell_rate=SignedValues(self.rates, self.rates > 0.), plastic_strain=absent, damage=absent)
        return self.schema.frame(self.binding.decoder.layout, packet, fields,
                                 structural_absent=dict(plastic_strain=valid, damage=valid, maxwell_rate=self.rates == 0.))


def make_elastic_case(source):
    rng = np.random.default_rng(source["seed"])
    family = source["family"]
    schema = physical_pse_schema()
    vertices, tetra, fixed = mesh(source["shape"], family, rng)
    n = len(tetra)
    centers = vertices[tetra].mean(axis=1)
    material_layer = centers[:, 2] > np.median(centers[:, 2])
    shear = rng.uniform(0.7e9, 1.35e9, size=n) * np.where(material_layer, source["contrast"], 1.)
    bulk = shear * rng.uniform(1.3, 2.8, size=n)
    rates = np.where(material_layer, rng.uniform(1e-9, 1e-7, size=n), 0.)
    full, B, C, tet_dofs = assemble(vertices, tetra, shear + shear / (1. + rates * DT_S), bulk)
    free = np.flatnonzero(np.repeat(~fixed, 3))
    matrix = full[free][:, free].tocsr()
    packed = np.full(full.shape[0], -1, dtype=int)
    packed[free] = np.arange(len(free))
    owner = np.full(len(vertices), n, dtype=int)
    np.minimum.at(owner, tetra.ravel(), np.repeat(np.arange(n), 4))
    free_owner = owner[free // 3]
    order = np.argsort(free_owner, kind="stable")
    widths = np.bincount(free_owner, minlength=n)
    q_rows = order[rates[free_owner[order]] > 0.]
    ids = tuple(f"{source['carrier']}:tet:{i}" for i in range(n))
    layout = FiberLayout(ids, np.r_[0, np.cumsum(widths)], np.r_[0, np.cumsum(widths * (rates > 0.))])
    lift = sparse.csr_matrix((np.ones(len(order)), (order, np.arange(len(order)))), shape=matrix.shape)
    # Three declared point directions retain force moments without cancellation
    # of very stiff internal rigid translations on high-contrast fixtures.
    anchor = np.arange(len(free) - 3, len(free))
    protected = sparse.csr_matrix((np.ones(3), (anchor, np.arange(3))), shape=(len(free), 3))
    decoder = PhysicalDecoder(matrix, matrix_fingerprint(matrix), layout, lift, protected)
    mechanics = PackedBlockMechanics(decoder)

    incidences, offsets, trace_rows, face_owner, normals, areas, pairs, components = [], [0], [], [], [], [], [], []
    faces = defaultdict(list)
    for element, nodes in enumerate(tetra):
        for face in combinations(sorted(nodes), 3):
            faces[face].append(element)
    for face, face_members in faces.items():
        if len(face_members) != 2:
            continue
        xyz = vertices[np.asarray(face)]
        normal = np.cross(xyz[1] - xyz[0], xyz[2] - xyz[0])
        twice_area = np.linalg.norm(normal)
        normal /= twice_area
        if normal @ (centers[face_members[1]] - centers[face_members[0]]) < 0.:
            normal = -normal
        tangent = xyz[1] - xyz[0]
        tangent /= np.linalg.norm(tangent)
        raw_face = (3 * np.array(face)[:, None] + np.arange(3)).ravel()
        address = packed[raw_face]
        active = np.flatnonzero(address >= 0)
        if not len(active):
            continue
        pair = len(pairs)
        pairs.append(tuple(face_members))
        for element, side in zip(face_members, (1, -1), strict=True):
            trace_rows.extend(address[active].tolist())
            components.extend((active % 3).tolist())
            offsets.append(len(trace_rows))
            row_labels = tuple(f"v{slot // 3}:{COMPONENTS[slot % 3]}" for slot in active)
            incidences.append(PortIncidence(f"{source['carrier']}:face:{pair}", ids[element], f"face-{pair}",
                                            "global-xyz", "tet-interface-xyz", side, row_labels, PortBoundary.TIED,
                                            normal=tuple(side * normal), tangent=tuple(tangent),
                                            quadrature_m2=(twice_area / 6.,) * len(row_labels)))
            face_owner.append(element)
            normals.append(side * normal)
            areas.append(twice_area / 2.)
    traces = np.asarray(trace_rows)
    T = sparse.csr_matrix((np.ones(len(traces)), (np.arange(len(traces)), traces)), shape=(len(traces), len(free)))
    ports = PackedPhysicalPorts(T, offsets, incidences, carrier_id=source["carrier"])
    i, j = np.asarray(pairs).T
    base = sparse.csr_matrix((np.ones(2 * len(i), dtype=bool), (np.r_[i, j], np.r_[j, i])), shape=(n, n))
    entries = mechanics.matrix.tocoo()
    block = sparse.csr_matrix((np.ones(entries.nnz, dtype=bool), (mechanics.owner[entries.row],
                              mechanics.owner[entries.col])), shape=(n, n))
    support = (base.maximum(block) + sparse.eye(n, dtype=bool, format="csr")).astype(bool)
    adjacency = support.astype(float) - sparse.eye(n, format="csr")
    topology = sparse.diags(np.asarray(adjacency.sum(axis=1)).ravel() + 1.) - adjacency
    empty = sparse.csr_matrix((n, n), dtype=bool)
    graph = SparseOperatorGraph(topology, centers, coarse_levels=2,
                                row_masks=dict(has_history=rates > 0., owned_mechanics=widths > 0),
                                edge_kinds=dict(contact_trace=empty, operator_induced=block,
                                                shared_native_address=empty, shared_physical_port=base))
    binding = PhysicalGraphBinding(graph, decoder, ports, effort_scale=np.sqrt(mechanics.diagonal),
                                   coefficient_scale=np.full(len(order), schema.coordinate_scale_m))
    return ElasticCase(binding, mechanics, schema, vertices, tetra, free, order, q_rows, rates[free_owner], shear, rates,
                       B, C, tet_dofs, np.asarray(face_owner), np.asarray(normals), np.asarray(areas),
                       np.asarray(components))
