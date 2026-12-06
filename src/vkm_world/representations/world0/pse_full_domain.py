"""Sparse full-domain carrier on the original constrained tangent and native address order."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components, reverse_cuthill_mckee

from .p03_neural import SparseOperatorGraph
from .physical_ports import PackedPhysicalPorts, PortBoundary, PortField, PortIncidence
from .pse_block import PackedBlockMechanics
from .pse_decoder import PhysicalDecoder, finite_vector
from .pse_features import FiberLayout, SignedValues, readonly
from .pse_schema import physical_pse_schema
from .solver_capability import canonical, matrix_fingerprint
from .structured_pse import PhysicalGraphBinding, ResidentPSECarrier


def _partition_coordinates(matrix, width, levels):
    support = ((matrix != 0) + (matrix.T != 0)).tocsr()
    _, component = connected_components(support, directed=False)
    order = reverse_cuthill_mckee(support, symmetric_mode=True)
    labels = component[order]
    order = order[np.argsort(labels, kind="stable")]
    segments = np.r_[0, np.flatnonzero(np.diff(component[order])) + 1, len(order)]
    starts = [np.arange(a, b, min(width, max(1, (b - a) // (2 ** levels))))
              for a, b in zip(segments[:-1], segments[1:], strict=True)]
    return order, np.r_[np.concatenate(starts), len(order)]


def _graph(blocks, positions, dt_history, levels):
    unit = blocks.unit_matrix.tocoo()
    owner = blocks.owner
    size = len(positions)
    interaction = sparse.coo_matrix((np.abs(unit.data), (owner[unit.row], owner[unit.col])),
                                    shape=(size, size)).tocsr()
    interaction = ((interaction + interaction.T) * 0.5).tocsr()
    # Positive diagonal shifted quotient Laplacian is used only for BiStride topology.
    # The network also reads the actual signed weighted block quantities and sparse operator.
    graph_operator = sparse.diags(1. + np.asarray(interaction.sum(axis=1)).ravel()) - interaction
    empty = sparse.csr_matrix((size, size), dtype=bool)
    return SparseOperatorGraph(
        graph_operator, positions, coarse_levels=levels,
        row_masks=dict(has_history=dt_history, owned_mechanics=np.ones(size, dtype=bool)),
        edge_kinds=dict(contact_trace=empty, operator_induced=interaction.astype(bool),
                        shared_native_address=empty, shared_physical_port=empty),
    )


@dataclass(frozen=True)
class FullDomainCarrier:
    binding: PhysicalGraphBinding
    mechanics: PackedBlockMechanics
    permuted_rows: np.ndarray
    raw_addresses: np.ndarray
    coordinate_scale: np.ndarray
    vertices: np.ndarray

    @property
    def schema(self):
        return physical_pse_schema(residual_conditioned=True)

    def resident(self, model, *, device, capability):
        if not model.full_domain or model.schema != self.schema:
            raise ValueError("This full-domain carrier requires the matching PhysicsNeMo architecture")
        return ResidentPSECarrier(self.schema, self.binding, self.mechanics, device=device, capability=capability)

    def frame(self, displacement_m, memory_m, *, dt_s=None):
        """Gather authoritative metre coefficients in original row order, with unknown context explicit."""
        layout = self.binding.decoder.layout
        n = len(self.permuted_rows)
        displacement = finite_vector(displacement_m, n, "Current native displacement in metres")
        memory = SignedValues.unknown(n)
        if memory_m is not None:
            values = finite_vector(memory_m, n, "Current native Maxwell coefficients in metres")
            memory = SignedValues(values[self.permuted_rows], np.ones(n, dtype=bool))
        unknown = SignedValues.unknown(len(layout.kernel_ids))
        memory_trace = PortField(memory.values, memory.valid, "m")
        port = self.binding.ports.sample(displacement / self.coordinate_scale, dt_s=dt_s,
                                         fields={"memory_trace": memory_trace})
        return self.schema.frame(layout, port, dict(
            local_U=SignedValues(displacement[self.permuted_rows], np.ones(n, dtype=bool)),
            local_Q=memory, shear_modulus=unknown, maxwell_rate=unknown, plastic_strain=unknown, damage=unknown))


def build_full_domain(matrix, raw_addresses, *, protected, coordinate_scale=None, xyz=None,
                      history_mask=None, partition_size=48, coarse_rank=2, overlap_limit=4, levels=2,
                      carrier_id="full-native-tangent"):
    """Build opaque row ownership and exact work-dual traces, retaining every native row.

    A uses the original solver coordinates. If x_m = scale * x_solver, the
    displacement lift applies the reciprocal scale and its transpose restricts
    conjugate effort. Missing row geometry uses zero geometric features.
    """
    a = canonical(matrix)
    n = len(a.indptr) - 1
    address = np.asarray(raw_addresses)
    if (address.shape != (n,) or address.dtype.kind not in "iu" or np.any(address < 0)
            or len(np.unique(address)) != n):
        raise ValueError("Every original constrained DOF needs a unique native row address")
    if type(partition_size) is not int or not 1 <= partition_size <= 256:
        raise ValueError("Bound local dense inverses to at most 256 DOF per partition")
    if type(levels) is not int or not 1 <= levels <= 5:
        raise ValueError("Use one to five PhysicsNeMo graph levels")
    scale = np.ones(n) if coordinate_scale is None else finite_vector(coordinate_scale, n, "Native coordinate scale")
    if np.any(scale <= 0.) or not np.isfinite(1. / scale).all():
        raise ValueError("Every retained original coordinate needs an invertible positive scale")
    coords = np.zeros((n, 3)) if xyz is None else np.asarray(xyz, dtype=np.float64)
    history = np.zeros(n, dtype=bool) if history_mask is None else np.asarray(history_mask)
    if (coords.shape != (n, 3) or not np.isfinite(coords).all() or history.shape != (n,)
            or history.dtype != np.bool_):
        raise ValueError("Geometry and optional material history mask must use native row order")
    order, ptr = _partition_coordinates(a, partition_size, levels)
    ids = tuple(f"{carrier_id}:block:{int(address[i])}" for i in order[ptr[:-1]])
    layout = FiberLayout(ids, ptr, ptr)
    lift = sparse.csr_matrix((1. / scale[order], (order, np.arange(n))), shape=(n, n))
    decoder = PhysicalDecoder(a, matrix_fingerprint(a), layout, lift, protected, equilibrate_protected=True)
    blocks = PackedBlockMechanics(decoder, coarse_rank=coarse_rank, overlap_limit=overlap_limit)
    trace = sparse.csr_matrix((scale[order], (np.arange(n), order)), shape=(n, n))
    owned_addresses = address[order]
    incidences = []
    for key, begin, end in zip(ids, ptr[:-1], ptr[1:], strict=True):
        rows = owned_addresses[begin:end]
        incidences.append(PortIncidence(key, key, key, "native_coordinate", "signed_native_coordinate",
                                       1, tuple(map(str, rows)), PortBoundary.OPAQUE, native_rows=rows))
    ports = PackedPhysicalPorts(trace, ptr, incidences, carrier_id=carrier_id)
    if xyz is None:
        centers = np.zeros((len(ids), 3))
    else:
        centers = np.add.reduceat(coords[order], ptr[:-1]) / np.diff(ptr)[:, None]
    graph = _graph(blocks, centers, np.logical_or.reduceat(history[order], ptr[:-1]), levels)
    binding = PhysicalGraphBinding(graph, decoder, ports, effort_scale=np.sqrt(blocks.diagonal),
                                   coefficient_scale=np.full(n, 0.01))
    return FullDomainCarrier(binding, blocks, readonly(order), readonly(address), readonly(scale), readonly(coords))
