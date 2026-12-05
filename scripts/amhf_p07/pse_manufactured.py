"""Grounded spring carriers for isolated structured PSE qualification."""

import numpy as np
from scipy import sparse

from vkm_world.representations.world0.p03_neural import SparseOperatorGraph
from vkm_world.representations.world0.physical_ports import PackedPhysicalPorts, PortBoundary, PortIncidence
from vkm_world.representations.world0.pse_context import CausalFeatureBinding
from vkm_world.representations.world0.pse_decoder import PhysicalDecoder
from vkm_world.representations.world0.pse_features import PORT_UNITS, FiberLayout, FieldSpec, SignedValues
from vkm_world.representations.world0.solver_capability import matrix_fingerprint
from vkm_world.representations.world0.step_context import StepContext
from vkm_world.representations.world0.structured_pse import PhysicalGraphBinding


FAMILY_SPANS = {
    "serial": 1, "ladder": 2, "looped": 3, "layered": 4,
    "branched": 5, "junction": 6, "cross_layer": 7, "double_bridge": 8,
}


def signed_chain(nodes, seed, family, *, carrier_id, depth=2):
    """Make distinct physical spring incidences with independent mechanical and memory widths."""
    rng = np.random.default_rng(seed)
    span = FAMILY_SPANS[family]
    d_width = rng.integers(2, 4, size=nodes)
    m_width = rng.integers(0, 5, size=nodes)
    ptr = np.r_[0, np.cumsum(d_width)]
    mptr = np.r_[0, np.cumsum(m_width)]
    keys = tuple(f"{carrier_id}:kernel:{index}" for index in range(nodes))
    layout = FiberLayout(keys, ptr, mptr)
    n = ptr[-1] + 1
    pair_source = np.arange(nodes - 1)
    pair_target = pair_source + 1
    if span > 1:
        chord = np.arange(0, max(0, nodes - span), span)
        pair_source = np.r_[pair_source, chord]
        pair_target = np.r_[pair_target, chord + span]
    rank = 1 + np.arange(pair_source.size) % 2
    left = np.ravel(np.column_stack((ptr[pair_source], ptr[pair_source] + 1)))
    right = np.ravel(np.column_stack((ptr[pair_target], ptr[pair_target] + 1)))
    row_mask = np.ravel(np.column_stack((np.ones(rank.size, dtype=bool), rank == 2)))
    as_owned = np.arange(n - 1)
    springs_left = np.r_[as_owned, left[row_mask]]
    springs_right = np.r_[as_owned + 1, right[row_mask]]
    strength = rng.uniform(0.5, 2.0, size=springs_left.size) * (1. + 0.1 * span)
    spring_ids = np.arange(len(strength))
    incidence = sparse.csr_matrix((np.r_[np.ones(len(strength)), -np.ones(len(strength))],
                                  (np.r_[spring_ids, spring_ids], np.r_[springs_left, springs_right])),
                                 shape=(len(strength), n))
    ground = 0.2 + 0.1 * rng.random(n)
    matrix = (incidence.T @ sparse.diags(strength) @ incidence + sparse.diags(ground)).tocsr()
    matrix.sum_duplicates()
    matrix.sort_indices()
    lift = sparse.eye(n, n - 1, format="csr")
    protected = sparse.csr_matrix(np.column_stack((np.ones(n), np.linspace(-1., 1., n))))
    decoder = PhysicalDecoder(matrix, matrix_fingerprint(matrix), layout, lift, protected)
    port_keys, port_addresses = [], []
    for pair, (src, dst, width) in enumerate(zip(pair_source, pair_target, rank, strict=True)):
        for owner, side in ((src, 1), (dst, -1)):
            addresses = tuple(map(int, np.arange(ptr[owner], ptr[owner] + width)))
            port_addresses.extend(addresses)
            port_keys.append(PortIncidence(
                f"{carrier_id}:port:{pair}", keys[owner], f"manufactured-surface:{pair}",
                "declared-primal-axes", f"oriented-interface:{pair}", side,
                ("normal", "tangent")[:width], PortBoundary.TIED, native_rows=addresses,
            ))
    offsets = np.r_[0, np.cumsum(np.repeat(rank, 2))]
    trace = sparse.csr_matrix((np.ones(len(port_addresses)), (np.arange(len(port_addresses)), port_addresses)),
                              shape=(len(port_addresses), n))
    ports = PackedPhysicalPorts(trace, offsets, port_keys, carrier_id=carrier_id)
    graph_rows = np.r_[pair_source, pair_target]
    graph_cols = np.r_[pair_target, pair_source]
    kinds = sparse.csr_matrix((np.ones(graph_rows.size, dtype=bool), (graph_rows, graph_cols)), shape=(nodes, nodes))
    kappa = sparse.csr_matrix((np.ones(graph_rows.size), (graph_rows, graph_cols)), shape=(nodes, nodes))
    representative = sparse.diags(np.asarray(kappa.sum(axis=1)).ravel() + 1.) - kappa
    pos = np.column_stack((np.arange(nodes), np.zeros((nodes, 2))))
    graph = SparseOperatorGraph(representative, pos, coarse_levels=depth,
                                edge_kinds={"shared_physical_port": kinds})
    bound = PhysicalGraphBinding(graph, decoder, ports, effort_scale=np.sqrt(matrix.diagonal()[:-1]),
                                coefficient_scale=np.full(n - 1, 0.04))
    specs = tuple(FieldSpec(name, "port", "port", unit, 1.) for name, unit in PORT_UNITS.items()) + (
        FieldSpec("local_U", "mechanical", "kinematic", "m", 1.),
        FieldSpec("local_Q", "memory", "hereditary", "m", 1.),
        FieldSpec("grounding", "kernel", "operator", "1", 1.),
        FieldSpec("local_energy", "kernel", "energy", "J", 1.),
        FieldSpec("local_goal", "mechanical", "goal", "1", 1.),
    )
    memory_axis = np.repeat(ptr[:-1], m_width)
    confidence = np.ones(nodes, dtype=bool)

    def fields(context, u, q):
        return {
            "local_U": SignedValues(u[:-1], np.ones(n - 1, dtype=bool)),
            "local_Q": SignedValues(context.parent_fields["BRANCH_Q"], np.ones(len(memory_axis), dtype=bool)),
            "grounding": SignedValues(ground[ptr[:-1]], confidence),
            "local_energy": SignedValues.unknown(nodes),
            "local_goal": SignedValues.unknown(n - 1),
        }

    causal = CausalFeatureBinding(bound, specs, np.arange(n), recipe_sha256=decoder.operator_sha256,
                                  dt_s=8, local_fields=fields,
                                  port_memory=lambda context, q: ports.gather(q))
    return bound, specs, causal


def case_state(bound, causal, seed):
    """A manufactured current parent plus an exact compatible original-system RHS."""
    rng = np.random.default_rng(seed)
    dim = bound.decoder.matrix.shape[0]
    x = np.arange(dim, dtype=np.float64) / max(dim - 1, 1)
    q_start = 0.1 * rng.normal(size=dim)
    u = 0.15 * np.sin(rng.uniform(1., 5.) * x + rng.uniform(-np.pi, np.pi))
    earlier = u + rng.uniform(-0.15, 0.15, size=dim)
    h = rng.uniform(0.1, 3.)
    a = np.exp(-h)
    b = 1. + np.expm1(-h) / h
    q = a * q_start - np.expm1(-h) * earlier + b * (u - earlier)
    layout = bound.decoder.layout
    axis = np.repeat(layout.d_ptr[:-1], layout.m_i)
    local_h = rng.uniform(0.1, 3., size=len(axis))
    decay = np.exp(-local_h)
    beta = 1. + np.expm1(-local_h) / local_h
    branches = (decay * rng.normal(size=len(axis)) * 0.1 - np.expm1(-local_h) * earlier[axis]
                + beta * (u[axis] - earlier[axis]))
    teacher = 0.06 * np.cos(rng.uniform(0.4, 8.) * x + rng.uniform(-np.pi, np.pi)) + 0.1 * q
    teacher += 0.008 * rng.normal(size=dim)
    context = StepContext("FULL", 0, 8, bound.decoder.operator_sha256, bound.decoder.operator_sha256,
                          0, {"U": u, "Q": q, "D": np.ones(dim), "BRANCH_Q": branches})
    return causal(context), bound.decoder.matrix @ teacher, teacher
