"""Read back exact B23 mechanical port maps separately from the ALGB graph."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.linalg import eigvalsh

from train_fixed_coarse import checked, load_operator, ref, save_json


def relative_error(left, right):
    left = np.asarray(left)
    right = np.asarray(right)
    delta = np.linalg.norm(left - right, ord=np.inf)
    scale = max(np.linalg.norm(left, ord=np.inf), np.linalg.norm(right, ord=np.inf),
                np.finfo(np.float64).tiny)
    return float(delta / scale)


def block_rotation(raw_rows):
    """Apply a common orthogonal frame on complete physical x/y/z triplets."""
    angle = np.pi / 6
    cosine, sine = np.cos(angle), np.sin(angle)
    rotation3 = np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])
    transform = sparse.eye(len(raw_rows), format="lil")
    raw_node = raw_rows // 3
    nodes, sizes = np.unique(raw_node, return_counts=True)
    full_frames = nodes[sizes == 3]
    for node in full_frames:
        ids = np.flatnonzero(raw_node == node)
        if not np.array_equal(raw_rows[ids] % 3, np.arange(3)):
            raise ValueError("Invalid x/y/z ordering for a complete mechanical port")
        transform[np.ix_(ids, ids)] = rotation3
    if not len(full_frames):
        raise ValueError("Physical rotation control lacked complete mechanical frames")
    return transform.tocsr(), len(full_frames)


def physical_bridge(p, graph, free_raw):
    expected_digest = graph["native_operator"]["matrix_digest"]
    blocks = graph["graphs"]["blocks"]
    port = np.unique(np.concatenate([row["retained_coupling_ports_free"] for row in blocks]))
    inner = np.concatenate([row["interior_free"] for row in blocks])
    if (len(blocks) != graph["n_physical_microkernels"]
            or len(port) != graph["n_shared_exterior_ports"]
            or len(np.unique(inner)) != graph["n_physical_interiors"]
            or np.intersect1d(port, inner).size):
        raise ValueError("Physical graph support and declared ownership differ")
    for row in blocks:
        if (not row["basis_independent"] or row["material_card_index_0"] < 0
                or not np.array_equal(free_raw[row["interior_free"]], row["interior_raw"])
                or not np.array_equal(free_raw[row["retained_coupling_ports_free"]],
                                      row["retained_coupling_ports_raw"])):
            raise ValueError("A physical block changed material identity or native coordinates")
    raw = free_raw[port]
    if np.any(np.diff(raw) <= 0):
        raise ValueError("Qualified scoped mechanical ports lost monotone raw addressing")
    trace = p[raw, :].tocsr()
    expected = sparse.csr_matrix((np.ones(port.size), (np.arange(port.size), port)), shape=trace.shape)
    if (trace != expected).nnz:
        raise ValueError("Physical retained-DOF trace differs from the native prolongation")
    return dict(graph_id=expected_digest, trace=trace, ports=port, raw=raw, interior=inner)


@dataclass(frozen=True)
class ScopedKernelGraph:
    """A proposal view of the existing D05 kernel and physical trace support."""

    graph: object
    lift: sparse.csr_matrix
    packed_ports: object

    def restrict_effort(self, native_vector):
        native_vector = np.asarray(native_vector, dtype=np.float64)
        if native_vector.shape != (self.lift.shape[0],) or not np.isfinite(native_vector).all():
            raise ValueError("Physical feature is outside the original constrained coordinate support")
        return self.lift.T @ native_vector

    def propose(self, model, residual, *, installed_load, history_load, prior_displacement, prior_memory):
        fields = dict(
            installed_load=self.restrict_effort(installed_load),
            history_load=self.restrict_effort(history_load),
            port_displacement=self.packed_ports.rms(self.packed_ports.gather(prior_displacement)),
            port_memory=self.packed_ports.rms(self.packed_ports.gather(prior_memory)),
            port_width=self.packed_ports.widths,
        )
        correction = model.propose(self.graph, self.restrict_effort(residual), fields=fields)
        return self.lift @ correction


def kernel_graph(p, graph, free_raw, original, contact_rows, *, coarse_levels=2):
    """Bind the physical ownership, exact port incidences and a sparse trial subspace."""
    from vkm_world.representations.world0.p03_neural import PackedPortMap, SparseOperatorGraph

    bridge = physical_bridge(p, graph, free_raw)
    blocks = graph["graphs"]["blocks"]
    size = len(free_raw)
    if original.shape != (size, size) or p.shape[1] != size:
        raise ValueError("Original operator and native trace carrier differ")
    contact_rows = np.asarray(contact_rows)
    if contact_rows.ndim != 1 or contact_rows.dtype.kind not in "iu" or np.any(contact_rows < 0) or np.any(contact_rows >= size):
        raise ValueError("Invalid constrained contact addresses")
    contact = np.zeros(size, dtype=bool)
    contact[contact_rows] = True
    exterior = np.setdiff1d(np.arange(size), bridge["interior"])

    # Ownership and every port incidence are checked on the current original matrix,
    # including a separately bound half-step operator if supplied by the caller.
    inner_owner = np.repeat(np.arange(len(blocks)), [len(row["interior_free"]) for row in blocks])
    inside = original[bridge["interior"], :][:, bridge["interior"]].tocoo()
    if np.any(inside.data[inner_owner[inside.row] != inner_owner[inside.col]] != 0):
        raise ValueError("Original matrix joins supposedly independent D05 interiors")
    port_groups = []
    raw_port_groups = []
    proposal_supports = []
    for block in blocks:
        inner = np.asarray(block["interior_free"], dtype=np.int64)
        cross = original[inner, :][:, exterior].tocsr()
        cross.eliminate_zeros()
        ports = np.asarray(block["retained_coupling_ports_free"], dtype=np.int64)
        if not len(ports) or not np.array_equal(exterior[np.unique(cross.indices)], ports):
            raise ValueError("Physical port incidences differ from the current native tangent")
        port_groups.append(ports)
        raw_port_groups.append(np.asarray(block["retained_coupling_ports_raw"], dtype=np.int64))
        proposal_supports.append(np.concatenate((inner, ports)))

    offsets = np.concatenate(([0], np.cumsum([len(group) for group in port_groups])))
    raw_ports = np.concatenate(raw_port_groups)
    packed = PackedPortMap(p[raw_ports, :], offsets)
    if packed.trace.shape[0] != graph["n_port_incidences"]:
        raise ValueError("Physical port incidence count differs from the native graph pin")

    # One deterministic numerical proposal direction per physical kernel.
    # Complete authoritative fields and all original couplings remain in the corrector.
    dofs = np.concatenate(proposal_supports)
    nodes = np.repeat(np.arange(len(blocks)), [len(group) for group in proposal_supports])
    diagonal = original.diagonal()
    if np.any(diagonal <= 0.) or not np.isfinite(diagonal).all():
        raise ValueError("Invalid native diagonal for the trial subspace")
    incidence = np.bincount(dofs, minlength=size)
    weights = 1. / np.sqrt(diagonal[dofs]) / incidence[dofs]
    lift = sparse.csr_matrix((weights, (dofs, nodes)), shape=(size, len(blocks)))
    reduced = (lift.T @ original @ lift).tocsr()
    reduced.eliminate_zeros()

    pairs = {}
    for node, ports in enumerate(port_groups):
        for port in ports:
            pairs.setdefault(int(port), []).append(node)
    expected_edges = {}
    for port, members in pairs.items():
        for i, source in enumerate(members):
            for dest in members[i + 1:]:
                expected_edges.setdefault((source, dest), set()).add(port)
    declared_edges = {
        (row["source"], row["target"]): set(row["shared_free"]) for row in graph["graphs"]["edges"]
    }
    if (expected_edges != declared_edges or len(declared_edges) != len(graph["graphs"]["edges"])
            or len(declared_edges) != graph["n_prism_pairs_with_shared_coupling"]):
        raise ValueError("D05 message edges differ from the repeated native port addresses")

    def edge_mask(edges):
        endpoints = np.asarray(list(edges), dtype=np.int64).reshape(-1, 2)
        rows, cols = np.concatenate((endpoints, endpoints[:, ::-1])).T
        return sparse.csr_matrix((np.ones(rows.size, dtype=bool), (rows, cols)), shape=reduced.shape)

    induced = reduced != 0.
    induced = induced.maximum(induced.T)
    shared = edge_mask(expected_edges)
    active_contact = edge_mask(edge for edge, ports in expected_edges.items() if contact[list(ports)].any())
    position = np.asarray([block["parent_centroid_m"] for block in blocks], dtype=np.float64)
    material = np.asarray([block["material_card_index_0"] for block in blocks], dtype=np.int64)
    free_mask = np.zeros(p.shape[0], dtype=bool)
    free_mask[free_raw] = True
    traces = [np.asarray(block["original_layout_trace_raw"], dtype=np.int64) for block in blocks]
    if any(np.any(rows < 0) or np.any(rows >= p.shape[0]) for rows in traces):
        raise ValueError("Declared physical trace is outside the native coordinates")
    row_masks = {f"material_card_{card}": material == card for card in np.unique(material)}
    row_masks.update(
        hereditary=np.asarray([block["has_hereditary_storage"] for block in blocks], dtype=bool),
        retained_contact=np.asarray([contact[rows].any() for rows in port_groups]),
        constrained_trace=np.asarray([(~free_mask[rows]).any() for rows in traces]),
    )
    view = SparseOperatorGraph(
        reduced, position, native_dofs=np.asarray([block["prism_0"] for block in blocks], dtype=np.int64),
        coarse_levels=coarse_levels, row_masks=row_masks,
        message_support=shared.maximum(induced),
        edge_kinds=dict(shared_physical_port=shared, operator_induced=induced, contact_trace=active_contact),
    )
    return ScopedKernelGraph(view, lift, packed)


def verify_port_bridge(p, trace, raw, original, working, seed):
    rng = np.random.default_rng(seed)
    q = rng.standard_normal((p.shape[1], 6))
    f = rng.standard_normal((trace.shape[0], 5))
    scale = 1.0 / np.sqrt(original.diagonal())
    w = sparse.diags(scale, format="csr")
    rotation, complete_triplets = block_rotation(raw)
    tests = []
    for rank in (2, 4, 6):
        vectors = q[:, :rank]
        physical = p @ (w @ vectors)
        signature = trace @ (w @ vectors)
        bridge = trace @ w
        work = f.T @ signature
        dual = (bridge.T @ f).T @ vectors
        rotated = (rotation @ f).T @ (rotation @ signature)
        metric = signature.T @ signature
        eigenvalues = eigvalsh((metric + metric.T) * 0.5)
        reference = (w @ vectors).T @ (original @ (w @ vectors))
        equilibrated = vectors.T @ (working @ vectors)
        tests.append(dict(rank=rank, trace_vs_p=relative_error(signature, physical[raw]),
                          work=relative_error(work, dual), rotated_work=relative_error(work, rotated),
                          metric_symmetry=relative_error(metric, metric.T),
                          minimum_metric_eigenvalue=float(eigenvalues[0]),
                          congruence_energy=relative_error(reference, equilibrated)))
    ceiling = 5e-12
    if any(max(row[key] for key in ("trace_vs_p", "work", "rotated_work",
                                    "metric_symmetry", "congruence_energy")) > ceiling
           or row["minimum_metric_eigenvalue"] < 0 for row in tests):
        raise ValueError("Port work, metric, lifted coordinates or energy check failed")
    return dict(seed=seed, acceptance_ceiling=ceiling, rotated_frames=complete_triplets, tests=tests)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--recipe-sha", required=True)
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--graph-sha", required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--bank-sha", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for path, digest in ((args.recipe, args.recipe_sha), (args.graph, args.graph_sha),
                         (args.bank, args.bank_sha)):
        checked(dict(path=str(path), sha256=digest))
    bank = json.loads(args.bank.read_bytes())
    recipe = json.loads(args.recipe.read_bytes())
    graph = json.loads(args.graph.read_bytes())
    item = recipe["operators"][recipe["partition_reference"]]
    if (graph["native_operator"]["matrix_digest"] != item["matrix"]["matrix_digest"]
            or graph["operator_identity"] != bank["native_operator_sha256"]
            or bank["geometry"] != recipe["geometry"]
            or graph["source_date_clock_s"] != recipe["origin_clock_s"]):
        raise ValueError("Exact graph/operator/geometry/time bridge is not established")
    p = sparse.load_npz(checked(bank["pins"]["P_NATIVE_CSR"])).tocsr()
    with np.load(checked(bank["pins"]["ALGB_VECTORS"]), allow_pickle=False) as vectors:
        free_raw = vectors["free_raw"]
    original = sparse.load_npz(checked(item["matrix"])).tocsr()
    working, _ = load_operator(item)
    ports = physical_bridge(p, graph, free_raw)
    evidence = verify_port_bridge(p, ports["trace"], ports["raw"], original, working, 501901)
    result = dict(task="E19", status="SCOPED_PASS", scope="B23_SCOPED_PHYSICAL_PORTS_AND_FIXED_ALGB_BRIDGE",
                  source=ref(Path(__file__)), recipe=ref(args.recipe), graph=ref(args.graph), bank=ref(args.bank),
                  matrix=item["matrix"], prolongation=bank["pins"]["P_NATIVE_CSR"],
                  physical_interior=len(ports["interior"]), physical_ports=len(ports["ports"]),
                  opaque_exterior=graph["n_opaque_exterior"], total_operator_dofs=original.shape[0],
                  qualified_tasks=["trace", "adjoint work", "rotation", "positive trace metric", "rank change",
                                   "equilibrated-to-native energy"],
                  full_physical_graph=False, latent_used_to_define_physical_trace=False,
                  independent_reduction_accuracy_claim=False, physical_state_modified=False,
                  B24_transport_status="CONDITIONAL_TEST_ONLY_PENDING_FROZEN_CANDIDATE_AND_EXACT_TARGET_BINDING",
                  post_origin_state_payload_read=False, field_observation_read=False, evidence=evidence)
    save_json(args.output, result)
    print(json.dumps(ref(args.output)))


if __name__ == "__main__":
    main()
