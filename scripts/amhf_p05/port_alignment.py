"""Read back exact B23 mechanical port maps separately from the ALGB graph."""

import argparse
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
