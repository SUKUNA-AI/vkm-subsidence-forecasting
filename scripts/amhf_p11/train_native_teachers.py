"""Export constrained native-derived teacher cases from pinned accepted operator/state pairs."""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from hashlib import file_digest
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from scipy import linalg, sparse

from vkm_world.representations.world0.global_mechanics import native_operator_digest
from vkm_world.representations.world0.p03_neural import SparseOperatorGraph
from vkm_world.representations.world0.physical_ports import PackedPhysicalPorts, PortBoundary, PortField, PortIncidence
from vkm_world.representations.world0.pse_block import PackedBlockMechanics
from vkm_world.representations.world0.pse_decoder import PhysicalDecoder
from vkm_world.representations.world0.pse_features import FiberLayout, SignedValues
from vkm_world.representations.world0.pse_schema import physical_pse_schema
from vkm_world.representations.world0.structured_pse import PhysicalGraphBinding


AXES = ("ux", "uy", "uz")


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def checked(ref):
    path = Path(ref["path"]).resolve()
    if sha(path) != ref["sha256"]:
        raise ValueError(f"Exact source bytes changed: {path.name}")
    return path


def read(path):
    return json.loads(path.read_bytes())


def native_mesh(source):
    path = checked(source)
    spec = importlib.util.spec_from_file_location("p11_pinned_native_mesh", path)
    module = importlib.util.module_from_spec(spec)
    prior = sys.path.copy()
    try:
        sys.path.insert(0, str(path.parent))
        spec.loader.exec_module(module)
        mesh = module.native()
    finally:
        sys.path[:] = prior
    return mesh["T"].tocsc(), mesh["X"], mesh["D"]


def real_nodes(trace, free, original_d):
    """Only independent XYZ triplets whose trace rows are exact unit columns."""
    prospective = np.flatnonzero(free < trace.shape[1])
    columns = free[prospective]
    one = np.diff(trace.indptr)[columns] == 1
    rows = trace.indptr[columns[one]]
    good = trace.data[rows] == 1.
    address = trace.indices[rows[good]]
    keep = prospective[one][good]
    nodes, slots = np.unique(address // 3, return_inverse=True)
    membership = np.full((len(nodes), 3), -1, dtype=np.int64)
    if np.unique(address).size != len(keep):
        raise ValueError("Nonunique native unit-row addresses")
    membership[slots, address % 3] = keep
    valid = np.all(membership >= 0, axis=1)
    if not np.all(np.isfinite(original_d[membership[valid]]) & (original_d[membership[valid]] > 0.)):
        raise ValueError("The bound coordinate scaling is not invertible")
    return nodes[valid], membership[valid]


def disjoint_regions(matrix, membership, xyz, occupied, *, count, width, rng):
    owner = np.full(matrix.shape[0], -1, dtype=np.int64)
    owner[membership.ravel()] = np.repeat(np.arange(len(membership)), 3)
    blocked = np.array([tuple(point) in occupied for point in xyz])
    output = []
    for seed in rng.permutation(len(membership)):
        if blocked[seed]:
            continue
        visited = {seed}
        queue = deque([seed])
        selected = []
        while queue and len(selected) < width:
            i = queue.popleft()
            selected.append(i)
            addresses = membership[i]
            columns = np.concatenate([matrix.indices[matrix.indptr[j]:matrix.indptr[j+1]] for j in addresses])
            connected = np.unique(owner[columns])
            connected = connected[connected >= 0]
            for other in connected[np.argsort(np.linalg.norm(xyz[connected]-xyz[seed], axis=1))]:
                if not blocked[other] and other not in visited:
                    visited.add(other)
                    queue.append(other)
        if len(selected) == width:
            rows = np.array(selected, dtype=np.int64)
            blocked[rows] = True
            occupied.update(map(tuple, xyz[rows]))
            output.append(rows)
            if len(output) == count:
                return output
    raise ValueError("Enough nonoverlapping exact mechanical neighborhoods are unavailable")


@dataclass(frozen=True)
class NativeCase:
    binding: object
    mechanics: object
    schema: object
    vertices: np.ndarray
    free: np.ndarray
    tetra: np.ndarray
    context: object
    rhs: np.ndarray

    def sample(self, seed):
        frame_id = int(seed % len(self.rhs))
        return self.context, self.rhs[frame_id].copy(), np.empty(0)


def load_native_case(source, levels):
    with np.load(checked(source["native_case"]), allow_pickle=False) as data:
        xyz, raw, a, u, q, rhs = [data[k] for k in ("xyz_m", "raw_rows", "matrix", "U", "Q", "rhs")]
    n = len(raw)
    if n != 3 * len(xyz) or n > 576 or any(x.shape != (n,) for x in (u, q)):
        raise ValueError("Invalid exact native principal support")
    schema = physical_pse_schema()
    matrix = sparse.csr_matrix(a)
    owners = tuple(f"{source['carrier']}:node:{i}" for i in range(len(xyz)))
    widths = 3 * np.arange(len(owners)+1)
    layout = FiberLayout(owners, widths, widths)
    protected = sparse.csr_matrix((np.ones(3), (np.arange(n-3,n), np.arange(3))), shape=(n,3))
    lift = sparse.eye(n, format="csr")
    decoder = PhysicalDecoder(matrix, native_operator_digest(matrix), layout, lift, protected)
    mechanics = PackedBlockMechanics(decoder)
    # An opaque nodal trace retains the qualified displacement and memory
    # coordinates. No contact/tied face or material properties are inferred.
    ports = PackedPhysicalPorts(lift, widths, [
        PortIncidence(f"{key}:opaque", key, key, "native_xyz", "native_xyz",
                      1, AXES, PortBoundary.OPAQUE, native_rows=tuple(map(int, raw[3*i:3*i+3])))
        for i, key in enumerate(owners)
    ], carrier_id=source["carrier"])
    m = len(owners)
    entries = matrix.tocoo()
    algebraic = sparse.csr_matrix((np.ones(entries.nnz, dtype=bool), (entries.row//3, entries.col//3)), shape=(m,m))
    adjacency = algebraic.astype(float) - sparse.eye(m, format="csr")
    graph_operator = sparse.diags(np.asarray(adjacency.sum(axis=1)).ravel()+1.) - adjacency
    empty = sparse.csr_matrix((m,m), dtype=bool)
    graph = SparseOperatorGraph(graph_operator, xyz, coarse_levels=levels,
        row_masks=dict(has_history=np.ones(m, dtype=bool), owned_mechanics=np.ones(m, dtype=bool)),
        edge_kinds=dict(contact_trace=empty, operator_induced=algebraic, shared_native_address=empty,
                        shared_physical_port=empty))
    binding = PhysicalGraphBinding(graph, decoder, ports, effort_scale=np.sqrt(mechanics.diagonal),
                                   coefficient_scale=np.full(n, schema.coordinate_scale_m))
    packet = ports.sample(u, dt_s=source["dt_s"], fields={"memory_trace": PortField.available(q, "m")})
    available = np.ones(n, dtype=bool)
    unknown = SignedValues.unknown(m)
    frame = schema.frame(layout, packet,
        dict(local_U=SignedValues(u,available), local_Q=SignedValues(q,available), shear_modulus=unknown,
             maxwell_rate=unknown, plastic_strain=unknown, damage=unknown))
    return NativeCase(binding, mechanics, schema, xyz, np.arange(n), np.empty((0,4)), frame, rhs)


def make_right_sides(a, xyz, native_u, native_q, count, rng):
    tasks = []
    for i in range(count):
        mode = i % 4
        direction = rng.normal(size=3)
        if mode == 0:
            row = (np.sin(xyz @ direction / 100.)[:, None] * rng.normal(size=3)).ravel()
        elif mode == 1:
            place = xyz[rng.integers(len(xyz))]
            distances = np.linalg.norm(xyz-place, axis=1)
            row = (np.exp(-(distances / max(np.median(distances),1.))**2)[:,None] * direction).ravel()
        elif mode == 2:
            row = rng.choice((-1., 1.), size=3*len(xyz))
        else:
            row = (rng.normal(size=a.shape[0]) + a @ (native_q*1.e-3+native_u*1.e-4)
                   / max(1., np.linalg.norm(a @ native_q)))
        row /= np.linalg.norm(row)
        tasks.append(row * 10.**((i // 4 % 8) * 2 - 6))
    return np.stack(tasks)


def export(program, output):
    document = read(program)
    output.mkdir(parents=True, exist_ok=False)
    trace, coordinates, d_mesh = native_mesh(document["geometry"])
    scope = "EXACT_NATIVE_PRINCIPAL_SYSTEMS_WITH_FIXED_EXTERIOR_MANUFACTURED_LOADS"
    records, used = [], set()
    for spec in document["operators"]:
        archive = read(checked(spec["bank"]))
        if archive["status"] != "SCOPED_PASS" or spec["family"] not in ("B19", "B20"):
            raise ValueError("Native family is outside the authorized pre-origin scope")
        if spec["family"] == "B19":
            entries = next(item["operators"] for item in archive["families"] if item["id"].startswith("B19_"))
        else:
            entries = archive["operators"]
        record = next(item for item in entries if item["dt_s"] == spec["dt_s"])
        matrix = sparse.load_npz(checked(record["matrix"])).tocsr()
        if native_operator_digest(matrix) != record["matrix"]["matrix_digest"]:
            raise ValueError("Original native operator digest changed")
        with np.load(checked(spec["map"]), allow_pickle=False) as mapping:
            free, raw_d = [mapping[name].copy() for name in ("free_raw","D_raw")]
        state = read(checked(spec["post"]))
        if (state["research_cursor"] != int(spec["family"][1:]) or state["clock_s"] >= document["cutoff_s"]
                or not state["status"].startswith("READY_TO_CONTINUE_")):
            raise ValueError("Not an accepted pre-origin physical state")
        with np.load(checked(state["state"]), allow_pickle=False) as fields:
            u, q, d = [fields[f"field_{k}"].copy() for k in ("U","Q","D")]
        if (matrix.shape != (len(free),len(free)) or not np.array_equal(d,raw_d)
                or not np.array_equal(raw_d[:len(d_mesh)],d_mesh)):
            raise ValueError("The native state and principal operator coordinates cannot be tied exactly")
        nodes,membership = real_nodes(trace,free,raw_d[free])
        xyz = coordinates[nodes]
        rng = np.random.default_rng(spec["seed"])
        for i, region in enumerate(disjoint_regions(matrix,membership,xyz,used,count=spec["regions"],
                                                     width=spec["node_width"],rng=rng)):
            index = membership[region].ravel()
            raw = free[index]
            # Named_A A is in scaled coordinates x=U/D.  Fix the entire
            # exterior to zero incremental motion and use physical U locally.
            raw_a = matrix[index][:,index].toarray()
            inv = 1. / raw_d[raw]
            a = raw_a * (inv[:,None] * inv[None,:])
            asymmetry = np.linalg.norm(a-a.T, ord=np.inf) / np.linalg.norm(a, ord=np.inf)
            if asymmetry > 2e-13:
                raise ValueError("The original restricted operator lost its numerical symmetry")
            rhs = make_right_sides(a,xyz[region],u[raw],q[raw],spec["tasks_per_region"],rng)
            eq = 1. / np.sqrt(a.diagonal())
            f = linalg.cho_factor((.5 * (a+a.T)) * (eq[:,None]*eq[None,:]), lower=True, check_finite=False)
            x = linalg.cho_solve(f,(rhs*eq).T,check_finite=False).T*eq
            relative = np.max(np.linalg.norm((a @ x.T).T - rhs,axis=1) / np.linalg.norm(rhs,axis=1))
            if not np.isfinite(relative) or relative > 1e-10:
                raise ValueError("The exact principal numerical teacher failed reapplication")
            payload = output / f"{spec['family']}_{i:02d}.npz"
            np.savez_compressed(payload, xyz_m=xyz[region], raw_rows=raw, matrix=a, U=u[raw], Q=q[raw], rhs=rhs)
            seed = spec["seed"] + (i+1)*1000
            offset = (-seed) % len(rhs)
            records.append(dict(carrier=f"p11:native:{spec['family']}:{i}", family=spec["family"],
                shape=[len(region)], contrast=None, seed=seed, dt_s=spec["dt_s"],
                samples=list(range(seed+offset,seed+offset+len(rhs))),
                native_case=dict(path=str(payload.resolve()),sha256=sha(payload)),
                source_state_sha256=state["state"]["sha256"], full_operator_sha256=record["matrix"]["matrix_digest"],
                max_teacher_residual=float(relative), physical_operator_asymmetry=float(asymmetry),
                sample_family="distinct physically localized principal RHS"))
    result = dict(status="SCOPED_PASS", training_only=True, scope=scope, program_sha256=sha(program), sources=records,
                  no_B23_or_future_physical_or_field_data=True, outer_increment_fixed_to_zero=True,
                  coordinates="pinned exact unit XYZ trace rows and native D congruence",
                  families=sorted({x["family"] for x in records}), rhs_count=sum(len(x["samples"]) for x in records))
    (output / "NATIVE_TEACHERS.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({key:result[key] for key in ("status","rhs_count","families")}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("program",type=Path)
    cli.add_argument("output",type=Path)
    args = cli.parse_args()
    export(args.program,args.output)
