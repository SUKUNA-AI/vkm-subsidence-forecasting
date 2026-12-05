"""Read back physical B19/B20/B23 ports from a private pinned bind, without history replay."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy import sparse
from scipy.io import loadmat

from vkm_world.representations.world0.physical_port_io import read_signed_packet, write_signed_packet
from vkm_world.representations.world0.physical_ports import PackedPhysicalPorts, PortBoundary, PortField, PortIncidence


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source(ref):
    path = Path(ref["path"])
    if sha(path) != ref["sha256"]:
        raise ValueError(f"Native input differs from its pin: {path.name}")
    return path


def pin(path):
    path = Path(path)
    return dict(path=str(path), sha256=sha(path), bytes=path.stat().st_size)


def require(condition, label):
    if not condition:
        raise ValueError(label)


def csr(path):
    if path.suffix == ".mat":
        return loadmat(path, variable_names=["A"])["A"].tocsr()
    return sparse.load_npz(path).tocsr()


def state(path):
    with np.load(path, allow_pickle=False) as data:
        raw = {name: data[f"field_{name}"] for name in ("U", "Q", "D", "active_global")}
    require(all(x.shape == raw["D"].shape and np.isfinite(x).all() for x in raw.values())
            and np.all(raw["D"] > 0), "Native state axes or scales have changed")
    return raw


def b19(paths):
    owner = read(paths["ownership"])
    report = read(paths["b19_static"])["groups"]["B19"]
    with np.load(paths["b19_static_payload"], allow_pickle=False) as raw:
        ports = raw["B19_raw_ports_0"]
        source_scale = raw["B19_source_scale"]
        legacy_axes = raw["B19_global_port"] - 1
    require(np.array_equal(ports, owner["B19"]["raw_support"]) and
            np.array_equal(ports, report["raw_ports_0"]), "B19 signed-cut port provenance mismatch")
    initial = state(paths["b19_state"])
    active = np.flatnonzero(initial["active_global"])
    at = np.searchsorted(active, ports)
    require(np.array_equal(active[at], ports), "B19 signed port leaves the exact active carrier")
    require(not any(report["cohort_port_intersections"].values()), "B19 cut touches declared installed cohort")
    ratios = initial["D"][ports] / source_scale
    cut = loadmat(paths["b19_cut"], squeeze_me=True, variable_names=["DeltaK", "DeltaS", "DeltaM", "DeltaF"])
    delta = cut["DeltaK"] * ratios[:, None] * ratios
    from_previous = sparse.load_npz(paths["b19_signed_K"]).tocsr()[ports, :][:, ports].toarray()
    err = np.linalg.norm(delta + from_previous) / np.linalg.norm(from_previous)
    require(err <= 5e-12 and not np.count_nonzero(cut["DeltaS"]), "B19 cut left its qualified stiffness/memory scope")
    labels = tuple(f"{'xyz'[axis % 3]}@{index}" for index, axis in zip(ports, legacy_axes, strict=True))
    entry = PortIncidence("b19:signed-cut", "b19:source-atoms", "b19:scoped-cut",
                          "b19:current-active-diagonal-scale", "native-joint-component-frame", 1,
                          labels, PortBoundary.OPAQUE, native_rows=tuple(ports))
    mapper = sparse.csr_matrix((initial["D"][ports], (np.arange(len(at)), at)), shape=(len(ports), len(active)))
    result = dict(incidences=[entry], raw_ports=ports, map=mapper, state=initial, active=active,
                  detail=dict(atoms=report["source_atoms"], physically_distinct_owned_interiors=0, opaque_dof=len(active),
                              signed_delta_identity=float(err), scoped_cut_no_owned_condensable_volume=True,
                              cut_source_force_is_not_actual_interface_effort=True, installed_cohort_intersections=False))
    return result


def wedges(paths, label):
    scope = read(paths["b23_wedge_scoped"])
    intervals = read(paths["b20_previous_scope"])
    by_prism = {row["prism_0"]: row for row in scope["owned_prisms"]}
    chosen = sorted(by_prism) if label=="b23" else sorted(row["prism_0"] for row in intervals["patches"])
    first = state(paths[label+"_state"])
    with np.load(paths["b20_free" if label=="b20" else "b23_axes"], allow_pickle=False) as saved:
        free = saved["free_raw_0" if label=="b20" else "free_raw"]
    P = csr(paths[label+"_constraint"])
    A = csr(paths[label+"_operator"])
    require(A.shape == (len(free), len(free)) and P.shape == (len(first["D"]), len(free)),
            "Native constraint/operator axes changed")
    require(np.all(first["active_global"][free] > 0) and np.array_equal(free, np.unique(free)),
            "Free axis leaves the original state carrier")
    own = np.concatenate([np.asarray(by_prism[key]["eliminated_free"], dtype=np.int64) for key in chosen])
    native = np.concatenate([np.asarray(by_prism[key]["eliminated_raw"], dtype=np.int64) for key in chosen])
    require(len(np.unique(own)) == len(own) and np.array_equal(native, free[own]),
            "WEDGE ownership overlaps or changes original raw/free identities")
    offsets = np.r_[0, np.cumsum([len(by_prism[key]["eliminated_free"]) for key in chosen])]
    which = np.repeat(np.arange(len(chosen)), np.diff(offsets))
    internal = A[own, :][:, own].tocoo()
    require(not internal.nnz or not np.any(internal.data[which[internal.row] != which[internal.col]] != 0),
            "Interiors previously assigned to disjoint owners now couple")
    outside = np.setdiff1d(np.arange(A.shape[0]), own)
    template = P[:, own].tocoo()
    require(template.nnz == len(own) and np.all(template.data == 1.)
            and np.array_equal(template.row, free[own[template.col]]), "A WEDGE interior now enters a foreign constraint")
    packed = []
    data = []
    free_by = []
    for k, owner in enumerate(chosen):
        ids = own[offsets[k]:offsets[k + 1]]
        cross = A[ids, :][:, outside]
        field = outside[np.unique(cross.nonzero()[1])]
        rows = free[field]
        premise = by_prism[owner]
        require(len(rows) > 0 and np.all(np.isin(rows, premise["trace_raw"])),
                "Native algebraic coupling leaves signed geometric trace")
        free_by.append(field)
        labels = tuple(f"coefficient@{i}" for i in rows)
        packed.append(PortIncidence(f"{label}:wedge-{owner}:trace", f"{label}:wedge-{owner}",
                                   f"source-wedge:{owner}", f"{label}:native-p1-diagonal-scale",
                                   "native-signed-displacement-axes", 1, labels,
                                   PortBoundary.OPAQUE, native_rows=tuple(rows)))
        data.append(rows)
    raw = np.concatenate(data)
    trace = P[raw, :].multiply(first["D"][raw, None]).tocsr()
    union = np.unique(np.concatenate(free_by))
    expected = {"b20": (7, 63, 126), "b23": (182, 2979, 3276)}
    require((len(chosen), len(own), len(raw)) == expected[label], "Known WEDGE port cardinality changed")
    if label=="b23":
        require(len(union)==846, "Native B23 expected 846 distinct retained trace coordinates")
        half = csr(paths["b23_half"])
        require(half.shape == A.shape, "B23 half step changed original support")
        for k, expected_group in enumerate(free_by):
            group = own[offsets[k]:offsets[k+1]]
            actual = outside[np.unique(half[group, :][:, outside].nonzero()[1])]
            require(np.array_equal(actual, expected_group), "Half-step B23 port incidence differs")
    result = dict(
        incidences=packed, raw_ports=raw, map=trace, state=first, active=free,
        groups=tuple(free_by), interior=own, partial_offsets=offsets,
        detail=dict(physically_distinct_owned_interiors=len(own), opaque_dof=len(free)-len(own),
                    unique_free_port_rows=len(union), exact_individual_prism_support=True,
                    declared_geometry_and_qualification_not_inferred_from_sparse_values=True,
                    actual_integrated_interface_effort_unavailable=True, actual_quadrature_unavailable=True))
    return result


def run_case(label, inputs, paths, output, config):
    r = b19(paths) if label=="b19" else wedges(paths, label)
    prior = r["state"]
    ids = r["active"]
    raw = r["raw_ports"]
    n = len(raw)
    offsets = np.r_[0,np.cumsum([len(x.row_labels) for x in r["incidences"]])].astype(np.int64)
    key = f"{label}-fixed-native:" + inputs["sources"][label+"_state"]["sha256"]
    p = PackedPhysicalPorts(r["map"], offsets, r["incidences"], carrier_id=key)
    # Archived Q is a full material-memory carrier. Read the evidenced raw trace
    # directly: an affine part may lie outside the displacement prolongation.
    memory = PortField.available(prior["Q"][raw], "m")
    u = prior["U"][ids] / prior["D"][ids]
    packet = p.sample(u, fields={"memory_trace": memory})
    numerical_error = np.max(np.abs(packet.fields["displacement"].values-prior["U"][raw]))
    require(numerical_error <= config["native_displacement_abs_m"], "Native packet failed raw displacement binding")
    rng = np.random.default_rng(config["seed"])
    u_test = rng.standard_normal(len(u))
    f_test = rng.standard_normal(n)
    work_a = f_test @ p.gather(u_test)
    work_b = p.scatter_dual(f_test) @ u_test
    work = abs(work_a-work_b) / max(1., abs(work_a), abs(work_b))
    require(work <= config["work_rel"], "Ragged native covector transpose lost virtual work")
    archive = output/f"{label.upper()}_SIGNED_PORTS.npz"
    write_signed_packet(archive, packet)
    reopened = read_signed_packet(archive)
    require(reopened.map_id == packet.map_id and
            all(np.array_equal(v.values, reopened.fields[k].values, equal_nan=True)
                for k,v in packet.fields.items()), "Stored authoritative packet failed cold readback")
    holdout = label=="b23"
    return dict(packet=pin(archive), map_id=p.map_id, incidence_count=len(p.incidences), position_count=n,
                carrier_coordinate_count=p.trace.shape[1], max_displacement_defect_m=float(numerical_error),
                virtual_work_relative=float(work), state=inputs["sources"][label+"_state"],
                stage=inputs["cases"][label], training_eligible=not holdout,
                pre_origin_qualified=not holdout, authoritative_raw_port_vector_retained=True,
                work_scope="FP64 native kinematic gather and transpose dual on planted integrated covector",
                spatial_law_inference=False, source_quantity_availability={k:bool(q.valid.any()) for k,q in packet.fields.items()},
                **r["detail"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binding", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    binding = read(options.binding)
    paths = {key:source(value) for key,value in binding["sources"].items()}
    cfg = read(source(binding["program"]))
    grant = read(source(binding["owner_grant"]))
    require(grant["status"]=="EFFECTIVE" and grant["campaign"]=="P07", "Missing owner-granted P07 scope")
    options.output.mkdir(parents=True, exist_ok=False)
    report = dict(status="RUNNING", binding=pin(options.binding), implementation=pin(__file__),
                  records={}, training_created=False, calendar_write=False)
    started = time.perf_counter()
    for label in ("b19", "b20", "b23"):
        report["records"][label]=run_case(label,binding,paths,options.output,cfg)
        (options.output/"RESUME.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    report.update(status="READY_FOR_REVIEW", wall_seconds=time.perf_counter()-started)
    (options.output/"NATIVE_PORT_RECEIPT.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),
                                                          encoding="utf-8")
    (options.output/"RESUME.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")


if __name__=="__main__":
    main()
