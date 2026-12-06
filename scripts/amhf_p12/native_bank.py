"""Bind independent pre-origin full native systems and stream their numerical tasks."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
import json

import numpy as np
from scipy import sparse
from scipy.io import loadmat

from scripts.amhf_p11.train_native_teachers import checked, native_mesh, read, sha
from vkm_world.representations.world0.global_mechanics import native_operator_digest
from vkm_world.representations.world0.native_factor_batch import NativeFactorBatch
from vkm_world.representations.world0.solver_capability import CholeskyBinding, classify


SCHEMA = "vkm.amhf.p12.full-native-bank/1"
CUTOFF = 2240589600
FAMILY_GROUP = {"B08": "B08_RETAINED", "B18": "B18_B19_COMMON", "B19": "B18_B19_COMMON", "B20": "B20_RETAINED"}


def pin(path):
    return {"path": str(Path(path).resolve()), "sha256": sha(path)}


def put(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def carrier_xyz(trace, raw, coordinates, matrix):
    """Use geometric centroids of the original lift; tag inferred layout centroids."""
    inherited = np.flatnonzero(raw < trace.shape[1])
    lift = abs(trace[:, raw[inherited]])
    weights = np.asarray(lift.sum(axis=0)).ravel()
    physical = weights > 0
    xyz = np.zeros((len(raw), 3))
    xyz[inherited[physical]] = (lift[:, physical].T @ np.repeat(coordinates, 3, axis=0)) / weights[physical, None]
    known = np.zeros(len(raw), dtype=bool)
    known[inherited[physical]] = True
    located = known.copy()
    while not located.all():
        # These centroids guide clustering and wave sampling only. The restored
        # direction remains a native operator coordinate with its exact address.
        coupling = abs(matrix[~located, :][:, located])
        weight = np.asarray(coupling.sum(axis=1)).ravel()
        attached = weight > 0
        if not np.any(attached):
            raise ValueError("Isolated restored coordinate lacks a geometric anchor")
        rows = np.flatnonzero(~located)[attached]
        xyz[rows] = (coupling[attached] @ xyz[located]) / weight[attached, None]
        located[rows] = True
    return xyz, known


def factor_witness(matrix, record):
    ref = record["source"]["RESTART_CHOLESKY.mat"]
    data = loadmat(checked(ref), squeeze_me=True, spmatrix=True, variable_names=("L", "d", "p"))
    lower, order, scale = data["L"].tocsc(), data["p"] - 1, data["d"]
    factor = NativeFactorBatch(lower, order, scale, compact=True)
    ordered_scale = scale[order]
    rng = np.random.default_rng(116903)
    defects = []
    for _ in range(3):
        sample = rng.normal(size=matrix.shape[0])
        vector = np.empty_like(sample)
        vector[order] = ordered_scale * sample
        expected = ordered_scale * (matrix @ vector)[order]
        applied = lower @ (lower.T @ sample)
        defects.append(float(np.linalg.norm(applied - expected) / np.linalg.norm(expected)))
    minimum = float(np.min(factor.diagonal))
    if max(defects) > 1e-11 or minimum <= 0:
        raise ValueError("Original native matrix and Cholesky congruence disagree")
    return factor, minimum, defects


def pattern(xyz, raw, u, q, seed, index):
    rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
    length = max(float(np.max(np.ptp(xyz, axis=0))), 1.)
    angle = rng.normal(size=3)
    phase = rng.uniform(-np.pi, np.pi)
    if index % 4 == 0:
        value = np.sin((xyz @ angle) / length * rng.uniform(2., 9.) + phase) * rng.normal(size=3)[raw % 3]
    elif index % 4 == 1:
        distance = np.linalg.norm(xyz - xyz[rng.integers(len(xyz))], axis=1)
        value = np.exp(-(distance / (length * rng.uniform(.04, .2)))**2) * rng.choice((-1., 1.), size=3)[raw % 3]
    elif index % 4 == 2:
        value = rng.choice((-1., 1.), size=len(raw))
    else:
        scale = max(float(np.max(np.abs(u))), float(np.max(np.abs(q))), 1e-20)
        value = np.sin((xyz @ angle) / length * 11. + phase) + (u - q) / scale
    return value * (10. ** ((index // 4) % 4 - 2) / np.linalg.norm(value))


@dataclass(frozen=True)
class NativeFamily:
    record: dict
    matrix: sparse.csr_matrix
    raw_addresses: np.ndarray
    coordinate_scale: np.ndarray
    xyz: np.ndarray
    U: np.ndarray
    Q: np.ndarray
    goals: np.ndarray
    protected: sparse.csr_matrix
    direct_rhs: np.ndarray
    direct_solution: np.ndarray
    diagonal_scale: np.ndarray
    capability: object

    @property
    def task_count(self):
        return self.record["tasks"]

    @property
    def dt_s(self):
        return self.record["dt_s"]

    def sample(self, index):
        if not 0 <= index < self.task_count:
            raise IndexError("RHS index outside the bound native family")
        if index < len(self.direct_rhs):
            return self.direct_rhs[index].copy(), self.direct_solution[index].copy()
        # d is prescribed in scaled solver coordinates. A*d is the exactly
        # compatible load on the original constrained system.
        profile = pattern(self.xyz, self.raw_addresses, self.U, self.Q, self.record["seed"], index)
        target = self.diagonal_scale * profile
        return self.matrix @ target, target


def load_family(path, split):
    path = Path(path).resolve()
    doc = read(path)
    if doc.get("schema") != SCHEMA or split not in ("train", "dev", "independent"):
        raise ValueError("Use a registered P12 pre-origin split")
    groups = {}
    for row in doc["families"]:
        family = FAMILY_GROUP.get(row["family"])
        if family is None or row["clock_s"] >= CUTOFF or groups.setdefault(family, row["split"]) != row["split"]:
            raise ValueError("A source family crosses a physical split or origin")
    for row in doc["families"]:
        if row["split"] != split:
            continue
        pin_path = path.parent / row["payload"]["name"]
        if sha(pin_path) != row["payload"]["sha256"]:
            raise ValueError("Native task payload was modified")
        matrix = sparse.load_npz(checked(row["matrix"])).tocsr()
        if native_operator_digest(matrix) != row["matrix"]["matrix_digest"]:
            raise ValueError("Source matrix changed")
        witness = dict(row["cholesky"], shape=tuple(matrix.shape))
        capability = classify(matrix, cholesky=CholeskyBinding(**witness), dt_s=row["dt_s"])
        if capability.system_class != "SPD":
            raise ValueError("No valid SPD evidence for this native objective")
        with np.load(pin_path, allow_pickle=False) as data:
            arrays = {key: data[key] for key in data.files}
        yield NativeFamily(row, matrix, arrays["raw"], arrays["D"], arrays["xyz"], arrays["U"], arrays["Q"],
                           arrays["goals"], sparse.csr_matrix(arrays["protected"]), arrays["rhs"],
                           arrays["reference"], 1. / np.sqrt(matrix.diagonal()), capability)


def build(program, output):
    from vkm_world.representations.world0.solver_capability import matrix_fingerprint

    document = read(program)
    output.mkdir(parents=True, exist_ok=False)
    trace, coordinates, d_mesh = native_mesh(document["geometry"])
    records = []
    for source in document["families"]:
        start = perf_counter()
        archive = read(checked(source["bank"]))
        which = source["family"]
        if archive["status"] != "SCOPED_PASS" or which not in FAMILY_GROUP:
            raise ValueError("Full source is outside the qualified pre-origin banks")
        family = next((f for f in archive.get("families", []) if f["id"].startswith(which + "_")), archive)
        operator = next(op for op in family["operators"] if op["dt_s"] == source["dt_s"])
        matrix = sparse.load_npz(checked(operator["matrix"])).tocsr()
        if native_operator_digest(matrix) != operator["matrix"]["matrix_digest"]:
            raise ValueError("Full carrier source digest changed")
        state = read(checked(source["state"]))
        clock, cursor = state["clock_s"], state["research_cursor"]
        if clock >= CUTOFF or cursor != int(which[1:]) or not state["status"].startswith("READY"):
            raise ValueError("Native context is outside the accepted chronological scope")
        with (np.load(checked(source["map"]), allow_pickle=False) as mapping,
              np.load(checked(state["state"]), allow_pickle=False) as fields,
              np.load(checked(operator["goals"]), allow_pickle=False) as objective):
            raw, raw_d = mapping["free_raw"], mapping["D_raw"]
            if (not np.array_equal(raw_d, fields["field_D"]) or not np.array_equal(raw_d[:len(d_mesh)], d_mesh)
                    or len(raw) != matrix.shape[0]):
                raise ValueError("State and operator use different constrained mechanical addresses")
            u, q, d = fields["field_U"][raw], fields["field_Q"][raw], raw_d[raw]
            goals = objective["goals_free"].T.copy()
            interface = objective["interface_free"]
        xyz, exact_xyz = carrier_xyz(trace, raw, coordinates, matrix)
        factor, pivot, defects = factor_witness(matrix, operator)
        profiles = np.stack([pattern(xyz, raw, u, q, source["seed"], i) for i in range(document["direct_tasks"])])
        manufactured = profiles / np.sqrt(matrix.diagonal())
        probes = (matrix @ manufactured.T).T
        full_rhs = np.column_stack((goals.T, probes.T, profiles[:4].T))
        solutions = factor.solve(full_rhs)
        direct_stop = len(goals) + len(probes)
        rhs_norm = np.linalg.norm(full_rhs, axis=0)
        for _ in range(2):
            remainder = full_rhs - matrix @ solutions
            failing = np.flatnonzero(np.linalg.norm(remainder[:, :direct_stop], axis=0) > 1e-8 * rhs_norm[:direct_stop])
            if not len(failing):
                break
            trial = solutions[:, failing] + factor.solve(remainder[:, failing])
            improve = np.linalg.norm(full_rhs[:, failing] - matrix @ trial, axis=0) < np.linalg.norm(remainder[:, failing], axis=0)
            solutions[:, failing[improve]] = trial[:, improve]
        error = np.linalg.norm(matrix @ solutions - full_rhs, axis=0) / rhs_norm
        teacher_error = error[len(goals):direct_stop]
        if not np.isfinite(teacher_error).all() or np.max(teacher_error) > 1e-8:
            raise ValueError(f"Native compatible teacher failed original-A readback: {teacher_error.tolist()}")
        # Fix the two original ordering-anchored native interface directions.
        # Goal correctness is separately measured with G on original vectors.
        # Inexact dual solutions are never silently substituted as protected modes.
        protected_rows = np.unique(interface[[0, -1]])
        protected = np.zeros((len(raw), len(protected_rows)))
        protected[protected_rows, np.arange(len(protected_rows))] = 1.
        payload = output / f"{which}_{source['dt_s']}.npz"
        np.savez(payload, xyz=xyz, exact_xyz=exact_xyz, raw=raw, U=u, Q=q, D=d, goals=goals,
                 protected=protected, rhs=probes, reference=solutions[:, len(goals):direct_stop].T)
        evidence = payload.with_suffix(".json")
        put(evidence, dict(matrix=operator["matrix"], exact_factor=operator["source"],
                           original_residuals=teacher_error.tolist(), minimum_scaled_pivot=pivot,
                           goal_dual_diagnostics=error[:len(goals)].tolist(), protected_rows=protected_rows.tolist(),
                           additional_arbitrary_rhs_residuals=error[direct_stop:].tolist(),
                           additional_arbitrary_rhs_scope="Readback only; unused for teacher targets",
                           congruence_errors=defects, geometric_coordinates=int(exact_xyz.sum()),
                           algebraic_layout_coordinates=int((~exact_xyz).sum()), elapsed_s=perf_counter()-start))
        bound = CholeskyBinding(matrix_fingerprint(matrix), operator["source"]["RESTART_CHOLESKY.mat"]["sha256"],
                                source["bank"]["sha256"], sha(evidence), source["dt_s"], matrix.shape,
                                pivot, max(defects), 1e-11)
        records.append(dict(family=which, group=FAMILY_GROUP[which], split=source["split"], seed=source["seed"],
                            dt_s=source["dt_s"], clock_s=clock, tasks=source["tasks"], state=state["state"],
                            state_receipt=source["state"], matrix=operator["matrix"], cholesky=asdict(bound),
                            payload=dict(name=payload.name, sha256=sha(payload)),
                            evidence=dict(name=evidence.name, sha256=sha(evidence))))
        del factor
        print(which, source["dt_s"], matrix.shape[0], matrix.nnz, float(np.max(teacher_error)), flush=True)
    put(output / "BANK.json", dict(schema=SCHEMA, status="SCOPED_PASS", families=records,
                                   source_program=pin(program), cutoff_s=CUTOFF,
                                   original_carrier_not_modified=True, no_field_targets=True))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("program", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    build(args.program, args.output)
