"""Reproduce the CPU BoomerAMG comparison against a hash-bound native factor pack."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.io import loadmat
from scipy.sparse.linalg import norm as sparse_norm


SYMMETRY_GATE = 1e-14
GATES = {"relative_residual": 1e-10, "relative_energy_norm_error": 1e-6,
         "goal_max_abs_error_m": 1e-8}
PRESET = {
    "cycle": "one fixed zero-start V-cycle", "coarsen_type": 10, "interp_type": 6,
    "strong_threshold": .25, "max_interp_row_nnz": 4, "restriction": "transpose",
    "non_galerkin_drop_tol": 0., "relax_type": 6, "relax_order": 0,
    "down_up_sweeps_each": 1, "coarse_relax_type": 9, "coarse_size_target": 9,
    "max_levels": 25, "pcg_2norm_rtol": 1e-12, "pcg_confirm_final_residual": True,
    "execution": "CPU FP64", "dof_mode": "scalar; no implicit node or rigid mode",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bind(record):
    path = Path(record["path"])
    if digest(path) != record["sha256"].lower():
        raise ValueError(f"Digest mismatch: {path.name}")
    return path


def verified_matrix(path, record):
    from scripts.amhf_p04.native_binding import matrix_digest

    matrix = sparse.load_npz(path).tocsr()
    matrix.check_format(full_check=True)
    if (list(matrix.shape) != record["matrix_shape"] or matrix.shape[0] != matrix.shape[1]
            or matrix.dtype != np.float64 or not matrix.has_canonical_format
            or not np.isfinite(matrix.data).all()):
        raise ValueError("Invalid native FP64 CSR")
    if matrix_digest(matrix) != record["exact_matrix"]["matrix_digest"]:
        raise ValueError("Canonical native matrix digest changed")
    diagonal = matrix.diagonal()
    if not (diagonal > 0).all():
        raise ValueError("Nonpositive diagonal")
    symmetry = float(sparse_norm(matrix - matrix.T) / sparse_norm(matrix))
    if not symmetry <= SYMMETRY_GATE:
        raise ValueError(f"Symmetry budget exceeded: {symmetry}")
    return matrix, diagonal, symmetry


def native_functions(binding, record):
    """Derive XYZ function IDs only from the adopted raw/free map and constraint basis."""
    outputs = binding["outputs"]
    expected = record["exact_matrix"]
    if binding["classification"] != "SPD_QUALIFIED_ADOPTED_CHOLESKY_SCOPE" or not any(
        outputs[key]["sha256"] == expected["sha256"]
        and outputs[key]["matrix_digest"] == expected["matrix_digest"]
        for key in ("A_NATIVE_CSR", "A_HALF_NATIVE_CSR")
    ):
        raise ValueError("DOF mapping lacks same-operator lineage")
    with np.load(bind(outputs["ALGB_VECTORS"]), allow_pickle=False) as archive:
        free = archive["free_raw"]
    basis = sparse.load_npz(bind(outputs["P_NATIVE_CSR"])).tocsr()
    if (free.shape != (basis.shape[1],) or free.size != record["matrix_shape"][0]
            or free.dtype.kind not in "iu" or free.size % 3 or (free < 0).any()
            or (free >= basis.shape[0]).any() or (free[1:] <= free[:-1]).any()):
        raise ValueError("Invalid native raw/free map")
    ids = free % 3
    triples = free.reshape(-1, 3)
    if (not np.all(ids.reshape(-1, 3) == [0, 1, 2])
            or not np.all(triples // 3 == (triples[:, :1] // 3))):
        raise ValueError("Partially constrained nodes or noninterleaved native DOFs")
    retained = basis[free]
    if (retained.nnz != free.size or not np.array_equal(retained.indices, np.arange(free.size))
            or not np.all(retained.data == 1.)):
        raise ValueError("Native constraint basis disagrees with the free map")
    components = basis.tocoo()
    if np.any(components.row % 3 != ids[components.col]):
        raise ValueError("Constraint basis couples different native functions")
    return ids, {
        "status": "HASH_BOUND_COMPLETE_NATIVE_XYZ_TRIPLES",
        "geometry_free_nodes": int(triples.shape[0]), "function_counts": np.bincount(ids).tolist(),
        "raw_dofs": int(basis.shape[0]), "constraints_mix_component": False,
        "free_map": outputs["ALGB_VECTORS"], "native_constraint_basis": outputs["P_NATIVE_CSR"],
        "coarsening": "nodal Frobenius norm (hypre nodal=1)",
        "near_null_vectors": "NOT_RUN",
    }


def prepare_stream(path, matrix, diagonal, rhs, repeats, functions=None):
    """Write little-endian CSR and repeated RHS in column order for the IJ bridge."""
    weight = 1. / np.sqrt(diagonal)
    # Scaling by the very same products in paired entries preserves symmetry in FP64.
    working = ((matrix + matrix.T) * 0.5).tocsr()
    working.sort_indices()
    if max(*working.shape, working.nnz) >= np.iinfo(np.int32).max:
        raise ValueError("Bridge CSR index range exceeded")
    working.data *= (np.repeat(weight, np.diff(working.indptr)) * weight[working.indices])
    scaled_rhs = np.ascontiguousarray((weight[:, None] * rhs).T, dtype="<f8")
    with path.open("xb") as stream:
        magic = 2026120503 if functions is not None else 2026120502
        np.array([magic, working.shape[0], working.nnz, rhs.shape[1] * repeats],
                 dtype="<i8").tofile(stream)
        working.indptr.astype("<i4", copy=False).tofile(stream)
        working.indices.astype("<i4", copy=False).tofile(stream)
        working.data.astype("<f8", copy=False).tofile(stream)
        if functions is not None:
            functions.astype("<i4", copy=False).tofile(stream)
        for _ in range(repeats):
            scaled_rhs.tofile(stream)
    return weight


def native_gate(matrix, rhs, answer, oracle, goals):
    delta = answer - oracle
    r_norm = np.linalg.norm(rhs, axis=0)
    relative_residual = np.linalg.norm(rhs - matrix @ answer, axis=0) / np.where(
        r_norm > 0., r_norm, 1.)
    delta_energy = np.sum(delta * (matrix @ delta), axis=0)
    oracle_energy = np.sum(oracle * (matrix @ oracle), axis=0)
    ratio = np.full(rhs.shape[1], np.inf)
    positive = (delta_energy >= 0.) & (oracle_energy > 0.)
    ratio[positive] = delta_energy[positive] / oracle_energy[positive]
    ratio[(delta_energy == 0.) & (oracle_energy == 0.)] = 0.
    metrics = dict(relative_residual=relative_residual, relative_energy_norm_error=np.sqrt(ratio),
                   goal_max_abs_error_m=np.max(np.abs(goals @ delta), axis=0))
    accepted = np.logical_and.reduce([metric <= GATES[name] for name, metric in metrics.items()])
    return [
        {**{name: float(values[i]) if np.isfinite(values[i]) else None
            for name, values in metrics.items()}, "accepted": bool(accepted[i])}
        for i in range(rhs.shape[1])
    ]


def exact_baseline(matrix, rhs, oracle, goals, factor, repeats):
    rows = []
    for _ in range(repeats):
        begin = perf_counter()
        answer = factor.solve(rhs)
        solve_s = perf_counter() - begin
        begin_guard = perf_counter()
        guard = native_gate(matrix, rhs, answer, oracle, goals)
        rejected = np.flatnonzero([not row["accepted"] for row in guard])
        refined = bool(rejected.size)
        refine_s = 0.
        if refined:
            begin_refine = perf_counter()
            answer[:, rejected] += factor.solve(rhs[:, rejected] - matrix @ answer[:, rejected])
            refine_s = perf_counter() - begin_refine
            guard = native_gate(matrix, rhs, answer, oracle, goals)
        rows.append(dict(solve_s=solve_s, refine_s=refine_s,
                         guard_s=perf_counter() - begin_guard - refine_s,
                         comparable_total_s=perf_counter() - begin, refined=refined, gates=guard))
    return rows


def factor_congruence(matrix, lower, permutation, original_scale):
    """Falsify a stale scaled/permuted factor with independent dense vector probes."""
    rng = np.random.default_rng(20261205)
    scale = original_scale[permutation]
    defects = []
    for _ in range(3):
        trial = rng.standard_normal(matrix.shape[0])
        original = np.empty_like(trial)
        original[permutation] = scale * trial
        expected = scale * (matrix @ original)[permutation]
        actual = lower @ (lower.T @ trial)
        defects.append(float(np.linalg.norm(actual - expected) / np.linalg.norm(expected)))
    if not all(defect <= 1e-11 for defect in defects):
        raise ValueError("Native original factor congruence failed independent readback")
    return defects


def bridge_path(path, wsl):
    if not wsl:
        return str(path.resolve())
    drive, tail = path.resolve().drive, path.resolve().parts[1:]
    if len(drive) != 2 or drive[1] != ":":
        raise ValueError("WSL bridge requires a path on a Windows drive")
    return "/mnt/" + "/".join([drive[0].lower(), *tail])


def bridge_report(path, log):
    result = {"rhs": [], "action_probes": []}
    for line in path.read_text().splitlines():
        mode, *f = line.split("\t")
        if mode == "setup":
            result.update(hypre_version=f[0], rows=int(f[1]), nnz=int(f[2]), input_read_s=float(f[3]),
                          ij_assembly_s=float(f[4]), hierarchy_setup_s=float(f[5]))
        elif mode == "grid":
            result["grid_sizes"] = list(map(int, f))
        elif mode == "probe":
            symmetry, work_u, work_v, additivity, zero = (
                number if math.isfinite(number) else None for number in map(float, f[1:6])
            )
            result["action_probes"].append(dict(
                probe=int(f[0]), scaled_symmetry_defect=symmetry, work_u=work_u,
                work_v=work_v, additivity_defect=additivity, zero_norm=zero,
                dirty_start_replay_identical=bool(int(f[6]))))
        elif mode == "qualification":
            result.update(preconditioner_probe_pass=bool(int(f[0])), qualification_s=float(f[1]))
        elif mode == "pcg_setup":
            result["pcg_setup_s"] = float(f[0])
        elif mode == "device":
            result["cuda"] = {"name": f[0], "compute_capability": [int(f[1]), int(f[2])],
                              "upload_s": float(f[3]), "free_bytes_before": int(f[4]),
                              "free_bytes_after_upload": int(f[5]), "free_bytes_after_setup": int(f[6])}
        elif mode == "device_finish":
            result["cuda"]["free_bytes_after_solve"] = int(f[0])
        elif mode == "rhs":
            residual = float(f[4])
            result["rhs"].append(dict(index=int(f[0]), iterations=int(f[1]), converged=bool(int(f[2])),
                                      hypre_error=int(f[3]),
                                      working_relative_residual=residual if math.isfinite(residual) else None,
                                      solve_s=float(f[5]), resident_s=float(f[6])))
        elif mode == "terminal":
            result.update(bridge_wall_s=float(f[0]), peak_rss_kib=int(f[1]))
        else:
            raise ValueError(f"Unrecognized bridge record: {mode}")
    if "bridge_wall_s" not in result:
        raise ValueError("No terminal bridge record")
    table = re.findall(r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+\d+\.\d+\s+\d+\s+\d+", log, re.M)
    level_nnz = {}
    for level, size, nnz in table:
        level, size, nnz = int(level), int(size), int(nnz)
        if (level < len(result["grid_sizes"]) and size == result["grid_sizes"][level]
                and level not in level_nnz):
            level_nnz[level] = nnz
    if len(level_nnz) == len(result["grid_sizes"]):
        result["level_nnz"] = [level_nnz[i] for i in range(len(level_nnz))]
        result["operator_complexity"] = sum(level_nnz.values()) / result["nnz"]
    actual_relax = re.search(r"Type 0=Jac,.*?:\s+(\d+)\s+(\d+)\s+(\d+)", log)
    actual_threads = re.search(r"Num OpenMP threads\s*=\s*(\d+)", log)
    if "cuda" in result:
        if not actual_relax or "Execution policy = Device" not in log:
            raise ValueError("hypre did not record its native device configuration")
    elif not actual_relax or not actual_threads or int(actual_threads[1]) not in (1, 2):
        raise ValueError("Missing or unsupported host smoother configuration in hypre log")
    result["actual_relax_down_up_coarse"] = list(map(int, actual_relax.groups()))
    result["actual_openmp_threads"] = int(actual_threads[1]) if actual_threads else None
    return result


def run_operator(record, args, folder, repeats, binding):
    from vkm_world.representations.world0.native_factor_batch import NativeFactorBatch

    start = perf_counter()
    folder.mkdir()
    verified = {name: bind(record[name]) for name in ("exact_matrix", "original_factor", "rhs", "goals")}
    functions, dof_evidence = (native_functions(binding, record) if binding else
                               (None, {"status": "SCALAR_FUNCTION_IDS_NOT_USED"}))
    source_verification_s = perf_counter() - start
    matrix, diagonal, symmetry = verified_matrix(verified["exact_matrix"], record)
    index = np.array(record["qualified_oracle_rhs_indices"], dtype=np.int64)
    excluded = record["original_oracle_hold_indices"]
    if (sorted([*index, *excluded]) != list(range(record["full_rhs_count"]))
            or not index.size):
        raise ValueError("Missing or invalid upstream RHS qualifications")
    if args.rhs_limit:
        index = index[:args.rhs_limit]
    with np.load(verified["rhs"], allow_pickle=False) as archive:
        rhs = archive["original_rhs"][:, index]
        oracle = archive["original_reference"][:, index]
    goals = sparse.load_npz(verified["goals"]).tocsr()
    if (rhs.shape != (matrix.shape[0], index.size) or oracle.shape != rhs.shape
            or rhs.dtype != np.float64 or oracle.dtype != np.float64
            or goals.shape[1] != matrix.shape[0] or goals.shape[0] == 0
            or not np.isfinite(rhs).all() or not np.isfinite(oracle).all()
            or not np.isfinite(goals.data).all()):
        raise ValueError("Malformed numeric RHS, oracle or goal data")
    oracle_gate = native_gate(matrix, rhs, oracle, oracle, goals)
    if not all(row["accepted"] for row in oracle_gate):
        raise ValueError("Independent original-A oracle readback failed")
    begin = perf_counter()
    data = loadmat(verified["original_factor"], squeeze_me=True, spmatrix=True,
                   variable_names=["L", "p", "d"])
    if (data["L"].shape != matrix.shape or not np.isfinite(data["L"].data).all()
            or (data["L"].diagonal() <= 0.).any()
            or not np.isfinite(data["d"]).all() or (data["d"] <= 0.).any()):
        raise ValueError("Qualified native Cholesky witness has invalid factor or scaling")
    factor = NativeFactorBatch(data["L"], data["p"] - 1, data["d"])
    factor_load_s = perf_counter() - begin
    factor_defects = factor_congruence(matrix, data["L"], data["p"] - 1, data["d"])
    del data
    direct = exact_baseline(matrix, rhs, oracle, goals, factor, repeats)
    if not all(row["accepted"] for sample in direct for row in sample["gates"]):
        raise ValueError("Reopened exact comparator failed original-A guards")
    del factor
    print(f"{record['id']} verified exact oracle/factor; launching CPU bridge", flush=True)

    input_path, output_path, stats_path, log_path = (
        folder / name for name in ("input.bin", "solution.bin", "bridge.tsv", "bridge.log")
    )
    begin = perf_counter()
    weight = prepare_stream(input_path, matrix, diagonal, rhs, repeats, functions)
    prep_s = perf_counter() - begin
    command = [bridge_path(path, args.wsl) for path in (args.bridge, input_path, output_path, stats_path)]
    command.append(str(args.max_iterations))
    if args.wsl:
        command = ["wsl.exe", "-d", args.wsl, "--", "env", f"OMP_NUM_THREADS={args.threads}",
                   "OMP_DYNAMIC=FALSE", *command]
    begin = perf_counter()
    with log_path.open("xb") as log:
        subprocess.run(command, env={**os.environ, "OMP_NUM_THREADS": str(args.threads),
                                     "OMP_DYNAMIC": "FALSE"},
                       stdout=log, stderr=subprocess.STDOUT, check=True, timeout=args.timeout_s)
    subprocess_wall = perf_counter() - begin
    bridge = bridge_report(stats_path, log_path.read_text(encoding="utf-8", errors="replace"))
    if ("cuda" in bridge) != args.cuda:
        raise ValueError("Measured bridge device differs from declared route")
    begin = perf_counter()
    cases = []
    guard_batches = []
    fallback_batches = []
    if bridge["preconditioner_probe_pass"]:
        ys = np.fromfile(output_path, dtype="<f8").reshape(repeats, index.size, matrix.shape[0])
        if len(bridge["rhs"]) != repeats * index.size:
            raise ValueError("Incomplete bridge solve records")
        guarded = [(repeat, sample.T * weight[:, None]) for repeat, sample in enumerate(ys)]
    else:
        guarded = []
    for repeat, answers in guarded:
        start_guard = perf_counter()
        gate = native_gate(matrix, rhs, answers, oracle, goals)
        guard_batches.append(perf_counter() - start_guard)
        rejected = []
        for j, (source_index, gate_row) in enumerate(zip(index, gate, strict=True)):
            stats = bridge["rhs"][repeat * index.size + j]
            if stats["index"] != repeat * index.size + j:
                raise ValueError("Bridge RHS order changed")
            admitted = (gate_row["accepted"] and stats["converged"] and stats["hypre_error"] == 0
                        and stats["working_relative_residual"] is not None)
            if not admitted:
                rejected.append(j)
            cases.append({**stats, "source_index": int(source_index), "repeat": repeat,
                          "original_gate": gate_row, "candidate_admitted": admitted})
        fallback_batches.append(rejected)
    verification_s = perf_counter() - begin
    fallback_measurement = []
    if not guarded or any(fallback_batches):
        data = loadmat(verified["original_factor"], squeeze_me=True, spmatrix=True,
                       variable_names=["L", "p", "d"])
        factor = NativeFactorBatch(data["L"], data["p"] - 1, data["d"])
        if not guarded:
            fallback_batches = [list(range(index.size))]
        for rejected in fallback_batches:
            if rejected:
                fallback_measurement.append(exact_baseline(
                    matrix, rhs[:, rejected], oracle[:, rejected], goals, factor, 1)[0])
            else:
                fallback_measurement.append(None)
    return {
        "id": record["id"], "status": ("SCOPED_PASS" if cases and all(
            row["candidate_admitted"] for row in cases) else "HOLD_EXACT_FALLBACK"),
        "inputs": {name: record[name] for name in verified}, "matrix_shape": list(matrix.shape),
        "original_nnz": matrix.nnz, "relative_frobenius_symmetry_defect": symmetry,
        "working_operator": "W (A+A.T)/2 W, W=diag(A)^(-1/2), original x=W*y",
        "weight_min_max": [float(weight.min()), float(weight.max())],
        "operator_class": "SPD native lineage via checked exact Cholesky witness and source binding",
        "factor_congruence_action_defects": factor_defects,
        "dof_evidence": dof_evidence,
        "qualified_rhs_run_indices": index.tolist(), "registered_rhs_count": record["full_rhs_count"],
        "upstream_oracle_held_indices": excluded, "oracle_readback": oracle_gate,
        "goal_count": goals.shape[0], "goal_scope": record["protected_goals_scope"],
        "source_verification_s": source_verification_s, "stream_prepare_s": prep_s,
        "stream_bytes": input_path.stat().st_size, "stream_sha256": digest(input_path),
        "solutions_sha256": digest(output_path), "bridge_log_sha256": digest(log_path),
        "bridge_stats_sha256": digest(stats_path), "bridge_subprocess_wall_s": subprocess_wall,
        "direct_archived_cold_factor_load_s": factor_load_s, "direct_resident_batches": direct,
        "direct_archived_factor_bytes": verified["original_factor"].stat().st_size,
        "native_verification_s": verification_s, "native_gate_batch_s": guard_batches,
        "exact_resident_fallback_batches": fallback_measurement,
        "hypre": {key: value for key, value in bridge.items() if key != "rhs"}, "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--pack-sha256", required=True)
    parser.add_argument("--bridge", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wsl", help="Existing distro name when the bridge must run in WSL")
    parser.add_argument("--cuda", action="store_true", help="Require a native CUDA-enabled bridge")
    parser.add_argument("--threads", type=int, default=2, choices=(1, 2))
    parser.add_argument("--native-dof-binding", type=Path,
                        help="Enable nodal AMG from a checked adopted B23 free/constraint map")
    parser.add_argument("--native-dof-binding-sha256")
    parser.add_argument("--repeats", type=int, default=3, choices=(1, 2, 3, 4, 5))
    parser.add_argument("--rhs-limit", type=int, default=0,
                        help="Dev probe limit on admitted columns from each operator; zero runs all")
    parser.add_argument("--max-iterations", type=int, default=5000)
    parser.add_argument("--timeout-s", type=int, default=3600, help="Per operator bridge timeout")
    args = parser.parse_args()
    if args.rhs_limit < 0 or args.max_iterations < 1:
        parser.error("RHS limit must be nonnegative and max iterations positive")
    if bool(args.native_dof_binding) != bool(args.native_dof_binding_sha256):
        parser.error("A native DOF binding requires its expected SHA-256")
    if args.cuda and args.native_dof_binding:
        parser.error("The qualified CUDA preset is scalar and does not import nodal functions")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    pack_path = bind({"path": args.pack, "sha256": args.pack_sha256})
    pack = json.loads(pack_path.read_text(encoding="utf-8-sig"))
    binding_ref = None
    binding = None
    if args.native_dof_binding:
        binding_ref = {"path": str(args.native_dof_binding.resolve()),
                       "sha256": args.native_dof_binding_sha256.lower()}
        binding = json.loads(bind(binding_ref).read_text(encoding="utf-8-sig"))
    args.output.mkdir()
    preset = {**PRESET, "dof_mode": "hash-bound native XYZ nodal" if binding else PRESET["dof_mode"]}
    if args.cuda:
        preset.update(execution="CUDA FP64", coarsen_type=8, relax_type=18, coarse_relax_type=18)
    result = {
        "schema": "amhf.p07.hypre-native-comparison/1", "status": "RUNNING",
        "source_pack": {"path": str(pack_path.resolve()), "sha256": args.pack_sha256.lower()},
        "bridge_sha256": digest(args.bridge), "threads": args.threads,
        "repeats": args.repeats, "max_iterations": args.max_iterations, "gates": GATES,
        "preset": preset,
        "native_dof_binding": binding_ref, "operators": [],
    }
    receipt = args.output / "RESULT.json"
    temporary = args.output / "result.tmp"

    def save():
        temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(receipt)

    save()
    try:
        for number, record in enumerate(pack["operators"]):
            row = run_operator(record, args, args.output / f"operator_{number:02d}", args.repeats, binding)
            result["operators"].append(row)
            save()
            print(f"{row['id']} {row['status']}", flush=True)
        if not result["operators"]:
            raise ValueError("No operator results from the comparison pack")
    except Exception as error:
        result.update(status="FAIL", reason=f"{type(error).__name__}: {error}")
        save()
        raise
    except KeyboardInterrupt:
        result.update(status="INTERRUPTED", reason="KeyboardInterrupt")
        save()
        raise
    result["status"] = ("SCOPED_PASS" if all(row["status"] == "SCOPED_PASS"
                                             for row in result["operators"])
                        else "HOLD_EXACT_FALLBACK")
    save()


if __name__ == "__main__":
    main()
