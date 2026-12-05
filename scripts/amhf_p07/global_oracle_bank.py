"""Qualify the full-domain protected oracle on fresh pre-origin RHS families."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.io import loadmat

from oracle_audit import checked
from vkm_world.representations.world0.batched_native_pcg import equilibrate, verify_original
from vkm_world.representations.world0.global_mechanics import GlobalAction, native_operator_digest
from vkm_world.representations.world0.native_factor_batch import NativeFactorBatch
from vkm_world.representations.world0.solver_capability import Capability, matrix_fingerprint


def energy(matrix, values):
    return np.sum(values * (matrix @ values), axis=0)


def normalize(matrix, values):
    measured = energy(matrix, values)
    if np.any(measured <= 0):
        raise ValueError("Designed displacement family has null energy")
    return values / np.sqrt(measured)


def manufactured(matrix, slow, goals, diagonal, rng, width):
    n = matrix.shape[0]
    coarse_seed = slow @ rng.normal(size=(slow.shape[1], width))
    low = normalize(matrix, coarse_seed)
    nearby = np.unique(goals.indices)
    if not len(nearby):
        raise ValueError("No compatible numerical goal support")
    walk = np.unique(np.concatenate([matrix.getrow(int(i)).indices for i in nearby]))
    local_support = np.union1d(nearby, walk)
    localized = np.zeros((n, width))
    localized[local_support] = rng.normal(size=(len(local_support), width)) / diagonal[local_support, None]
    local = normalize(matrix, localized)
    whole = normalize(matrix, rng.normal(size=(n, width)) / diagonal[:, None])
    signs = np.where(np.arange(width) % 2, -1.0, 1.0)
    return {
        "slow_signed_mixture": 2.0 * low + 0.3 * local * signs,
        "controlled_local_goal_load": 0.3 * low + local * signs,
        "broad_slow_and_full_support": low * signs + whole,
    }, local_support.size


def for_record(record, basis_ref, config, seed):
    if not 0 < record["matrix_available_from_s"] < config["cutoff_s"]:
        raise ValueError("Pre-origin availability required")
    matrix = sparse.load_npz(checked(record["exact_matrix"])).tocsr()
    matrix_id = native_operator_digest(matrix)
    if matrix_id != record["exact_matrix"]["matrix_digest"]:
        raise ValueError("Original matrix identity changed")
    basis_metadata = json.loads(checked(basis_ref).read_text(encoding="utf-8-sig"))
    if (
        basis_metadata["matrix_sha256"] != matrix_id
        or basis_metadata["status"] != "BASIS_NUMERICALLY_QUALIFIED"
        or basis_metadata["factor_action_defect"] > 1e-10
    ):
        raise ValueError("Accepted same matrix slow/goal basis needed")
    goals = sparse.load_npz(checked(record["goals"])).tocsr()
    _, diagonal, defect = equilibrate(matrix)
    fp = matrix_fingerprint(matrix)
    capability = Capability(
        fp, "SPD", "PCG", "Pinned exact original Cholesky and spectral proof",
        None, symmetric_part_defect=defect,
    )
    start = perf_counter()
    with np.load(checked({"path": basis_metadata["basis"], "sha256": basis_metadata["basis_sha256"]})) as data:
        z = data["global_protected_basis"]
        slow = normalize(matrix, data["global_modes"])
    protected = GlobalAction(matrix, capability, z)
    old = GlobalAction(matrix, capability,
                       sparse.diags(1.0/diagonal) @ sparse.load_npz(checked(record["bases"]["LEARNED"])))
    setup_s = perf_counter() - start
    packed = loadmat(
        checked(record["original_factor"]), squeeze_me=True, spmatrix=True,
        variable_names=("L", "p", "d"),
    )
    factor = NativeFactorBatch(packed["L"], packed["p"] - 1, packed["d"])
    del packed
    families, local_rows = manufactured(matrix, slow, goals, diagonal, np.random.default_rng(seed), config["width"])
    results = []
    for family, known in families.items():
        rhs = matrix @ known
        start = perf_counter()
        exact_value = factor.solve(rhs)
        direct_s = perf_counter() - start
        gate = verify_original(matrix, rhs, exact_value, known, goals)
        cases = {"family": family, "count": known.shape[1], "exact_factor_s": direct_s, "original_gate": gate}
        for label, action in (("protected", protected), ("g56_frozen", old)):
            start = perf_counter()
            estimate = np.column_stack([action(vector, operator_sha256=matrix_id) for vector in rhs.T])
            elapsed = perf_counter() - start
            error = estimate - known
            cases[label] = {
                "whole_scope_action_s": elapsed,
                "energy_remaining_fraction": (energy(matrix, error) / energy(matrix, known)).tolist(),
                "goal_max_error_m": np.max(abs(goals @ error), axis=0).tolist(),
                "relative_residual": (np.linalg.norm(rhs - matrix @ estimate, axis=0) / np.linalg.norm(rhs, axis=0)).tolist(),
            }
        results.append(cases)
    return {
        "operator": record["id"], "matrix_sha256": matrix_id, "scope_available_from_s": record["matrix_available_from_s"],
        "shape": matrix.shape, "nnz": matrix.nnz, "rank": protected.rank, "frozen_g56_rank": old.rank,
        "used_goal_adjoints": True, "local_load_support_count": local_rows,
        "open_and_bind_s": setup_s, "families": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a new independent oracle bank result")
    cfg = json.loads(args.program.read_text(encoding="utf-8-sig"))
    pack = json.loads(checked(cfg["pack"]).read_text(encoding="utf-8"))
    results = []
    for operator, seed in zip(cfg["operators"], cfg["seeds"], strict=True):
        record, = (value for value in pack["operators"] if value["id"] == operator["name"])
        row = for_record(record, operator["basis"], cfg, seed)
        results.append(row)
        print(row["operator"], [(fam["family"], sum(fam["original_gate"]["accepted"])) for fam in row["families"]], flush=True)
    total = sum(fam["count"] for row in results for fam in row["families"])
    good = sum(sum(fam["original_gate"]["accepted"]) for row in results for fam in row["families"])
    args.output.write_text(json.dumps({
        "scope": "FRESH_PREORIGIN_NUMERICAL_ORACLE_ONLY",
        "program_sha256": hashlib.sha256(args.program.read_bytes()).hexdigest(),
        "cases": total, "original_exact_reference_pass": good,
        "any_physical_commit": False, "training_split": False,
        "any_field_truth": False, "results": results,
    }, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
