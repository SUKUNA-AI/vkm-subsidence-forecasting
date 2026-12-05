"""Adress only the frozen P06 oracle HOLDs with a new FP64 reference audit."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.io import loadmat

from vkm_world.representations.world0.batched_native_pcg import verify_original
from vkm_world.representations.world0.global_mechanics import native_operator_digest
from vkm_world.representations.world0.native_factor_batch import NativeFactorBatch


def checked(ref):
    path = Path(ref["path"])
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != ref["sha256"]:
            raise ValueError(f"Hash mismatch for {path}")
    return path


def numerical_gaps(matrix, rhs, x, original, goals):
    defect = rhs - matrix @ x
    denom = abs(matrix) @ abs(x) + abs(rhs)
    componentwise = np.divide(
        abs(defect), denom, out=np.zeros_like(defect), where=denom != 0
    ).max(axis=0)
    return {
        "original_gate": verify_original(matrix, rhs, x, original, goals),
        "componentwise_backward_max": componentwise.tolist(),
    }


def audit(record, refinements):
    i = np.asarray(record["original_oracle_hold_indices"], dtype=np.int64)
    matrix = sparse.load_npz(checked(record["exact_matrix"])).tocsr()
    matrix_id = native_operator_digest(matrix)
    if matrix_id != record["exact_matrix"]["matrix_digest"]:
        raise ValueError("Original native operator digest changed")
    goals = sparse.load_npz(checked(record["goals"])).tocsr()
    with np.load(checked(record["rhs"]), allow_pickle=False) as archive:
        rhs = archive["original_rhs"][:, i]
        old = archive["original_reference"][:, i]
    start = perf_counter()
    cholesky = loadmat(
        checked(record["original_factor"]), squeeze_me=True, spmatrix=True,
        variable_names=("L", "p", "d"),
    )
    factor = NativeFactorBatch(cholesky["L"], cholesky["p"] - 1, cholesky["d"])
    del cholesky
    setup_s = perf_counter() - start
    original = numerical_gaps(matrix, rhs, old, old, goals)
    start = perf_counter()
    best = factor.solve(rhs)
    best_res = np.linalg.norm(rhs - matrix @ best, axis=0)
    history = [best_res.tolist()]
    x = best.copy()
    for _ in range(refinements):
        x += factor.solve(rhs - matrix @ x)
        current = np.linalg.norm(rhs - matrix @ x, axis=0)
        improved = current < best_res
        best[:, improved] = x[:, improved]
        best_res[improved] = current[improved]
        history.append(current.tolist())
    verified = numerical_gaps(matrix, rhs, best, old, goals)
    result = {
        "operator": record["id"], "matrix_sha256": matrix_id,
        "shape": matrix.shape, "nnz": matrix.nnz, "original_hold_indices": i.tolist(),
        "preexisting_reference": original, "fresh_direct_reference": verified,
        "fresh_direct_refinement_absolute_residual_history": history,
        "refinement_policy": "fixed rounds; lowest original residual per case",
        "original_ref_is_held": True, "old_reference_energy_and_goals_are_comparison_only": True,
        "setup_s": setup_s, "solve_and_verification_s": perf_counter() - start,
    }
    return result, rhs, best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    program = json.loads(args.program.read_text(encoding="utf-8-sig"))
    limit = program["refinements"]
    if not isinstance(limit, int) or not 1 <= limit <= 8:
        raise ValueError("Expected fixed bounded refinement count")
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for pack_ref in program["packs"]:
        pack = json.loads(checked(pack_ref).read_text(encoding="utf-8"))
        for operator in pack["operators"]:
            result, rhs, solution = audit(operator, limit)
            vectors_path = args.output / f"{operator['id']}_FRESH_REFERENCE.npz"
            np.savez(vectors_path, rhs=rhs, solution=solution)
            with vectors_path.open("rb") as stream:
                result["vectors_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
            result["vectors"] = vectors_path.name
            rows.append(result)
            print(result["operator"], result["fresh_direct_reference"]["original_gate"], flush=True)
    total = sum(len(row["original_hold_indices"]) for row in rows)
    if total != program["hold_cases"]:
        raise ValueError("Unexpected count of original HOLD cases")
    recovered = sum(
        sum(row["fresh_direct_reference"]["original_gate"]["accepted"]) for row in rows
    )
    report = {
        "scope": "DETACHED_ORACLE_RECHECK_ON_FROZEN_HELD_CASES",
        "status": "FRESH_EXACT_FACTOR_RECHECK_COMPLETE",
        "frozen_holds_preserved": True,
        "reference_physical_state_commit": False,
        "original_hold_count": total, "fresh_original_gate_pass": recovered,
        "hold_after_first_audit": total - recovered,
        "program_sha256": hashlib.sha256(args.program.read_bytes()).hexdigest(),
        "operators": rows,
    }
    (args.output / "E01_RESULT.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
