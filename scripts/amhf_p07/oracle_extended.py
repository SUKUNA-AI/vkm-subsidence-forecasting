"""Check P07 held numerical references using independent extended residual accumulation."""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.io import loadmat

from oracle_audit import checked, numerical_gaps
from vkm_world.representations.world0.native_factor_batch import NativeFactorBatch


def exchange(process, variables, shape):
    for value in variables:
        process.stdin.write(value.astype("<f8", copy=False).tobytes(order="F"))
    process.stdin.flush()
    payload = process.stdout.read(8 * int(np.prod(shape)))
    if len(payload) != 8 * np.prod(shape):
        raise RuntimeError("Independent residual process returned incomplete data")
    return np.frombuffer(payload, dtype="<f8").reshape(shape, order="F")


def extended_check(binary, record, first_result, steps):
    original = sparse.load_npz(checked(record["exact_matrix"])).tocsr()
    with np.load(checked(record["rhs"]), allow_pickle=False) as archive:
        ids = record["original_oracle_hold_indices"]
        rhs = archive["original_rhs"][:, ids]
        old = archive["original_reference"][:, ids]
    with np.load(checked(first_result), allow_pickle=False) as archive:
        candidate = archive["solution"].copy()
    n, width = rhs.shape
    goal = sparse.load_npz(checked(record["goals"])).tocsr()
    factor_data = loadmat(
        checked(record["original_factor"]), squeeze_me=True, spmatrix=True,
        variable_names=("L", "p", "d"),
    )
    factor = NativeFactorBatch(factor_data["L"], factor_data["p"] - 1, factor_data["d"])
    del factor_data
    history = []
    norm_rhs = np.linalg.norm(rhs, axis=0)
    start = perf_counter()
    with subprocess.Popen(
        ["wsl", "-d", "archlinux", "--exec", binary],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    ) as process:
        process.stdin.write(struct.pack("<III", n, original.nnz, width))
        for array, dtype in ((original.indptr, "<u4"), (original.indices, "<u4"), (original.data, "<f8")):
            process.stdin.write(np.asarray(array, dtype=dtype).tobytes())
        process.stdin.flush()
        bits = struct.unpack("<I", process.stdout.read(4))[0]
        if bits <= 53:
            raise ValueError("Reference executable did not use extended precision")
        for i in range(steps + 1):
            residual = exchange(process, (rhs, candidate), rhs.shape)
            gate = numerical_gaps(original, rhs, candidate, old, goal)
            fp64 = rhs - original @ candidate
            history.append({
                "phase": i,
                "extended_relative_residual": (np.linalg.norm(residual, axis=0) / norm_rhs).tolist(),
                "fp64_extended_residual_difference": (np.linalg.norm(fp64 - residual, axis=0) / norm_rhs).tolist(),
                **gate,
            })
            if i < steps:
                candidate += factor.solve(residual)
        process.stdin.close()
        if process.wait(timeout=10) != 0:
            raise RuntimeError("Independent extended residual executable failed")
    return {
        "operator": record["id"], "indices": ids, "mantissa_bits": bits,
        "duration_s": perf_counter() - start, "history": history,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("first_results", type=Path)
    parser.add_argument("wsl_executable")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    program = json.loads(args.program.read_text(encoding="utf-8-sig"))
    prior = json.loads(args.first_results.read_text(encoding="utf-8"))
    results = {record["operator"]: record for record in prior["operators"]}
    steps = program["extended_refinements"]
    if not isinstance(steps, int) or not 1 <= steps <= 4:
        raise ValueError("Expected fixed bounded extended refinement count")
    rows = []
    for pack_ref in program["packs"]:
        pack = json.loads(checked(pack_ref).read_text(encoding="utf-8"))
        for operator in pack["operators"]:
            old = results[operator["id"]]
            ref = {"path": args.first_results.parent / old["vectors"], "sha256": old["vectors_sha256"]}
            result = extended_check(args.wsl_executable, operator, ref, steps)
            rows.append(result)
            print(result["operator"], result["duration_s"], flush=True)
    total = sum(len(row["indices"]) for row in rows)
    recovered = sum(
        sum(any(trial["original_gate"]["accepted"][i] for trial in row["history"]) for i in range(len(row["indices"])))
        for row in rows
    )
    assert total == program["hold_cases"]
    args.out.write_text(json.dumps({
        "scope": "INDEPENDENT_HIGHER_PRECISION_ACCUMULATION_AND_FIXED_REFINEMENT",
        "original_gates_unchanged": True, "frozen_holds_preserved": True,
        "original_hold_count": total, "fresh_original_gate_pass": recovered, "held": total - recovered,
        "program_sha256": hashlib.sha256(args.program.read_bytes()).hexdigest(),
        "operators": rows,
    }, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
