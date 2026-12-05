"""Time exact-factor reuse on one native launch RHS and numerical controls."""

import argparse
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.io import loadmat

from profile_inner_readback import bound, pin
from vkm_world.representations.world0.native_factor_batch import NativeFactorBatch


def wall_call(function, rhs, repeats):
    elapsed = []
    for _ in range(repeats):
        begin = perf_counter()
        result = function(rhs)
        elapsed.append(perf_counter() - begin)
    return result, elapsed


def run(binding, binding_sha, goal, goal_sha, archive, output):
    source_ref = pin(binding, binding_sha)
    goal_ref = pin(goal, goal_sha)
    source = json.loads(bound(source_ref).read_bytes())
    if source["classification"] != "SPD_QUALIFIED_ADOPTED_CHOLESKY_SCOPE":
        raise ValueError("Expected the admitted native sparse Cholesky case")
    outputs = source["outputs"]
    a = sparse.load_npz(bound(outputs["A_NATIVE_CSR"])).tocsr()
    goal_matrix = sparse.load_npz(bound(goal_ref)).tocsr()
    with np.load(bound(outputs["ALGB_VECTORS"]), allow_pickle=False) as vectors:
        physical_rhs = vectors["rhs"]
        interface = vectors["interface_free"]
    n = len(physical_rhs)
    if a.shape != (n, n) or goal_matrix.shape != (31, n):
        raise ValueError("Native operator, load, or goal support mismatch")

    factor_ref = source["factors"][str(source["dt_s"])]
    factor_paths = [bound(ref) for ref in json.loads(bound(factor_ref).read_bytes())["factors"]]
    directory = {path.parent for path in factor_paths}
    if len(directory) != 1:
        raise ValueError("Existing factor files do not share one verified binding")
    sys.path.insert(0, str(archive))
    from advance_b02_pre import factor_data

    now = perf_counter()
    _, _, original = factor_data(directory.pop(), a, np.arange(n), interface)
    original_setup_s = perf_counter() - now
    now = perf_counter()
    factors = loadmat(
        bound(source["authoritative_factor_file"]), squeeze_me=True, variable_names=("L", "p", "d")
    )
    batched = NativeFactorBatch(factors["L"], factors["p"] - 1, factors["d"])
    batched_setup_s = perf_counter() - now

    rng = np.random.default_rng(413122)
    # These are numerical loads for throughput, formed on the same operator.
    # The first column is the real, held B23 correction RHS.
    errors = rng.standard_normal((n, 15))
    phase = np.linspace(0.0, 2.0 * np.pi, n)
    errors[:, :5] = np.sin(phase[:, None] * np.arange(1, 6)[None, :])
    rhs = np.column_stack((physical_rhs, a @ errors))

    def scalar_loop(columns):
        return np.column_stack([original(column) for column in columns.T])

    scalar_loop(rhs[:, :1])
    batched.solve(rhs[:, :1])
    output.mkdir(parents=True, exist_ok=False)
    program = {
        "binding": source_ref, "goal": goal_ref, "factor": factor_ref,
        "seed": 413122, "column_counts": [1, 4, 8, 16], "repeats_each": 3,
        "rhs_sources": "one actual B23 load plus five ordinal sine and ten seeded algebraic errors via A",
        "limits": {"relative_residual": 1e-10, "relative_energy_norm_error": 1e-6,
                   "max_pl12_linear_goal_error_m": 1e-8},
        "physical_advance": False,
    }
    (output / "PROGRAM.json").write_text(json.dumps(program, indent=2) + "\n", encoding="utf-8")
    rows = []
    for count in program["column_counts"]:
        loads = rhs[:, :count]
        reference, scalar_times = wall_call(scalar_loop, loads, 3)
        answer, batch_times = wall_call(batched.solve, loads, 3)
        relative = np.linalg.norm(a @ answer - loads, axis=0) / np.linalg.norm(loads, axis=0)
        delta = answer - reference
        numerator = np.maximum(0.0, np.sum(delta * (a @ delta), axis=0))
        denominator = np.sum(reference * (a @ reference), axis=0)
        if np.any(denominator <= 0):
            raise ArithmeticError("Admitted reference produced nonpositive energy")
        energy = np.sqrt(numerator / denominator)
        goal_error = float(np.max(np.abs(goal_matrix @ delta)))
        metrics = {
            "relative_residual": float(relative.max()),
            "relative_energy_norm_error": float(energy.max()),
            "max_pl12_linear_goal_error_m": goal_error,
        }
        admissible = all(np.isfinite(value) and value <= program["limits"][key]
                         for key, value in metrics.items())
        rows.append({
            "rhs_count": count, "scalar_wall_s": scalar_times, "batch_wall_s": batch_times,
            "scalar_median_s": median(scalar_times), "batch_median_s": median(batch_times),
            "median_speed_ratio_scalar_over_batch": median(scalar_times) / median(batch_times),
            "byte_identical_all_vectors": np.array_equal(reference, answer),
            "qualified": admissible, **metrics,
        })
    result = {
        "status": "SCOPED_PASS" if all(row["qualified"] for row in rows) else "HOLD",
        "scope": "exact B23 ALGB multivector Cholesky, no coupled native step claim",
        "program": pin(output / "PROGRAM.json"),
        "dof": n, "nnz": int(a.nnz),
        "scalar_setup_s": original_setup_s, "batch_setup_s": batched_setup_s,
        "routes": rows,
    }
    (output / "CHOLESKY_BATCH_RECEIPT.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return result["status"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binding", type=Path, required=True)
    parser.add_argument("--binding-sha", required=True)
    parser.add_argument("--goal", type=Path, required=True)
    parser.add_argument("--goal-sha", required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    print(run(**vars(parser.parse_args())))
