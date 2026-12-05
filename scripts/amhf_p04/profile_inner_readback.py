"""Verify the PL-12 goal on an already admitted B23 inner linear solve."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy import sparse

from vkm_world.representations.world0.kernel_alignment import linear_goal_errors


def pin(path, expected=None):
    path = Path(path).resolve(strict=True)
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if expected is not None and actual != expected:
        raise ValueError(f"Hash mismatch: {path.name}")
    return {"path": str(path), "sha256": actual}


def bound(ref):
    return Path(pin(ref["path"], ref["sha256"])["path"])


def load_profile_maps(path, vectors, prolongation):
    with np.load(path, allow_pickle=False) as support:
        weights = support["shape_weights"]
        vertical = support["raw_vertical_dofs"]
        scale = support["physical_scale"]
    if weights.shape != (31, len(vertical)) or not np.isfinite(weights).all():
        raise ValueError("The fixed profile must have 31 finite station rows")
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-12, rtol=0.0)
    np.testing.assert_array_equal(scale, vectors["D_raw"][vertical])
    free = vectors["free_raw"]
    inverse = np.full(prolongation.shape[0], -1, dtype=int)
    inverse[free] = np.arange(len(free))
    if len(np.unique(vertical)) != len(vertical) or np.any(inverse[vertical] < 0):
        raise ValueError("PL-12 surface is not on distinct free exterior modes")
    expected = sparse.csr_matrix(
        (np.ones(len(vertical)), (np.arange(len(vertical)), inverse[vertical])),
        shape=(len(vertical), len(free)),
    )
    trace = prolongation[vertical]
    if trace.shape != expected.shape or (trace != expected).nnz:
        raise ValueError("Native constraint map changed the exterior vertical trace")
    # x is subtracted in uref. Positive x therefore gives a positive-down
    # contribution. D converts the solve coordinates to physical trace units.
    uncentered = sparse.csr_matrix(weights * scale[None, :]) @ trace
    mean_free = sparse.csr_matrix(np.eye(len(weights)) - 1.0 / len(weights)) @ uncentered
    return uncentered, mean_free


def run(binding_path, binding_sha, support_path, support_sha, archive, output):
    start = perf_counter()
    binding_ref = pin(binding_path, binding_sha)
    source = json.loads(bound(binding_ref).read_bytes())
    if (source["scope"] != "ACTUAL_B23_CONSTRAINED_GLOBAL_MAXWELL_LINEAR_CORRECTION"
            or source["classification"] != "SPD_QUALIFIED_ADOPTED_CHOLESKY_SCOPE"):
        raise ValueError("The reference solve must be an admitted B23 SPD subproblem")
    paths = source["outputs"]
    support_ref = pin(support_path, support_sha)
    matrix = sparse.load_npz(bound(paths["A_NATIVE_CSR"])).tocsr()
    prolong = sparse.load_npz(bound(paths["P_NATIVE_CSR"])).tocsr()
    with np.load(bound(paths["ALGB_VECTORS"]), allow_pickle=False) as vectors:
        uncentered, goal = load_profile_maps(bound(support_ref), vectors, prolong)
        rhs = vectors["rhs"]
        reference = vectors["x_ref"]
        interface = vectors["interface_free"]
    size = matrix.shape[0]
    indices = np.arange(size)
    if matrix.shape != (size, size) or rhs.shape != (size,) or reference.shape != rhs.shape:
        raise ValueError("Solver export dimensions disagree")

    factor_binding = source["factors"][str(source["dt_s"])]
    factor_paths = [bound(ref) for ref in json.loads(bound(factor_binding).read_bytes())["factors"]]
    factor_dirs = {path.parent for path in factor_paths}
    if len(factor_dirs) != 1:
        raise ValueError("Cholesky files do not share the verified factor binding")
    sys.path.insert(0, str(archive))
    from advance_b02_pre import factor_data

    _, _, solve = factor_data(factor_dirs.pop(), matrix, indices, interface)

    def adjoint_solve(columns):
        return np.column_stack([solve(column) for column in columns.T])

    surface = np.unique(goal.indices)
    other = np.setdiff1d(indices, surface, assume_unique=True)
    zero_correction = np.zeros_like(rhs)
    result = linear_goal_errors(
        matrix, rhs, zero_correction, goal.toarray(),
        {"surface_functional_coordinates": surface, "remaining_solve_coordinates": other},
        adjoint_solve=adjoint_solve, adjoint_rtol=1e-8,
    )
    direct = goal @ reference
    exact_tolerance_m = 2e-12
    np.testing.assert_allclose(result.signed, direct, atol=exact_tolerance_m, rtol=0.0)
    if np.any(np.abs(result.signed) > result.conservative + exact_tolerance_m):
        raise ArithmeticError("Goal-weighted residual terms do not enclose their sum")

    output.mkdir(parents=True, exist_ok=False)
    goal_path = output / "PL12_FREE_GOAL_OPERATOR.npz"
    sparse.save_npz(goal_path, goal)
    uncentered_values = uncentered @ reference
    receipt = {
        "status": "SCOPED_PASS",
        "scope": "exact B23 inner step goal check on the preregistered nominal PL-12 support",
        "physical_admission": False,
        "full_nonlinear_goal_error_bounded": False,
        "lineage": {"binding": binding_ref, "support": support_ref, "factor": factor_binding},
        "operator_shape": list(matrix.shape),
        "operator_nnz": int(matrix.nnz),
        "clock_s": source["clock_s"],
        "dt_s": source["dt_s"],
        "stations": len(direct),
        "goal": pin(goal_path),
        "qualification_tolerance_m": exact_tolerance_m,
        "adjoint_relative_residual_limit": 1e-8,
        "adjoint_relative_residual": result.adjoint_relative_residual,
        "max_adjoint_direct_defect_m": float(np.max(np.abs(result.signed - direct))),
        "zero_correction_vs_oracle_inner_goal_max_m": float(np.max(np.abs(direct))),
        "zero_correction_vs_oracle_inner_goal_rms_m": float(np.sqrt(np.mean(direct**2))),
        "zero_correction_vs_oracle_inner_goal_abs_conservative_max_m": float(
            np.max(result.conservative)
        ),
        "uncentered_reference_mean_m": float(uncentered_values.mean()),
        "uncentered_reference_max_abs_m": float(np.max(np.abs(uncentered_values))),
        "diagnostic_field_or_post_origin_inputs": False,
        "wall_s": perf_counter() - start,
    }
    with (output / "PL12_INNER_GOAL_READBACK.json").open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binding-path", type=Path, required=True)
    parser.add_argument("--binding-sha", required=True)
    parser.add_argument("--support-path", type=Path, required=True)
    parser.add_argument("--support-sha", required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(run(**vars(parser.parse_args()))))
