"""Project signed native elastic-cut residuals onto the fixed PL-12 goals."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.io import loadmat

from run_native_sensitivity import bound, load_vectors, matrix_digest, pin, read, write
from vkm_world.representations.world0.event_state_io import load_native_fields
from vkm_world.representations.world0.native_factor_batch import NativeFactorBatch
from vkm_world.representations.world0.native_sensitivity import (
    relative_column_residual, shifted_correction, solve_adjoint,
)


def load_parent(item, compact_to_raw, physical_scale, prolongation):
    data = load_vectors(item["form"])
    relaxed = load_vectors(item["relaxed_form"])
    # The archived elastic cell integral uses mesh-order addresses. Its signed
    # relaxed companion supplies the same local order in the compact B20 basis.
    ids = relaxed["dofs"]
    if ids.shape != data["dofs"].shape or len(np.unique(ids)) != len(ids):
        raise ValueError("Invalid compact B20 exterior addresses")
    raw = compact_to_raw[ids]
    scale = physical_scale[raw]
    np.testing.assert_array_equal(scale, relaxed["scale"])
    np.testing.assert_array_equal(data["K0"][1], np.zeros((len(ids), len(ids))))
    stiffness_defect = np.max(np.abs(data["K0"][0] - relaxed["A0"])) / np.max(np.abs(data["K0"][0]))
    if stiffness_defect > 1e-13:
        raise ValueError("Archived elastic and relaxed cut forms disagree")
    np.testing.assert_allclose(data["metrics"][4:6], [item["volume_m3"], item["mass_kg"]],
                               atol=1e-7, rtol=0.0)
    if int(data["metrics"][0]) != item["parent_id"] or data["metrics"][2] or data["metrics"][6]:
        raise ValueError("This diagnostic requires the original simple elastic parent")
    local = prolongation[raw]
    stiffness = sparse.csr_matrix(data["K0"][0] * scale[:, None] * scale)
    force = scale * data["F0"]
    return (local.T @ stiffness @ local).tocsr(), np.asarray(local.T @ force).ravel(), local, stiffness, force


def evaluate(item, source, matrix, solver, dual, goals, D, z, parent, policy):
    stiffness, force, trace, local_stiffness, local_force = parent
    rhs = force - stiffness @ z
    native_rhs = trace.T @ (local_force - local_stiffness @ (trace @ z))
    trace_defect = float(np.linalg.norm(rhs - native_rhs) / np.linalg.norm(rhs))
    answer = solver.solve(rhs)
    truth = goals @ answer
    dual_value = dual.T @ rhs
    primal_residual = float(relative_column_residual(matrix, answer, rhs))
    shifted = []
    fractions = policy["fraction_h"], policy["fraction_h"] / 2.0
    for fraction in fractions:
        plus, err_plus = shifted_correction(
            matrix, stiffness, solver.solve, fraction * rhs, -fraction,
            tolerance=policy["linear_rtol"],
        )
        minus, err_minus = shifted_correction(
            matrix, stiffness, solver.solve, -fraction * rhs, fraction,
            tolerance=policy["linear_rtol"],
        )
        fd = (goals @ (plus - minus)) / (2.0 * fraction)
        shifted.append({
            "h": fraction, "shifted_original_residual": max(err_plus, err_minus),
            "max_centered_goal_error_m_per_fraction": float(np.max(np.abs(fd - truth))),
        })
    native_work = float((trace @ answer) @ (local_force - local_stiffness @ (trace @ z)))
    reduced_work = float(answer @ rhs)
    work_error = abs(native_work - reduced_work) / max(1.0, abs(reduced_work))
    goal_error = float(np.max(np.abs(dual_value - truth)))
    shape = truth[2:]
    fd_limit = policy["goal_atol_m"] + policy["central_rtol"] * float(np.max(np.abs(truth)))
    return {
        "case_id": source["case_id"],
        "nominal_year": source["nominal_year"],
        "clock_s": source["clock_s"],
        "dt_s": source["dt_s"],
        "parent_id": item["parent_id"],
        "model_overlap_object": item["object"],
        "archived_whole_parent_cut_volume_m3": item["volume_m3"],
        "archived_whole_parent_cut_mass_kg": item["mass_kg"],
        "centered_shape_rms_mm_per_fraction": float(np.sqrt(np.mean(shape**2)) * 1e3),
        "centered_shape_max_abs_mm_per_fraction": float(np.max(np.abs(shape)) * 1e3),
        "protected_goal_m_per_fraction": truth[:2].tolist(),
        "native_goal_shape_m_per_fraction": shape.tolist(),
        "native_relative_primal_residual": primal_residual,
        "max_primal_adjoint_goal_defect_m": goal_error,
        "relative_signed_trace_action_defect": trace_defect,
        "relative_virtual_work_defect": work_error,
        "elastic_cut_rhs_scaled_coordinate_l2": float(np.linalg.norm(rhs)),
        "raw_free_backward_euler_memory_increment_l2_m_per_fraction": float(
            np.linalg.norm(D * answer) * source["dt_s"] / (policy["relaxation_s"] + source["dt_s"])
        ),
        "centered_fd": shifted,
        "qualified": primal_residual <= policy["linear_rtol"]
        and goal_error <= policy["goal_atol_m"]
        and work_error <= policy["signed_trace_rtol"]
        and trace_defect <= policy["signed_trace_rtol"]
        and shifted[-1]["max_centered_goal_error_m_per_fraction"] <= fd_limit,
    }


def run(program, output):
    start = perf_counter()
    program_ref = pin(program)
    policy = read(program_ref)
    prolongation = sparse.load_npz(bound(policy["prolongation"])).tocsr()
    basis = load_vectors(policy["compact_basis"])
    coordinates = load_vectors(policy["coordinates"])
    D, free = coordinates["D_raw"], coordinates["free_raw"]
    np.testing.assert_array_equal(basis["D"], D[basis["compact_to_raw"]])
    goals = sparse.load_npz(bound(policy["goals"])).tocsr()
    expected_dimension = len(free)
    if prolongation.shape != (len(D), expected_dimension) or goals.shape != (33, expected_dimension):
        raise ValueError("Native reports must share physical P1/D/free and 33 goals")
    parents = [load_parent(item, basis["compact_to_raw"], D, prolongation) for item in policy["parents"]]
    records = []
    factor_cache = {}
    for case in policy["cases"]:
        key = case["matrix"]["sha256"]
        if key not in factor_cache:
            matrix = sparse.load_npz(bound(case["matrix"])).tocsr()
            if matrix.shape != (expected_dimension, expected_dimension) or matrix_digest(matrix) != case["matrix"]["matrix_digest"]:
                raise ValueError("Mismatching original matrix identity for signed-C4 diagnostics")
            factors = loadmat(bound(case["factor"]), squeeze_me=True, spmatrix=True, variable_names=("L", "p", "d"))
            solver = NativeFactorBatch(factors["L"], factors["p"] - 1, factors["d"])
            dual, _, defect = solve_adjoint(matrix.T.tocsr(), solver.solve, goals.toarray().T,
                                          tolerance=policy["adjoint_rtol"], corrections=6)
            factor_cache[key] = matrix, solver, dual, float(np.max(defect))
        matrix, solver, dual, max_dual_defect = factor_cache[key]
        if case["field_representation"] == "raw_native_U":
            payload = bound(case["reference_fields"])
            with np.load(payload, allow_pickle=False) as archive:
                metadata = json.loads(archive["metadata_json"].item())
                layout = {key: archive[f"field_{key}"].shape for key in metadata["field_sha256"]}
            fields = load_native_fields(payload, layout=layout, clock_s=case["clock_s"],
                                        identity=metadata["identity"], scope=metadata["scope"])
            np.testing.assert_array_equal(fields["D"], D)
            z = fields["U"][free] / D[free]
        else:
            z = load_vectors(case["reference_fields"])["z_ref"]
        for item, parent in zip(policy["parents"], parents, strict=True):
            metrics = evaluate(item, case, matrix, solver, dual, goals, D[free], z, parent, policy)
            metrics["max_original_adjoint_residual"] = max_dual_defect
            metrics["qualified"] = metrics["qualified"] and max_dual_defect <= policy["adjoint_rtol"]
            records.append(metrics)
    result = {
        "task_id": "E06",
        "status": "SCOPED_PASS" if all(row["qualified"] for row in records) else "PARTIAL",
        "scope": "elastic signed full-parent contraction on frozen pre-origin native states and exact linear subproblems",
        "source_program": program_ref,
        "implementation": pin(Path(__file__)),
        "records": records,
        "historical_activation": "UNKNOWN",
        "physical_update_executed": False,
        "known_whole_source_object_response": False,
        "calendar_write": False,
        "elapsed_s": perf_counter() - start,
    }
    write(output, result)
    return result["status"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--program", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    print(run(**vars(cli.parse_args())))
