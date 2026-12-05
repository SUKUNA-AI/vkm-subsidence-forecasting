"""Exact-factor shift-invert measurement, protected Galerkin action and controls."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.io import loadmat
from scipy.linalg import eigh
from scipy.sparse.linalg import LinearOperator, cg, eigsh

from vkm_world.representations.world0.batched_native_pcg import equilibrate, verify_original
from vkm_world.representations.world0.global_mechanics import GlobalAction, native_operator_digest
from vkm_world.representations.world0.native_factor_batch import NativeFactorBatch
from vkm_world.representations.world0.solver_capability import CholeskyBinding, classify, fixed_jacobi, matrix_fingerprint

from oracle_audit import checked


def energy_orthonormal(matrix, vectors, relative_cutoff):
    gram = vectors.T @ (matrix @ vectors)
    gram = 0.5 * (gram + gram.T)
    values, mixing = eigh(gram)
    keep = values > relative_cutoff * values[-1]
    return (vectors @ mixing[:, keep]) / np.sqrt(values[keep])


def binding(record, pack_ref, matrix, recipe_sha256, lower, diagonal, permutation):
    rng = np.random.default_rng(97018)
    probes = rng.standard_normal((matrix.shape[0], 4))
    physical = np.empty_like(probes)
    proper_scale = diagonal[permutation, None]
    physical[permutation] = proper_scale * probes
    expected = proper_scale * (matrix @ physical)[permutation]
    factor_result = lower @ (lower.T @ probes)
    defect = float(np.linalg.norm(expected - factor_result) / np.linalg.norm(expected))
    dt_s = int(record["id"].rsplit("_", 1)[-1])
    conclusion = CholeskyBinding(
        matrix_sha256=matrix_fingerprint(matrix), factor_sha256=record["original_factor"]["sha256"],
        recipe_sha256=recipe_sha256, evidence_sha256=pack_ref["sha256"],
        dt_s=dt_s, shape=matrix.shape,
        minimum_scaled_pivot=float(np.min(lower.diagonal())**2),
        factor_action_error=defect, evidence_tolerance=1e-10,
    )
    capability = classify(matrix, cholesky=conclusion, dt_s=dt_s)
    if capability.system_class != "SPD":
        raise RuntimeError(f"Exact factor original-class proof failed: {capability.proof}")
    return capability, defect


def projection_metrics(action, matrix, basis):
    identity = action.operator_sha256
    projected = np.column_stack([action.project(column, operator_sha256=identity) for column in basis.T])
    error = basis - projected
    error_energy = np.sum(error * (matrix @ error), axis=0)
    full_energy = np.sum(basis * (matrix @ basis), axis=0)
    return (error_energy / full_energy).tolist()


def measured_solve(matrix, scaled, w, rhs, oracle, goals, preconditioner, maxiter):
    count = 0

    def counted(_):
        nonlocal count
        count += 1

    def candidate_precondition(vector):
        return preconditioner @ (vector / w) / w

    start = perf_counter()
    scaled_preconditioner = LinearOperator(scaled.shape, matvec=candidate_precondition, dtype=float)
    y, code = cg(scaled, w * rhs, M=scaled_preconditioner, rtol=2e-12, maxiter=maxiter, callback=counted)
    answer = w * y
    elapsed = perf_counter() - start
    gate = verify_original(matrix, rhs[:, None], answer[:, None], oracle[:, None], goals)
    return {"iterations": count, "scipy_status": code, "seconds": elapsed, "original_gate": gate}


def measure(program, record, pack_ref, out):
    matrix = sparse.load_npz(checked(record["exact_matrix"])).tocsr()
    matrix_id = native_operator_digest(matrix)
    if matrix_id != record["exact_matrix"]["matrix_digest"]:
        raise ValueError("Changed original operator")
    goals = sparse.load_npz(checked(record["goals"])).tocsr()
    t = perf_counter()
    factor_path = checked(record["original_factor"])
    factor_data = loadmat(factor_path, squeeze_me=True, spmatrix=True, variable_names=("L", "p", "d"))
    permutation = factor_data["p"] - 1
    recipe_path = checked(program["recipe"])
    recipe_sha = program["recipe"]["sha256"]
    if "recipe_identity" in program:
        recipe_record = json.loads(recipe_path.read_text(encoding="utf-8-sig"))
        if recipe_record.get("rock_recipe_sha256") != program["recipe_identity"]:
            raise ValueError("Pinned native recipe stamp differs from execution binding")
        recipe_sha = program["recipe_identity"]
    capability, factor_defect = binding(
        record, pack_ref, matrix, recipe_sha, factor_data["L"], factor_data["d"], permutation
    )
    factor = NativeFactorBatch(factor_data["L"], permutation, factor_data["d"])
    del factor_data
    exact_factor_s = perf_counter() - t
    scaled, diagonal_scale, symmetry_defect = equilibrate(matrix)
    w = 1.0 / diagonal_scale
    solve_calls = 0

    def inverse(rhs):
        nonlocal solve_calls
        solve_calls += 1
        return factor.solve(rhs / w) / w

    rng = np.random.default_rng(program["seed"])
    rank = program["rank"]
    t = perf_counter()
    eigenvalues, vectors_y = eigsh(
        scaled, k=rank, sigma=0.0, which="LM",
        OPinv=LinearOperator(matrix.shape, matvec=inverse, dtype=np.float64),
        tol=program["eigsh_tolerance"], ncv=2 * rank + 5, maxiter=program["max_eigen_iterations"],
        v0=rng.standard_normal(matrix.shape[0]),
    )
    eigen_s = perf_counter() - t
    print(f"{record['id']} shift-invert: {solve_calls} solves, {eigen_s:.3f}s", flush=True)
    residual = np.linalg.norm(scaled @ vectors_y - vectors_y * eigenvalues, axis=0)
    if np.any(eigenvalues <= 0):
        raise ValueError("Nonpositive pivot in qualified SPD spectral experiment")
    slow_raw = w[:, None] * vectors_y

    t = perf_counter()
    goals_x = factor.solve(goals.T.toarray())
    cutoff = program["energy_rank_relative_cutoff"]
    protected = energy_orthonormal(matrix, goals_x, cutoff)
    slow_perp = slow_raw - protected @ (protected.T @ (matrix @ slow_raw))
    additional = energy_orthonormal(matrix, slow_perp, cutoff)
    combined = np.column_stack((protected, additional))
    base = fixed_jacobi(matrix)
    combined_action = GlobalAction(matrix, capability, combined, base=base, balanced=True)
    protected_and_modes_s = perf_counter() - t
    comparable = GlobalAction(
        matrix, capability,
        sparse.diags(w) @ sparse.load_npz(checked(record["bases"]["LEARNED"])),
    )
    coverage = {
        "frozen_g56_slow_mode_energy_left": projection_metrics(comparable, matrix, slow_raw),
        "protected_global_slow_mode_energy_left": projection_metrics(combined_action, matrix, slow_raw),
        "protected_goal_energy_left": projection_metrics(combined_action, matrix, goals_x),
    }

    payload = out / "SPECTRAL_BASIS.npz"
    np.savez(payload, global_modes=slow_raw, goal_span=protected, global_protected_basis=combined)
    with payload.open("rb") as stream:
        basis_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    basis_metrics = {
        "operator": record["id"], "matrix_sha256": matrix_id, "recipe_sha256": recipe_sha,
        "pre_origin_training_use_verified_by_other_gate": False,
        "shape": matrix.shape, "factor_action_defect": factor_defect,
        "rank": combined_action.rank, "goals_rank": protected.shape[1],
        "max_relative_ritz_residual": float(np.max(residual / eigenvalues)),
        "max_slow_energy_left": max(coverage["protected_global_slow_mode_energy_left"]),
        "max_goal_energy_left": max(coverage["protected_goal_energy_left"]),
        "basis": str(payload), "basis_sha256": basis_sha,
    }
    basis_ok = (
        basis_metrics["max_relative_ritz_residual"] <= 2e-7
        and basis_metrics["max_slow_energy_left"] <= 1e-10
        and basis_metrics["max_goal_energy_left"] <= 1e-10
    )
    basis_metrics["status"] = "BASIS_NUMERICALLY_QUALIFIED" if basis_ok else "HOLD"
    (out / "E03_BASIS_READY.json").write_text(json.dumps(basis_metrics, indent=2) + "\n", encoding="utf-8")
    if not basis_ok:
        raise ValueError("Ritz or protected span qualification failed")

    # Use one predeclared manufactured RHS and two archived qualified
    # diagnostic cases. No observations enter this program.
    a_operator = combined_action.as_preconditioner().operator
    tests = []
    x_known = rng.standard_normal(matrix.shape[0]) * w
    samples = [("manufactured", matrix @ x_known, x_known)]
    with np.load(checked(record["rhs"]), allow_pickle=False) as archive:
        for i in record["qualified_oracle_rhs_indices"][:2]:
            samples.append((f"archive:{i}", archive["original_rhs"][:, i], archive["original_reference"][:, i]))
    print(f"{record['id']} projection check complete, balance solves starting", flush=True)
    for label, rhs, exact in samples:
        tests.append({
            "case": label,
            "jacobi": measured_solve(matrix, scaled, w, rhs, exact, goals, base.operator, program["pcg_limit"]),
            "global_balanced": measured_solve(matrix, scaled, w, rhs, exact, goals, a_operator, program["pcg_limit"]),
        })
    result = {
        "status": "NUMERICAL_TESTED", "record": record["id"], "matrix_sha256": matrix_id,
        "shape": matrix.shape, "nnz": matrix.nnz, "matrix_role": program["matrix_role"],
        "physical_admission": False, "factor_action_defect": factor_defect, "factor_open_s": exact_factor_s,
        "scaling_symmetry_defect": symmetry_defect, "shift_invert_solves": solve_calls,
        "ritz_eigenvalues": eigenvalues.tolist(), "ritz_abs_residuals": residual.tolist(),
        "max_relative_ritz_residual": float(np.max(residual / eigenvalues)),
        "spectral_s": eigen_s, "protected_and_modes_s": protected_and_modes_s,
        "gauss_rank": combined_action.rank, "goal_rank": protected.shape[1],
        "gram_condition": combined_action.gram_condition, "coverage": coverage,
        "compared_solves": tests, "basis": str(payload), "basis_sha256": basis_sha,
    }
    (out / "E03_RESULT.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print({key: value for key, value in result.items() if key not in {"coverage", "compared_solves"}}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    program = json.loads(args.program.read_text(encoding="utf-8-sig"))
    pack_ref = program["pack"]
    pack = json.loads(checked(pack_ref).read_text(encoding="utf-8"))
    record, = (value for value in pack["operators"] if value["id"] == program["operator"])
    args.out.mkdir(parents=True, exist_ok=False)
    measure(program, record, pack_ref, args.out)


if __name__ == "__main__":
    main()
