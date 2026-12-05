"""Run P05 tangent and adjoint checks on the native B23 fixed step."""

import argparse
import inspect
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.io import loadmat

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS / "amhf_p04"))
from native_binding import bind_origin, matrix_digest
from profile_inner_readback import bound, pin

from vkm_world.representations.world0.native_factor_batch import NativeFactorBatch
from vkm_world.representations.world0.native_sensitivity import (
    maxwell_alpha_change,
    relative_column_residual,
    shifted_correction,
    solve_adjoint,
)

ADJOINT_TOLERANCE = 1e-8
PRIMAL_TOLERANCE = 1e-9
GOAL_ATOL_M = 2e-10
GOAL_RTOL = 1e-6
BATCH_WIDTHS = (4, 8, 16, 32, 64)
BANK_TIERS = (32, 64, 128, 256)


def read(ref):
    return json.loads(bound(ref).read_bytes())


def write(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")
    return pin(path)


def load_vectors(ref):
    with np.load(bound(ref), allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def numerical_bank(matrix, interface):
    """Use independent interface modes and disjoint remaining stiffness probes."""
    interface = np.sort(np.unique(interface))
    if len(interface) < 128 or np.any(interface < 0) or np.any(interface >= matrix.shape[0]):
        raise ValueError("Missing native interface coordinates for the numerical bank")
    chosen = interface[np.linspace(0, len(interface) - 1, 128, dtype=np.intp)]
    rest = np.setdiff1d(np.arange(matrix.shape[0]), interface, assume_unique=True)
    weights = np.sqrt(matrix.diagonal())
    n = matrix.shape[0]
    groups = np.array_split(rest, 128)
    direction = np.repeat(np.arange(128, 256), [len(group) for group in groups])
    weighted = np.concatenate([weights[group] / np.linalg.norm(weights[group]) for group in groups])
    return sparse.csc_matrix(
        (np.r_[np.ones(128), weighted], (np.r_[chosen, rest], np.r_[np.arange(128), direction])),
        shape=(n, 256),
    )


def prepare(args):
    """Commit a compact, reproducible direction bank before taking measurements."""
    source_ref = pin(args.binding, args.binding_sha)
    source = read(source_ref)
    if source["scope"] != "ACTUAL_B23_CONSTRAINED_GLOBAL_MAXWELL_LINEAR_CORRECTION":
        raise ValueError("The fixed-step experiment needs exact B23 support")
    if source["classification"] != "SPD_QUALIFIED_ADOPTED_CHOLESKY_SCOPE":
        raise ValueError("Missing the existing exact SPD qualification")
    outputs = source["outputs"]
    matrix = sparse.load_npz(bound(outputs["A_NATIVE_CSR"])).tocsr()
    vectors = load_vectors(outputs["ALGB_VECTORS"])
    profile_ref = pin(args.goal, args.goal_sha)
    profile = sparse.load_npz(bound(profile_ref)).tocsr()
    goals = sparse.vstack((sparse.csr_matrix(vectors["goals_free"].T), profile), format="csr")
    if goals.shape != (33, matrix.shape[0]):
        raise ValueError("B23 must have two protected goals and 31 PL-12 shape rows")
    shape_rank = int(np.linalg.matrix_rank((profile @ profile.T).toarray(), hermitian=True))
    if shape_rank > 30:
        raise ValueError("The centered PL-12 map has an invalid rank")
    bank = numerical_bank(matrix, vectors["interface_free"])
    certificate = bank.T @ bank - sparse.eye(bank.shape[1])
    if np.max(np.abs(certificate.data), initial=0.0) > 1e-13:
        raise ArithmeticError("Numerical RHS directions are not independent")

    args.output.mkdir(parents=True, exist_ok=False)
    bank_path = args.output / "NUMERICAL_DIRECTIONS.npz"
    goals_path = args.output / "NATIVE_GOALS.npz"
    sparse.save_npz(bank_path, bank)
    sparse.save_npz(goals_path, goals)
    return write(args.output / "PROGRAM.json", {
        "scope": "exact B23 ALGB, adopted Maxwell law, fixed prior U/Q and contacts",
        "binding": source_ref,
        "profile": profile_ref,
        "goals": pin(goals_path),
        "directions": pin(bank_path),
        "direction_classes": {
            "0:128": "disjoint native interface coordinates, numerical unit RHS",
            "128:256": "disjoint other native coordinate groups, diagonal-scaled unit RHS",
        },
        "direction_basis_rank": bank.shape[1],
        "available_from": "computational numerical experiment on the origin-2004 operator",
        "physical_work_for_numerical_bank": "not a supplied force history",
        "goal_roles": ["protected × 2", "PL-12 centered P1 trace × 31"],
        "centered_profile_rank": shape_rank,
        "batch_widths": list(BATCH_WIDTHS),
        "bank_tiers": list(BANK_TIERS),
        "primal_relative_residual_limit": PRIMAL_TOLERANCE,
        "adjoint_relative_residual_limit": ADJOINT_TOLERANCE,
        "goal_atol_m": GOAL_ATOL_M,
        "goal_rtol": GOAL_RTOL,
        "probe_dt_fraction_h": 0.02,
        "max_relative_dt_fd_defect_after_halving": 1e-5,
        "max_relative_memory_fd_defect_after_halving": 1e-5,
        "criteria_frozen_before_native_solve": True,
    })


def compatible_factor(source):
    factor_ref = source["authoritative_factor_file"]
    factor_record = read(source["factors"][str(source["dt_s"])])
    if factor_ref not in factor_record["factors"]:
        raise ValueError("The original factor is absent from the source binding")
    factors = loadmat(bound(factor_ref), squeeze_me=True, spmatrix=True, variable_names=("L", "p", "d"))
    return NativeFactorBatch(factors["L"], factors["p"] - 1, factors["d"])


def measured_batch(solve, matrix, goals, adjoint, bank, count, width):
    elapsed = 0.0
    residual = 0.0
    responses = []
    differences = []
    for first in range(0, count, width):
        columns = bank[:, first:min(count, first + width)].toarray()
        start = perf_counter()
        solved = solve(columns)
        elapsed += perf_counter() - start
        residual = max(residual, float(np.max(relative_column_residual(matrix, solved, columns))))
        primal = goals @ solved
        dual = adjoint.T @ columns
        differences.append(np.abs(primal - dual))
        responses.append(primal)
    goals_values = np.column_stack(responses)
    goal_errors = np.column_stack(differences)
    limited = GOAL_ATOL_M + GOAL_RTOL * np.abs(goals_values)
    return {
        "rhs_count": count,
        "batch_width": width,
        "factor_application_wall_s": elapsed,
        "max_original_relative_residual": residual,
        "max_primal_adjoint_defect_m": float(goal_errors.max()),
        "within_preregistered_limits": bool(residual <= PRIMAL_TOLERANCE and np.all(goal_errors <= limited)),
    }, goals_values


def force_fd(matrix, solve, goals, adjoint, prolongation, vectors, registry):
    loads = load_vectors(registry["payload"])
    values = np.stack([loads[row["direction_id"]] for row in registry["directions"]])
    if values.shape != (len(registry["directions"]), len(loads["dofs"])):
        raise ValueError("The frozen E05 force rows and native support disagree")
    dofs = loads["dofs"]
    scale = vectors["D_raw"][dofs]
    np.testing.assert_array_equal(scale, loads["scale"])
    scaled_force = np.zeros((prolongation.shape[0], len(values)))
    scaled_force[dofs] = scale[:, None] * values.T
    force_rhs = -(prolongation.T @ scaled_force)
    base_rhs = vectors["rhs"]
    h = max(registry["central_checks"]["amplitudes_N"])
    tangent = solve(force_rhs)
    physical_goals = goals @ tangent
    dual = adjoint.T @ force_rhs
    metrics = []
    for j, direction in enumerate(registry["directions"]):
        errors = []
        residuals = []
        for delta in (h, h / 2.0):
            rhs = base_rhs[:, None] + np.outer(force_rhs[:, j], [delta, -delta])
            pair = solve(rhs)
            fd = (goals @ (pair[:, 0] - pair[:, 1])) / (2.0 * delta)
            errors.append(float(np.max(np.abs(fd - physical_goals[:, j]))))
            residuals.append(float(np.max(relative_column_residual(matrix, pair, rhs))))
        goal_error = float(np.max(np.abs(physical_goals[:, j] - dual[:, j])))
        bound_per_n = GOAL_ATOL_M / h + GOAL_RTOL * float(np.max(np.abs(physical_goals[:, j])))
        tangent_residual = float(relative_column_residual(matrix, tangent[:, j], force_rhs[:, j]))
        physical_motion = -scale * (prolongation[dofs] @ tangent[:, j])
        raw_work = float(values[j] @ physical_motion)
        reduced_work = float(force_rhs[:, j] @ tangent[:, j])
        work_difference = abs(raw_work - reduced_work)
        metrics.append({
            "direction_id": direction["direction_id"],
            "scope": "inner frozen-active-set response to diagnostic supplied force",
            "amplitude_h_N": h,
            "max_centered_goal_m_per_N": float(np.max(np.abs(physical_goals[2:, j]))),
            "rms_centered_goal_mm_per_h": float(np.sqrt(np.mean(physical_goals[2:, j] ** 2)) * h * 1000),
            "protected_goal_response_m_per_N": physical_goals[:2, j].tolist(),
            "fd_goal_max_abs_error_m_per_N_h_h2": errors,
            "primal_adjoint_max_abs_error_m_per_N": goal_error,
            "primal_tangent_original_relative_residual": tangent_residual,
            "fd_original_relative_residual_h_h2": residuals,
            "work_conjugacy_defect_m_per_N": work_difference,
            "within_preregistered_limits": max(errors + [goal_error]) <= bound_per_n
            and max(residuals + [tangent_residual]) <= PRIMAL_TOLERANCE
            and work_difference <= 1e-14 * max(1e-20, abs(raw_work), abs(reduced_work)),
        })
    return metrics, physical_goals


def maxwell_fd(source, model, matrix, solve, goals, adjoint, vectors, policy):
    """Differentiate the exact existing rate law with frozen prior history."""
    dt = source["dt_s"]
    rate = source["rate_per_s"]
    alpha = 1.0 / (1.0 + rate * dt)
    memory = model["forms"]["S"]
    stiffness = model["forms"]["K"]
    mismatch = memory @ vectors["q_prior_free"] - vectors["force_projected_memory"] / alpha
    relative_memory_match = float(np.linalg.norm(mismatch) / np.linalg.norm(
        vectors["force_projected_memory"] / alpha
    ))
    if relative_memory_match > 1e-13:
        raise ValueError("Native memory operator no longer matches the held hereditary load")
    rebuilt = stiffness - (1.0 - alpha) * memory
    difference = rebuilt - matrix
    max_difference = float(np.max(np.abs(difference.data), initial=0.0) / np.max(np.abs(matrix.data)))
    if max_difference > 1e-13:
        raise ValueError("Native Maxwell assembly does not recover the exact B23 A")
    # The affine-Q forcing is already pinned in D01 and scales with alpha.
    memory_load = (vectors["force_projected_memory"] + vectors["force_affine_memory"]) / alpha
    z0 = vectors["z_ref"]
    a_term = memory @ z0 - memory_load
    derivative_rhs = (-rate * alpha**2) * a_term
    tangent = solve(derivative_rhs)
    shape = goals @ tangent
    dual = adjoint.T @ derivative_rhs
    q_tangent = rate * alpha**2 * (z0 - vectors["q_prior_free"]) - (1.0 - alpha) * tangent
    tangent_residual = float(relative_column_residual(matrix, tangent, derivative_rhs))

    checks = []
    for delta in (policy["probe_dt_fraction_h"] * dt, policy["probe_dt_fraction_h"] * dt / 2.0):
        directions = []
        q_changes = []
        residuals = []
        for shift in (delta, -delta):
            weight = maxwell_alpha_change(rate, dt, shift)
            du, defect = shifted_correction(
                matrix, memory, solve, weight * a_term, weight, tolerance=PRIMAL_TOLERANCE,
            )
            directions.append(du)
            # Q at shifted dt minus Q at base dt, with cancellation evaluated analytically.
            q_changes.append(-weight * (z0 - vectors["q_prior_free"]) - (1.0 - alpha - weight) * du)
            residuals.append(defect)
        dx = (directions[0] - directions[1]) / (2.0 * delta)
        dq = (q_changes[0] - q_changes[1]) / (2.0 * delta)
        checks.append({
            "h_s": delta,
            "original_shifted_operator_relative_residual": max(residuals),
            "x_relative_fd_defect": float(np.linalg.norm(dx - tangent) / np.linalg.norm(tangent)),
            "q_relative_fd_defect": float(np.linalg.norm(dq - q_tangent) / np.linalg.norm(q_tangent)),
            "max_goal_fd_defect_m_per_s": float(np.max(np.abs(goals @ dx - shape))),
        })
    maximum_goal_delta = float(np.max(np.abs(shape - dual)))
    return {
        "scope": "time-step length derivative of the held B23 inner solve and its free Maxwell memory",
        "past_operator_or_state_changed": False,
        "finite_difference_native_pair_advanced": False,
        "delta_alpha_relation": "A(t)=A0+delta_alpha*S",
        "matrix_rebuild_max_relative_entry_defect": max_difference,
        "relative_memory_load_defect": relative_memory_match,
        "original_relative_tangent_residual": tangent_residual,
        "max_primal_adjoint_defect_m_per_s": maximum_goal_delta,
        "max_centered_goal_m_per_s": float(np.max(np.abs(shape[2:]))),
        "free_memory_physical_m_per_s_l2": float(np.linalg.norm(vectors["D_free"] * q_tangent)),
        "central_differences": checks,
        "within_preregistered_limits": tangent_residual <= PRIMAL_TOLERANCE
        and maximum_goal_delta <= GOAL_ATOL_M / dt + GOAL_RTOL * float(np.max(np.abs(shape)))
        and checks[-1]["x_relative_fd_defect"] <= policy["max_relative_dt_fd_defect_after_halving"]
        and checks[-1]["q_relative_fd_defect"] <= policy["max_relative_memory_fd_defect_after_halving"],
    }, shape


def run(args):
    started = perf_counter()
    original_ref = pin(args.output / "PROGRAM.json")
    program = read(original_ref)
    program_ref = pin(args.plan) if args.plan is not None else original_ref
    if args.plan is not None and read(program_ref)["original_program"] != original_ref:
        raise ValueError("Recovery plan does not bind the preregistered original bank")
    if program["binding"] != pin(args.binding, args.binding_sha):
        raise ValueError("Execution input is not the preregistered native binding")
    if program["profile"] != pin(args.goal, args.goal_sha):
        raise ValueError("Execution input is not the preregistered nominal profile")
    source = read(program["binding"])
    matrix = sparse.load_npz(bound(source["outputs"]["A_NATIVE_CSR"])).tocsr()
    if matrix_digest(matrix) != source["outputs"]["A_NATIVE_CSR"]["matrix_digest"]:
        raise ValueError("Native operator canonical digest mismatch")
    goals = sparse.load_npz(bound(program["goals"])).tocsr()
    trial_basis = sparse.load_npz(bound(program["directions"])).tocsc()
    # With the same independent coordinates, this extra bank supplies compatible
    # manufacturing loads with known solutions and well-resolved true residuals.
    bank = (matrix @ trial_basis).tocsc() if args.plan is not None else trial_basis
    vectors = load_vectors(source["outputs"]["ALGB_VECTORS"])
    prolong = sparse.load_npz(bound(source["outputs"]["P_NATIVE_CSR"])).tocsr()
    registry_ref = pin(args.registry, args.registry_sha)
    registry = read(registry_ref)
    _, origin, _, _, _, _ = bind_origin(args)
    if origin.recipe_sha256 != source["rock_recipe_sha256"]:
        raise ValueError("Fixed Maxwell reload changed the authoritative rock operator")
    start = perf_counter()
    solver = compatible_factor(source)
    solver_setup_s = perf_counter() - start
    start = perf_counter()
    adjoint, initial, defect = solve_adjoint(
        matrix.T.tocsr(), solver.solve, goals.toarray().T,
        tolerance=program["adjoint_relative_residual_limit"],
    )
    adjoint_wall_s = perf_counter() - start
    if np.max(defect) > program["adjoint_relative_residual_limit"]:
        raise ArithmeticError(f"Original transpose residual remains {np.max(defect):.3e}")
    timings = [measured_batch(solver.solve, matrix, goals, adjoint, bank, 64, width)[0]
               for width in program["batch_widths"]]
    eligible = [row for row in timings if row["within_preregistered_limits"]]
    chosen = min(eligible or timings, key=lambda row: row["factor_application_wall_s"])["batch_width"]
    tiers = [measured_batch(solver.solve, matrix, goals, adjoint, bank, count, chosen)
             for count in program["bank_tiers"]]
    numerical_rows, numerical_goals = zip(*tiers, strict=True)

    physical_rows, physical_goals = force_fd(matrix, solver.solve, goals, adjoint, prolong, vectors, registry)
    maxwell_result, maxwell_goals = maxwell_fd(
        source, origin.model, matrix, solver.solve, goals, adjoint, vectors, program,
    )

    responses = args.output / "GOAL_RESPONSES.npz"
    np.savez(
        responses, numerical_goals=numerical_goals[-1],
        diagnostic_force_goals_m_per_N=physical_goals, maxwell_goals_m_per_s=maxwell_goals,
    )
    passed = all(row["within_preregistered_limits"] for row in [
        *numerical_rows, *physical_rows, maxwell_result,
    ])
    report = {
        "task_id": "E06",
        "status": "SCOPED_PASS" if passed else "HOLD",
        "scope": "fixed B23 inner correction and free Maxwell update; no new native world or coupled sensitivity claimed",
        "program": program_ref,
        "original_program": original_ref,
        "e05_registry": registry_ref,
        "published_outputs": {
            "goal_responses": pin(responses),
            "numerical_bank": program["directions"],
            "native_goals": program["goals"],
        },
        "implementation": pin(Path(__file__)),
        "sensitivity_implementation": pin(inspect.getsourcefile(solve_adjoint)),
        "clock_s": source["clock_s"],
        "native_operator_size": matrix.shape[0],
        "nnz": int(matrix.nnz),
        "factor_setup_wall_s": solver_setup_s,
        "adjoint_wall_s": adjoint_wall_s,
        "adjoint_before_relative_residual": initial.tolist(),
        "adjoint_after_relative_residual": defect.tolist(),
        "batch_width_comparison_64_rhs": timings,
        "chosen_width": chosen,
        "ladder": numerical_rows,
        "diagnostic_force_checks": physical_rows,
        "derived_maxwell_check": maxwell_result,
        "calendar_write": False,
        "post_origin_observation_access": False,
        "execution_wall_s": perf_counter() - started,
    }
    write(args.output / "E06_CPU_TANGENT.json", report)
    return report["status"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("prepare", "solve"))
    for name in ("binding", "goal", "output", "history", "public", "p03", "registry"):
        cli.add_argument(f"--{name}", type=Path, required=name in {"binding", "goal", "output"})
    for name in ("binding-sha", "goal-sha", "registry-sha"):
        cli.add_argument(f"--{name}", required=name != "registry-sha")
    cli.add_argument("--plan", type=Path, help="Predeclared compatible-bank recovery plan")
    cli.add_argument("--max-wall-s", type=int, default=600)
    args = cli.parse_args()
    if args.phase == "solve" and not all((args.history, args.public, args.p03, args.registry, args.registry_sha)):
        cli.error("solve requires the frozen E05 registry, public sources, and the bound native origin")
    print(prepare(args) if args.phase == "prepare" else run(args))
