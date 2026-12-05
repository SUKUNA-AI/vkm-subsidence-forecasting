"""Optional P07 global candidate for the existing native solver dispatcher."""

from collections.abc import Mapping
import hashlib
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from scipy.sparse.linalg import LinearOperator, cg

from native_dispatch import Cost, Route, TrialSolution, put_receipt
from vkm_world.representations.world0.batched_native_pcg import equilibrate
from vkm_world.representations.world0.global_mechanics import GlobalAction, native_operator_digest
from vkm_world.representations.world0.solver_capability import Capability, fixed_jacobi, matrix_fingerprint


KEY = "P07_BALANCED_GLOBAL_GALERKIN"


def _bind_basis(artifact, matrix, matrix_sha256, limit):
    report = artifact["result"]
    witness = artifact["basis"]
    if native_operator_digest(matrix) != matrix_sha256 or witness["matrix_sha256"] != matrix_sha256:
        raise ValueError("Measured global basis belongs to a different operator")
    basis_path = Path(witness["basis"])
    with basis_path.open("rb") as stream:
        basis_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    if basis_sha != witness["basis_sha256"]:
        raise ValueError("Pinned global basis changed")
    if (
        witness["status"] != "BASIS_NUMERICALLY_QUALIFIED"
        or report["matrix_sha256"] != matrix_sha256
        or report["basis_sha256"] != witness["basis_sha256"]
        or witness["factor_action_defect"] > 1e-10
    ):
        raise ValueError("Missing complete measured spectral and factor evidence")
    canonical, diagonal_scale, defect = equilibrate(matrix)
    capability = Capability(
        matrix_fingerprint(matrix), "SPD", "PCG",
        "exact native original Cholesky proven in the pinned paired basis experiment",
        None, symmetric_part_defect=defect,
    )
    with np.load(basis_path, allow_pickle=False) as archive:
        z = archive["global_protected_basis"]
    action = GlobalAction(matrix, capability, z, base=fixed_jacobi(matrix), balanced=True)
    original_preconditioner = action.as_preconditioner().operator
    w = 1.0 / diagonal_scale
    scaled_preconditioner = LinearOperator(
        matrix.shape,
        matvec=lambda rhs: (original_preconditioner @ (rhs.ravel() / w)) / w,
        dtype=np.float64,
    )

    def solve(rhs, context):
        if context.operator_sha256 != matrix_sha256 or context.recipe_sha256 != witness["recipe_sha256"]:
            raise ValueError("Current physical context differs from measured global binding")
        iterations = 0

        def counted(_):
            nonlocal iterations
            iterations += 1

        # The existing hook performs the original operator, state, time, energy
        # and goal checks after this proposed deterministic solve.
        scaled_solution, code = cg(
            canonical, w * rhs, M=scaled_preconditioner,
            rtol=2e-12, maxiter=limit, callback=counted,
        )
        if code != 0:
            return TrialSolution(w * scaled_solution, "DETERMINISTIC", iterations, "PCG_LIMIT")
        return TrialSolution(w * scaled_solution, "DETERMINISTIC", iterations)

    return solve


def bind_native_routes(*, adopted, bound, matrix_sha256, binding, factor_profile, config, output):
    """Reuse exact route/authority selection, including its pessimistic cost bound."""
    direct, candidates, capabilities, experiment = {}, {}, {}, {}
    observations = {"global": {}, "operator_authority": binding["rock_recipe_sha256"]}
    if not isinstance(config, Mapping):
        raise ValueError("Expected executable global solver configuration")
    limit = config.get("iteration_limit", 4200)
    if type(limit) is not int or not 1 <= limit <= 5000:
        raise ValueError("Invalid measured PCG interval limit")
    for dt, digest in matrix_sha256.items():
        key = str(dt)
        source = config["operators"][key]
        measured = adopted.read(adopted.pin(source["result"]["path"], source["result"]["sha256"]))
        basis = adopted.read(adopted.pin(source["basis"]["path"], source["basis"]["sha256"]))
        baseline = adopted.read(adopted.pin(source["direct"]["path"], source["direct"]["sha256"]))
        if (
            measured["matrix_sha256"] != digest or basis["matrix_sha256"] != digest
            or baseline["matrix_sha256"] != digest or baseline["dt_s"] != dt
            or baseline["all_original_gates_pass"] is not True
            or basis["recipe_sha256"] != bound.recipe_sha256
        ):
            raise ValueError("Costs and current native operator do not share exact support")
        times = [float(t) for t in baseline["checked_direct_seconds_per_rhs"]]
        if len(times) < 3 or not all(np.isfinite(t) and t > 0 for t in times):
            raise ValueError("Need three measured positive direct timings per RHS")
        pessimistic = float(np.quantile(times, 0.95))
        remaining = 1 if dt == max(matrix_sha256) else 2
        direct[dt] = Cost(
            baseline["cold_open_seconds"], pessimistic, pessimistic - median(times),
            remaining, dt in bound.factors, True,
        )
        choice = [pair["global_balanced"] for pair in measured["compared_solves"]]
        observations["global"][key] = {
            "held_or_unqualified": any(not item["original_gate"]["accepted"][0] for item in choice),
            "cost_seconds": [item["seconds"] for item in choice],
            "baseline": source["direct"], "solve": source["result"], "basis": source["basis"],
            "setup_includes_measured_spectral_basis": True,
            "runtime_is_solver_lower_bound": any("gate_seconds" not in item for item in choice),
        }
        candidates[dt] = []
        if not choice or observations["global"][key]["held_or_unqualified"]:
            continue
        if basis["status"] != "BASIS_NUMERICALLY_QUALIFIED":
            continue
        capabilities[dt] = Capability(
            digest, "SPD", "PCG", "native Cholesky and pinned global original gates", None
        )
        choice_times = [item["seconds"] + item.get("gate_seconds", 0.0) for item in choice]
        warm = float(np.quantile(choice_times, 0.95))
        if observations["global"][key]["runtime_is_solver_lower_bound"]:
            if min(choice_times) <= direct[dt].upper():
                observations["global"][key]["cost_disposition"] = "HOLD_INCOMPLETE_TOTAL_COST"
                continue
            observations["global"][key]["cost_disposition"] = "DIRECT_BEATS_OPTIMISTIC_GLOBAL_LOWER_BOUND"
        cost = Cost(
            measured["spectral_s"] + measured["protected_and_modes_s"] + measured["factor_open_s"],
            warm, warm - median(choice_times), remaining, False, len(choice_times) >= 3,
        )
        admission = Path(output) / f"P07_GLOBAL_QUALIFICATION_{dt}.json"
        put_receipt(admission, dict(
            status="SCOPED_PASS", scope="NATIVE_NUMERICAL_DISPATCH_ADMISSION",
            matrix_sha256=digest, dt_s=dt, kind="DETERMINISTIC", original_operator_guard=True,
            selected_from_actual_timing_and_guard_trials=True, measured=source,
        ))
        proof = adopted.pin(admission)
        cache = {}

        def trial(rhs, context, *, step=dt, identity=digest, evidence=(measured, basis), cache=cache):
            if step not in cache:
                start = perf_counter()
                cache[step] = _bind_basis(
                    {"result": evidence[0], "basis": evidence[1]}, bound.factor(step)["A"], identity, limit
                )
                observations["global"][str(step)]["lazy_runtime_setup_s"] = perf_counter() - start
            return cache[step](rhs, context)

        candidates[dt].append(Route(
            KEY, "DETERMINISTIC", digest, dt, frozenset({"SPD"}),
            admission, proof["sha256"], cost, None, context_action=trial,
        ))
    return candidates, capabilities, direct, experiment, {}, observations
