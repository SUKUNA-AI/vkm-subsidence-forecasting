"""Read back frozen G57 numerical gates before any actual G58 candidate call."""

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np

from train_fixed_coarse import checked, ref, save_json


def exact_accepted(gates):
    if gates["goal_gate_applicable"] is not True:
        raise ValueError("G58 numerical eligibility must include the actual PL-12 operator")
    arrays = [gates[key] for key in ("accepted", "relative_residual", "relative_energy_norm_error",
                                   "goal_max_abs_error_m")]
    admitted = 0
    for accepted, residual, energy, goal in zip(*arrays, strict=True):
        if not accepted:
            continue
        if not 0 <= residual <= 1e-10 or not 0 <= energy <= 1e-6 or not 0 <= goal <= 1e-8:
            raise ValueError("Reported numerical acceptance contradicts the actual gates")
        admitted += 1
    return admitted


def costs(route):
    sample = [item["actual_total_s"] for item in route["scalar"]]
    if not sample or not all(np.isfinite(value) and value > 0 for value in sample):
        raise ValueError("Missing or unusable scalar costs")
    q95 = float(np.quantile(sample, 0.95))
    return q95, q95 - median(sample)


def build(plan_path, evaluations, output):
    plan_ref = ref(plan_path)
    plan = json.loads(plan_path.read_bytes())
    frozen_model = plan["frozen_model"]
    checked(frozen_model)
    operators = {}
    pending = []
    for path in evaluations:
        report = json.loads(path.read_bytes())
        identity = report["operator_id"]
        if not identity.startswith("B23_D01_DT_") or identity not in plan["operators"]:
            raise ValueError("Only exact adopted B23 G57 operands can qualify the actual G58 pair")
        dt = int(identity.rsplit("_", 1)[-1])
        if report["status"] != "SCOPED_PASS":
            pending.append(dict(dt_s=dt, status=report["status"], source=ref(path)))
            continue
        if (report["scope"] != "FROZEN_COARSE_WHOLE_NATIVE_MATCHED_NUMERICAL"
                or report["model"] != frozen_model or report["plan"] != plan_ref
                or report["field_labels_opened"] is not False
                or report["goal_contract"] != "PROTECTED_GOALS_PLUS_CENTERED_PL12"):
            raise ValueError("G57 receipts do not bind the same frozen B23 plan and goals")
        learned, = [route for route in report["solver_routes"] if route["method"] == "learned_coarse"]
        authority, = [route for route in report["solver_routes"] if route["method"] == "exact_cpu_cholesky"]
        a_count = exact_accepted(authority["pack"]["trial_gates"])
        if a_count != len(report["cases"]):
            raise ValueError("Exact original factor is not qualified for every fresh matched column")
        learned_count = exact_accepted(learned["pack"]["trial_gates"])
        l_p95, l_uncertainty = costs(learned)
        a_p95, a_uncertainty = costs(authority)
        setup = learned["setup_s"] + learned.get("materialized_setup_s", 0.0) + report["matrix_setup_s"]
        operators[str(dt)] = dict(
            operator_id=identity, matrix_digest=report["operator"]["matrix_digest"],
            original_A_used_in_acceptance=True, native_spd_original_factor_verified=True,
            goal_gate_applicable=True, goal_reference=report["goal_ref"],
            learned_accepted_columns=learned_count, held_fresh_columns=len(report["cases"]),
            basis_receipt=report["basis_receipt"], scope_receipt=ref(path), learned_setup_s=setup,
            learned_solve_p95_s=l_p95, learned_timing_uncertainty_s=l_uncertainty,
            direct_setup_s=report["authoritative_factor"]["cold_verify_and_reopen_s"],
            direct_solve_p95_s=a_p95, direct_timing_uncertainty_s=a_uncertainty,
            default_cost_includes_measured_fallbacks=True,
        )
    half_durations = [duration for duration in operators if int(duration) * 2 in map(int, operators)]
    eligible_half = any(operators[duration]["learned_accepted_columns"] > 0 for duration in half_durations)
    status = "SCOPED_PASS" if eligible_half else "HOLD"
    save_json(output, dict(
        task="G58", scope="P05_G57_ORIGINAL_GUARDS_NATIVE_NUMERICAL_ADMISSION", status=status,
        target="native paired B23 path; actual commit requires an eligible half solver",
        frozen_model=frozen_model, frozen_plan=plan_ref, operators=operators, pending=pending,
        field_values_used=False, candidate_native_physical_step_run=False,
        mechanism_at_FP64_floor_checked_inside_actual_solver=True, source=ref(Path(__file__)),
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True, action="append")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.plan, args.evaluation, args.output)
