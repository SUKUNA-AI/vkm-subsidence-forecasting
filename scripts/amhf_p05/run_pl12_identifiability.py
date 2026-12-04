"""Rank-aware development identifiability on verified, detached native branches."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from run_s0_ablation import check, development_array, digest, read, YEARS

NOMINAL_CLOCK = {1992: 1861898400, 1995: 1956571200, 2004: 2240589600}
MILLIMETRES_PER_METRE = 1000.
NUMERICAL_FD_FLOOR_MM = 5e-7


def mean_free(a):
    return a - np.mean(a, axis=-1, keepdims=True)


def difference_operator(n, epochs):
    center = np.eye(n) - np.ones((n, n)) / n
    change = np.column_stack((-np.ones(epochs - 1), np.eye(epochs - 1)))
    return np.kron(change, center)


def project_matrix(jacobian, residual, discrepancy):
    u, s, vt = np.linalg.svd(jacobian, full_matrices=True)
    if discrepancy is None:
        sv_floor = max(NUMERICAL_FD_FLOOR_MM, np.finfo(float).eps * max(jacobian.shape) * s[0])
    else:
        sv_floor = max(NUMERICAL_FD_FLOOR_MM, discrepancy)
    rank = int(np.count_nonzero(s > sv_floor))
    projection = u[:, :rank] @ (u[:, :rank].T @ residual)
    return {
        "singular_values_mm_per_scaled_amplitude": s.tolist(),
        "singular_value_threshold_mm_per_scaled_amplitude": float(sv_floor),
        "rank_at_threshold": rank,
        "column_count": jacobian.shape[1],
        "null_dimension_at_threshold": jacobian.shape[1] - rank,
        "null_directions_in_scaled_coordinates": vt[rank:].tolist(),
        "retained_condition_number": float(s[0] / s[rank - 1]) if rank else None,
        "original_residual_rms_mm": float(np.linalg.norm(residual) / np.sqrt(len(residual))),
        "projected_residual_rms_mm": float(np.linalg.norm(projection) / np.sqrt(len(residual))),
        "orthogonal_residual_rms_mm": float(np.linalg.norm(residual - projection) / np.sqrt(len(residual))),
        "orthogonal_residual_max_abs_mm": float(abs(residual - projection).max()),
        "meaning": "Local response on a declared native diagnostic family; residual projection is not a bound for untested physical models.",
    }


def box_feasibility(residual_mm, operator, width_mm, jacobian, limits):
    """Minimize residual infinity norm within shared-epoch raster and load boxes."""
    m, n_raw = operator.shape
    design = np.column_stack((jacobian, operator))
    bounds = list(limits) + [(-x, x) for x in width_mm.ravel()] + [(0., None)]
    upper = np.vstack((np.c_[design, -np.ones(m)], np.c_[-design, -np.ones(m)]))
    right = np.r_[residual_mm, -residual_mm]
    cost = np.r_[np.zeros(design.shape[1]), 1.]
    opt = linprog(cost, A_ub=upper, b_ub=right, bounds=bounds, method="highs")
    if not opt.success:
        raise RuntimeError(f"Unable to quantify deterministic feasibility: {opt.message}")
    primal_r = float(abs(residual_mm - design @ opt.x[:-1]).max())
    dual_value = float(right @ opt.ineqlin.marginals)
    for (low, high), ld, hd in zip(bounds, opt.lower.marginals, opt.upper.marginals, strict=True):
        dual_value += (0.0 if low is None else low * ld) + (0.0 if high is None else high * hd)
    stationarity = cost - upper.T @ opt.ineqlin.marginals - opt.lower.marginals - opt.upper.marginals
    if (primal_r > opt.fun + 1e-6 or abs(dual_value - opt.fun) > 1e-6
            or abs(stationarity).max() > 1e-7 or len(width_mm.ravel()) != n_raw):
        raise ArithmeticError("Deterministic box feasibility certificate failed")
    return {
        "min_remaining_max_discrepancy_mm": float(opt.fun),
        "verified_primal_max_mm": primal_r,
        "verified_dual_bound_mm": dual_value,
        "scaling_amplitudes_at_linearized_diagnostic_minimum": opt.x[:jacobian.shape[1]].tolist(),
        "interpretation": "Linearized diagnostic feasibility over the supplied componentwise raster box. Shared epoch errors are propagated before centering. Survey covariance and field admissibility remain unknown.",
    }


def load_branches(receipts, registry_path, supported_year):
    registry = read(registry_path)
    if registry["status"] != "SCOPED_PASS" or registry["historical_measurement_amplitude_claim"]:
        raise ValueError("This executor only accepts the qualified P05 diagnostic registry")
    directions = {r["direction_id"]: r for r in registry["directions"]}
    reg_sha = digest(registry_path)
    force_payload_sha = registry["payload"]["sha256"]
    support = registry["nominal_surface_support"]
    with np.load(check(Path(support["path"]), (support["sha256"],)), allow_pickle=False) as table:
        weights = table["shape_weights"]
        dofs = table["raw_vertical_dofs"]
        scale = table["physical_scale"]
    proposals = defaultdict(dict)
    controls = []
    initial_data = None
    for file in receipts:
        report = read(file)
        if (report["registry"]["sha256"] != reg_sha or not report["calendar_unchanged"]
                or report["E02_binding_pending"]):
            raise ValueError(f"Branch receipt does not bind final E05: {file}")
        for row in report["branches"]:
            if (row["status"] != "SCOPED_PASS" or row["source_origin"]["year"] != 1992
                    or row["clock_s"] != NOMINAL_CLOCK[supported_year]):
                continue
            direction, amplitude = row["direction_id"], row["amplitude_N"]
            if direction not in directions or row["direction_registry"]["sha256"] != force_payload_sha:
                raise ValueError("Native branch is outside registered force support")
            official = row["receipt"]
            official_path = check(Path(official["path"]), (official["sha256"],))
            physical = read(official_path)
            payload = physical["state"]["payload"]
            state_path = check(Path(payload["path"]), (payload["sha256"],))
            for key in ("clock_s", "accepted_steps", "amplitude_N", "direction_id", "state",
                        "profile_centered_increment_m", "source_origin"):
                if physical[key] != row[key]:
                    raise ValueError(f"Aggregate receipt differs from physical branch in {key}")
            steps = physical["steps"]
            if (physical["accepted_steps"] != len(steps) or not steps or physical["calendar_write"]
                    or not physical["state"]["cold_bit_exact"]):
                raise ValueError("Diagnostic branch state disposition is invalid")
            clock = physical["source_origin"]["clock_s"]
            for block in steps:
                dt = block["full"]["dt_s"]
                clock += dt
                if (block["clock_s"] != clock or dt != block["half1"]["dt_s"] + block["half2"]["dt_s"]
                        or block["PL12_centered_max_m"] > registry["central_checks"]["PL12_paired_shape_max_m"]):
                    raise ValueError("Invalid native branch clock or paired profile defect")
            if clock != physical["clock_s"]:
                raise ValueError("Branch receipts do not sum to the exact target clock")
            source = physical["source_origin"]["state"]
            if initial_data is None:
                with np.load(check(Path(source["path"]), (source["sha256"],)), allow_pickle=False) as table:
                    initial_data = (source["sha256"], table["field_U"][dofs])
            if source["sha256"] != initial_data[0]:
                raise ValueError("Detached branch begins on a different native origin")
            with np.load(state_path, allow_pickle=False) as table:
                np.testing.assert_array_equal(table["field_D"][dofs], scale)
                np.testing.assert_allclose(
                    physical["profile_centered_increment_m"], mean_free(weights @ (initial_data[1] - table["field_U"][dofs])),
                    rtol=0., atol=1e-14,
                )
            if amplitude == 0:
                if not physical["zero_path_parity"]:
                    raise ValueError("Zero control missing exact accepted peer check")
                controls.append(physical)
            else:
                if amplitude in proposals[direction]:
                    if proposals[direction][amplitude]["state"] != physical["state"]:
                        raise ValueError("Ambiguous branches at prescribed diagnostic amplitude")
                proposals[direction][amplitude] = physical
    return registry, directions, proposals, controls


def calculate(args):
    protocol = read(args.p04_protocol)
    ids = protocol["station_ids"]
    if len(ids) != 31 or tuple(protocol["fit_epochs"]) != YEARS:
        raise ValueError("Unexpected restricted profile protocol")
    dev_ref = protocol["inputs"]["development_observations"]
    native_ref = protocol["inputs"]["native_station_projection"]
    dev_path = check(Path(dev_ref["path"]), (dev_ref["sha256"],))
    native_path = check(Path(native_ref["path"]), (native_ref["sha256"],))
    observed_mm, width_mm, *_ = development_array(dev_path, ids, [
        "settlement_mm", "digitization_halfwidth_mm", "role", "actual_available_from_year"], observation=True)
    uz, = development_array(native_path, ids, ["native_u_z_m"], observation=False)
    if not np.isfinite(width_mm).all() or np.any(width_mm < 0):
        raise ValueError("No qualified raster sensitivity box")
    modeled_mm = -uz * MILLIMETRES_PER_METRE

    operator_full = difference_operator(len(ids), len(YEARS))
    full_r = operator_full @ (observed_mm - modeled_mm).ravel()
    full_s = np.linalg.svd(operator_full, compute_uv=False)
    full_rank = int(np.linalg.matrix_rank(operator_full))
    full_fixed = box_feasibility(full_r, operator_full, width_mm, np.empty((len(full_r), 0)), [])
    output = {
        "task_id": "E09", "status": "DIAGNOSTIC_FIXED_BASELINE_ONLY",
        "retrospective_nominal_development_years": YEARS,
        "fitted_physical_posterior": False,
        "evaluation_observations_opened": False, "sealed_holdout_opened": False,
        "survey_covariance": "UNKNOWN",
        "full_delta_D_C": {"shape": list(operator_full.shape), "rank": full_rank,
                           "null_dimension": operator_full.shape[1] - full_rank,
                           "nonzero_singular_values_range": [float(full_s[full_rank - 1]), float(full_s[0])]},
        "baseline_full_development_raster_feasibility": full_fixed,
        "branch_comparison": None,
        "source_sha256": {"E05": digest(args.registry), "P04_protocol": digest(args.p04_protocol),
                          "dev": dev_ref["sha256"], "native": native_ref["sha256"],
                          "branches": {str(r): digest(r) for r in args.branches}},
    }
    if not args.branches:
        output["branch_blocker"] = "No qualified endpoint branch receipt yet."
        return output
    registry, directions, loads, controls = load_branches(args.branches, args.registry, args.target_year)
    if not controls or not loads:
        output["branch_blocker"] = "No matched exact nominal endpoint with both zero parity and qualified nonzero paired branches."
        return output
    if len(controls) != 1:
        all_shapes = np.array([r["profile_centered_increment_m"] for r in controls])
        np.testing.assert_allclose(all_shapes, np.broadcast_to(all_shapes[0], all_shapes.shape), atol=1e-11, rtol=0.)
    year_ix = YEARS.index(args.target_year)
    comparison_yrs = (YEARS[0], YEARS[year_ix])
    array_ix = (0, year_ix)
    operator_pair = difference_operator(len(ids), len(array_ix))
    residual = operator_pair @ (observed_mm[list(array_ix)] - modeled_mm[list(array_ix)]).ravel()
    ref = np.asarray(controls[0]["profile_centered_increment_m"]) * 1000
    np.testing.assert_allclose(ref, operator_pair @ modeled_mm[list(array_ix)].ravel(), atol=1e-7, rtol=0.)
    widths = width_mm[list(array_ix)]
    columns, coarse_columns, metrics, column_names = [], [], {}, []
    all_verified_halves = True
    for direction, registered in directions.items():
        if direction not in loads:
            continue
        upper = registered["range_N"][1]
        lower = registered["range_N"][0]
        if upper != -lower or upper <= 0:
            raise ValueError("Unexpected nonsymmetric registered diagnostic range")
        pair = loads[direction]
        if not {-upper, upper}.issubset(pair):
            continue
        vals = {float(a): np.asarray(r["profile_centered_increment_m"]) * 1000 for a, r in pair.items()}
        coarse = (vals[upper] - vals[-upper]) / 2
        half = upper / 2
        has_half = {-half, half}.issubset(vals)
        fine = vals[half] - vals[-half] if has_half else coarse
        if has_half:
            defect = float(abs(fine - coarse).max())
            config = registry["central_checks"]
            max_allowed = config["amplitude_halving_fd_absolute_m_per_N"] * upper * 1000 + (
                config["amplitude_halving_fd_relative"] * abs(fine).max())
            if defect > max_allowed:
                raise ArithmeticError(f"Admitted endpoint amplitude-halving check failed for {direction}")
        else:
            all_verified_halves = False
        column_names.append(direction)
        columns.append(fine)
        coarse_columns.append(coarse)
        finite_responses = []
        for amplitude, native in sorted(pair.items()):
            actual_error = operator_pair @ observed_mm[list(array_ix)].ravel() - vals[amplitude]
            verified = box_feasibility(actual_error, operator_pair, widths, np.empty((len(residual), 0)), [])
            substeps = [row[key] for row in native["steps"] for key in ("full", "half1", "half2")]
            finite_responses.append({
                "amplitude_N": amplitude,
                "min_remaining_max_discrepancy_mm": verified["min_remaining_max_discrepancy_mm"],
                "profile_change_from_zero_rms_mm": float(np.linalg.norm(vals[amplitude] - ref) / np.sqrt(len(ref))),
                "profile_change_from_zero_max_abs_mm": float(abs(vals[amplitude] - ref).max()),
                "external_work_J": native["external_endpoint_work_J"],
                "max_peak_strain": max(r["peak_strain"] for r in substeps),
                "largest_relative_energy_defect": max(r["energy_relative"] for r in substeps),
                "largest_relative_equilibrium_defect": max(r["equilibrium_relative"] for r in substeps),
                "native_state_sha256": native["state"]["payload"]["sha256"],
            })
        metrics[direction] = {
            "scale_N": upper,
            "min_applied_amp_N": lower,
            "max_applied_amp_N": upper,
            "max_observed_centered_signal_at_signed_extremes_mm": float(max(abs(vals[-upper] - ref).max(), abs(vals[upper] - ref).max())),
            "central_half_available": has_half,
            "endpoint_amplitude_halving_max_abs_mm": float(abs(fine - coarse).max()) if has_half else None,
            "even_response_max_abs_at_full_amplitude_mm": float(abs((vals[upper] + vals[-upper]) / 2 - ref).max()),
            "independently_projected_finite_branches": finite_responses,
        }
    if not columns:
        output["branch_blocker"] = "Only unmatched amplitudes present at qualified nominal endpoint."
        return output
    jacobian = np.column_stack(columns)
    np.testing.assert_allclose(mean_free(jacobian.T).T, jacobian, rtol=0., atol=1e-10)
    discrepancy = np.linalg.norm(jacobian - np.column_stack(coarse_columns), ord=2) if all_verified_halves else None
    baseline = box_feasibility(residual, operator_pair, widths, jacobian[:, :0], [])
    bounded = box_feasibility(residual, operator_pair, widths, jacobian, [(-1., 1.)] * len(columns))
    unrestricted = box_feasibility(residual, operator_pair, widths, jacobian, [(None, None)] * len(columns))
    output.update({
        "status": "SCOPED_DIAGNOSTIC_PASS",
        "branch_comparison": {
            "covered_development_years": comparison_yrs,
            "direction_names": column_names,
            "directions_and_fd": metrics,
            "mechanical_fd_mode": "endpoint h and h/2" if all_verified_halves else "at least one endpoint only h",
            "Jacobian": project_matrix(jacobian, residual, discrepancy),
            "sensitivity_matrix_mm_per_registered_amplitude": jacobian.tolist(),
            "baseline_pair_raster_feasibility": baseline,
            "bounded_pair_raster_feasibility": bounded,
            "unrestricted_linear_pair_raster_feasibility": unrestricted,
            "scientific_status": "Diagnostic load experiments with existing mechanics; no field load source/amplitude/onset and no extrapolation of feasibility to untested directions or epochs.",
        },
    })
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("p04-protocol", "registry", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--target-year", choices=YEARS[1:], type=int, default=1995)
    parser.add_argument("--branches", nargs="*", default=[], type=Path)
    args = parser.parse_args()
    result = calculate(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
