"""Publish task readbacks as typed local Parquet without evaluation observations."""

import argparse
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from run_s0_ablation import digest, read


def write_table(out, name, rows, fields, sources):
    schema = pa.schema(fields, metadata={
        b"data_access": b"development only or previously published aggregate",
        b"source_sha256": json.dumps({p.name: digest(p) for p in sources}, sort_keys=True).encode(),
    })
    table = pa.Table.from_pylist(rows, schema=schema)
    path = out / (name + ".parquet")
    if path.exists():
        raise FileExistsError(path)
    pq.write_table(table, path, compression="zstd")
    if not pq.read_table(path).equals(table, check_metadata=True):
        raise RuntimeError(f"Delivery readback differs at {path.name}")
    return {"rows": table.num_rows, "path": str(path), "sha256": digest(path)}


def publish(args):
    e02, e03 = read(args.e02), read(args.e03)
    if e02["evaluation_observations_opened"] or e03["evaluation_observations_opened"]:
        raise ValueError("Foreign data accession")
    args.out.mkdir(parents=True, exist_ok=True)
    outputs = {}
    outputs["native_pl12_chronology"] = write_table(
        args.out, "native_pl12_chronology", e02["accepted_trajectory_decomposition"],
        [
            ("from", pa.string()), ("to", pa.string()), ("t0_s", pa.int64()), ("t1_s", pa.int64()),
            ("dt_s", pa.int64()), ("surface_raw_memory_delta_l2_U_units", pa.float64()),
            ("active_roof_port_count_t0", pa.int64()), ("active_roof_port_count_t1", pa.int64()),
            ("mean_down_mm", pa.float64()), ("centered_rms_mm", pa.float64()),
            ("centered_max_abs_mm", pa.float64()),
        ], [args.e02],
    )
    outputs["native_pl12_event_support"] = write_table(
        args.out, "native_pl12_event_support", e02["event_support_1992_to_2004"],
        [
            ("batch", pa.int64()), ("year", pa.float64()), ("clock_s", pa.int64()),
            ("action", pa.string()), ("event_ids", pa.list_(pa.field("element", pa.string()))), ("owner", pa.string()),
            ("source_cells", pa.int64()), ("native_seam", pa.string()),
            ("native_owner_horizon_pair", pa.string()), ("coupling", pa.string()),
            ("distance_to_station_m", pa.float64()), ("distance_to_line_m", pa.float64()),
            ("line_crossing_length_m", pa.float64()), ("station_count_inside", pa.int64()),
            ("archived_plan_union_m2", pa.float64()),
            ("vertical_projection_into_block201_plan_m2", pa.float64()),
            ("vertical_projection_into_panel2VP_plan_m2", pa.float64()),
        ], [args.e02],
    )
    ablation_rows = []
    for year, entry in e03["comparison"].items():
        low, high = entry["S0_rmse_bound_mm"]
        row = {k: v for k, v in entry.items() if isinstance(v, (float, int))}
        ablation_rows.append({"epoch_year": int(year), "S0_rmse_lower_mm": low, "S0_rmse_upper_mm": high,
                              "score_scope": entry["metric_scope"], **row})
    outputs["pl12_ablation_bounds"] = write_table(
        args.out, "pl12_ablation_bounds", ablation_rows,
        [
            ("epoch_year", pa.int64()), ("S0_rmse_lower_mm", pa.float64()), ("S0_rmse_upper_mm", pa.float64()),
            ("score_scope", pa.string()),
            ("abs_O0_vs_S0_rmse_difference_bound_mm", pa.float64()),
            ("abs_O0_vs_S0_max_abs_error_difference_bound_mm", pa.float64()),
            ("abs_O0_vs_S0_mae_difference_upper_mm_using_rms", pa.float64()),
            ("P0_to_O0_RMSE_improvement_mm", pa.float64()),
            ("upper_ratio_physical_rmse_effect_to_observed_improvement", pa.float64()),
            ("independent_fit_vs_algebra_prediction_max_abs_m", pa.float64()),
            ("O0_reconstruction_max_abs_m", pa.float64()),
        ], [args.e03],
    )
    if args.e09 is not None:
        e09 = read(args.e09)
        if e09["evaluation_observations_opened"]:
            raise ValueError("Foreign identifiability data accession")
        branch = e09["branch_comparison"]
        if branch is not None:
            branch_rows = [{"direction_id": name, **row}
                           for name, result in branch["directions_and_fd"].items()
                           for row in result["independently_projected_finite_branches"]]
            outputs["pl12_diagnostic_branch_feasibility"] = write_table(
                args.out, "pl12_diagnostic_branch_feasibility", branch_rows,
                [
                    ("direction_id", pa.string()), ("amplitude_N", pa.float64()),
                    ("min_remaining_max_discrepancy_mm", pa.float64()),
                    ("profile_change_from_zero_rms_mm", pa.float64()),
                    ("profile_change_from_zero_max_abs_mm", pa.float64()),
                    ("external_work_J", pa.float64()), ("max_peak_strain", pa.float64()),
                    ("largest_relative_energy_defect", pa.float64()),
                    ("largest_relative_equilibrium_defect", pa.float64()),
                    ("native_state_sha256", pa.string()),
                ], [args.e09],
            )
    with (args.out / "PARQUET_READBACK.json").open("x", encoding="utf-8") as file:
        json.dump({"status": "SCOPED_PASS", "outputs": outputs, "raw_evaluation_observations": False},
                  file, indent=2, allow_nan=False)
        file.write("\n")


def publish_span(args):
    span = read(args.span)
    if span["evaluation_observations_opened"] or span["predictions_or_corrections_created"]:
        raise ValueError("Invalid source scope for representation diagnostic")
    rows = []
    for year, entry in span["epoch_results"].items():
        rows.append({
            "epoch_year": int(year), "centered_rank": span["centered_rank"],
            "observed_centered_rms_mm": entry["observed_centered_rms_mm"],
            "unrepresentable_centered_rms_mm": entry["orthogonal_shape_residual_rms_mm"],
            "best_independent_epoch_raster_minimax_mm": entry["raster_box"]["min_remaining_max_discrepancy_mm"],
            "best_joint_raster_minimax_mm": span["joint_epoch_shared_raster_box"]["min_remaining_max_discrepancy_mm"],
        })
    args.out.mkdir(parents=True, exist_ok=True)
    result = write_table(args.out, "pl12_native_observation_range", rows, [
        ("epoch_year", pa.int64()), ("centered_rank", pa.int64()), ("observed_centered_rms_mm", pa.float64()),
        ("unrepresentable_centered_rms_mm", pa.float64()),
        ("best_independent_epoch_raster_minimax_mm", pa.float64()),
        ("best_joint_raster_minimax_mm", pa.float64()),
    ], [args.span])
    with (args.out / "PL12_OBSERVATION_RANGE_PARQUET_READBACK.json").open("x", encoding="utf-8") as file:
        json.dump({"status": "SCOPED_PASS", "output": result, "raw_evaluation_observations": False},
                  file, indent=2, allow_nan=False)
        file.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    for name in ("e02", "e03", "e09", "span"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    if bool(args.e02) != bool(args.e03) or (not args.e02 and args.span is None):
        parser.error("Provide E02 and E03 together or the standalone E09 observation range")
    if args.e02:
        publish(args)
    if args.span is not None:
        publish_span(args)


if __name__ == "__main__":
    main()
