"""Export the measured causal R0 interval costs and physical parity as typed Parquet."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def read_ref(path, digest=None):
    p = Path(path)
    blob = p.read_bytes()
    content = hashlib.sha256(blob).hexdigest()
    if digest is not None and digest != content:
        raise ValueError(f"Result reference not exact: {p.name}")
    return json.loads(blob), content


def measured_intervals(tag, reference):
    record, terminal_sha = read_ref(reference)
    intervals = []
    for locator in record["steps"]:
        step, step_sha = read_ref(locator["path"], locator["sha256"])
        if step["status"] != "PASS_SCOPED_R0_STEP":
            raise ValueError("An unaccepted interval is not a measured R0 result")
        proof, _ = read_ref(step["candidate"]["path"], step["candidate"]["sha256"])
        checks = [proof["full_step"], *proof["half_steps"]]
        measured = step["measured_errors"]
        rows = [item for runs in step["schur_outer"].values() for item in runs]
        residuals = [x.get("relative_l2", x.get("unreduced_relative_l2")) for x in rows]
        intervals.append(dict(
            era=tag, source_receipt_sha256=step_sha, source_terminal_sha256=terminal_sha,
            from_clock_s=step["prior_s"], through_clock_s=step["through_s"],
            paired_direct_wall_s=step["elapsed_s"]["direct_paired"],
            paired_reduced_checked_wall_s=step["elapsed_s"]["reduced_paired_with_checks"],
            reduced_original_A_relative_residual=max(residuals),
            max_schur_iterations=max(int(row["iterations"]) for row in rows),
            accepted_solver_calls=len(step["solver_calls"]["linear_calls"]),
            max_legacy_goal_delta_m=max(measured["protected_goals_abs_m"]),
            max_PL12_relative_shape_delta_m=max(abs(x) for x in measured["mean_free_PL12_shape_delta_m"]),
            max_actual_host_displacement_delta_m=measured["actual_host_trace_displacement_max_abs_m"],
            max_actual_host_memory_delta_m=measured["actual_host_trace_memory_max_abs_m"],
            max_contact_aperture_delta_m=measured["physical_gap_max_abs_delta_m"],
            max_equilibrium_relative=max(row["equilibrium_relative"] for row in checks),
            max_energy_relative=max(row["energy_relative"] for row in checks),
            max_whole_support_strain=max(row["peak_strain"] for row in checks),
        ))
    return intervals


def export(args):
    rows = measured_intervals("B23", args.b23)
    if args.b24 is not None:
        rows += measured_intervals("B24_L2", args.b24)
    if not rows or args.output.exists() or args.output.with_suffix(".json").exists():
        raise ValueError("Fresh nonempty Parquet export required")
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, args.output, compression="zstd")
    if not pq.read_table(args.output).equals(table, check_metadata=True):
        raise ValueError("R0 metrics changed on independent Parquet readback")
    summary = {}
    for era in sorted(set(row["era"] for row in rows)):
        epoch = [row for row in rows if row["era"] == era]
        same = [row for row in epoch if row["paired_direct_wall_s"] is not None]
        summary[era] = dict(
            intervals=len(epoch), comparable_intervals=len(same),
            median_direct_paired_s=statistics.median(row["paired_direct_wall_s"] for row in same),
            median_reduced_checked_paired_s=statistics.median(row["paired_reduced_checked_wall_s"] for row in same),
            cumulative_measured_legacy_goal_delta_m=sum(row["max_legacy_goal_delta_m"] for row in epoch),
            maximum_PL12_delta_per_step_m=max(row["max_PL12_relative_shape_delta_m"] for row in epoch),
            max_strain=max(row["max_whole_support_strain"] for row in epoch),
        )
    with args.output.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    receipt = dict(status="PASS", scope="Measured numerical R0 parity and wall-cost, excluding setup from paired time",
                   path=str(args.output.resolve()), sha256=digest, rows=len(rows), era=summary)
    args.output.with_suffix(".json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(receipt))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--b23", required=True, type=Path)
    cli.add_argument("--b24", type=Path)
    cli.add_argument("--output", required=True, type=Path)
    export(cli.parse_args())
