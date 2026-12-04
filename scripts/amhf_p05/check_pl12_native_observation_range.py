"""Bound nominal PL-12 shape outside the span of the exact native P1 observation map."""

import argparse
import json
from pathlib import Path

import numpy as np

from run_pl12_identifiability import box_feasibility, difference_operator, mean_free
from run_s0_ablation import check, development_array, digest, read, YEARS


def describe(projection, observed):
    projected = projection @ (projection.T @ observed)
    remainder = observed - projected
    norm = np.sqrt(len(observed))
    return {
        "observed_centered_rms_mm": float(np.linalg.norm(observed) / norm),
        "native_span_projection_rms_mm": float(np.linalg.norm(projected) / norm),
        "orthogonal_shape_residual_rms_mm": float(np.linalg.norm(remainder) / norm),
        "orthogonal_shape_residual_max_abs_mm": float(np.max(np.abs(remainder))),
        "Pythagorean_squared_norm_defect_mm2": float(np.abs(
            observed @ observed - projected @ projected - remainder @ remainder)),
    }


def run(args):
    e02, protocol = read(args.e02), read(args.p04_protocol)
    if protocol["fit_epochs"] != list(YEARS) or e02["evaluation_observations_opened"]:
        raise ValueError("This test requires the exact qualified development-only scope")
    ids = protocol["station_ids"]
    source = e02["input_refs"]["P03_C1_P1_operator"]
    support_path = check(Path(source["path"]), (source["sha256"],))
    with np.load(support_path, allow_pickle=False) as g:
        W = g["shape_weights"]
        D = g["physical_scale"]
        np.testing.assert_array_equal(g["station_ids"], ids)
    if W.shape != (31, 709) or D.shape != (W.shape[1],) or np.any(D <= 0):
        raise ValueError("Unexpected native P1 support")
    np.testing.assert_allclose(W.sum(axis=1), 1., atol=1e-14, rtol=0.)
    # Independent relative-depth displacement vectors on the original SH1 support.
    # Multiplication by invertible D does not change the column space.
    centered_map = mean_free(W.T).T
    u, s, _ = np.linalg.svd(centered_map, full_matrices=False)
    tolerance = np.finfo(s.dtype).eps * max(centered_map.shape) * s[0]
    rank = int(np.count_nonzero(s > tolerance))
    scaled_centered_map = centered_map * D
    scaled_rank = int(np.linalg.matrix_rank(scaled_centered_map))
    scaled_range_defect = float(np.linalg.norm(scaled_centered_map - u[:, :rank] @ (u[:, :rank].T @ scaled_centered_map)))
    if rank != scaled_rank or scaled_range_defect > 1e-10 * np.linalg.norm(scaled_centered_map):
        raise ValueError("The centered P1 map differs in scaled coordinates")
    dev_ref = protocol["inputs"]["development_observations"]
    native_ref = protocol["inputs"]["native_station_projection"]
    dev_path = check(Path(dev_ref["path"]), (dev_ref["sha256"],))
    native_path = check(Path(native_ref["path"]), (native_ref["sha256"],))
    obs_mm, width_mm, *_ = development_array(dev_path, ids, [
        "settlement_mm", "digitization_halfwidth_mm", "role", "actual_available_from_year"], observation=True)
    native_up_m, = development_array(native_path, ids, ["native_u_z_m"], observation=False)
    if not np.isfinite(width_mm).all() or np.any(width_mm < 0):
        raise ValueError("No qualified raster sensitivity box")
    n = len(ids)
    delta = difference_operator(n, len(YEARS))
    b = delta @ obs_mm.ravel()
    B = u[:, :rank]
    j = np.kron(np.eye(len(YEARS) - 1), B)
    w = delta @ (-1000 * native_up_m).ravel()
    native_defect = abs(w - j @ (j.T @ w)).max()
    if native_defect > 1e-10:
        raise ValueError(f"Native reference changes do not lie in the claimed range: {native_defect} mm")
    whole = box_feasibility(b, delta, width_mm, j, [(None, None)] * j.shape[1])
    each = {}
    pair_operator = difference_operator(n, 2)
    for i, year in enumerate(YEARS[1:], 1):
        pair = [0, i]
        v = pair_operator @ obs_mm[pair].ravel()
        each[str(year)] = describe(B, v) | {
            "raster_box": box_feasibility(v, pair_operator, width_mm[pair], B, [(None, None)] * rank),
        }
    report = {
        "task_id": "E09", "status": "SCOPED_REPRESENTATION_DIAGNOSTIC",
        "hypothesis": "Any independent displacement field on the fixed native P1 support at nominal development epochs",
        "shape": list(W.shape), "centered_rank": rank, "scaled_centered_rank": scaled_rank,
        "raw_rank": int(np.linalg.matrix_rank(W)), "centered_singular_values": s.tolist(),
        "svd_rank_tolerance": float(tolerance), "scaled_range_defect": scaled_range_defect,
        "development_years": YEARS, "independent_shape_coefficients_per_change": rank,
        "two_changes_shared_raster_box_columns": j.shape[1],
        "pinned_native_on_span_max_abs_mm": float(native_defect),
        "epoch_results": each, "joint_epoch_range_l2": describe(j, b),
        "joint_epoch_shared_raster_box": whole,
        "meaning": "Upper relaxation of the native mechanics on the exact nominal observation support. A free displacement need not be physically reachable. Raster error set and shared reference are deterministic. Geological and survey uncertainty are outside this bound.",
        "evaluation_observations_opened": False, "sealed_holdout_opened": False, "predictions_or_corrections_created": False,
        "input_sha256": {"E02": digest(args.e02), "P04_protocol": digest(args.p04_protocol),
                         "C1_P1": source["sha256"], "dev": dev_ref["sha256"],
                         "native_dev": native_ref["sha256"]},
    }
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("e02", "p04-protocol", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
