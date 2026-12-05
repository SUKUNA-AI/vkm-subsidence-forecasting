"""Reproduce the fixed P04 observation-only comparator on the restricted development view."""

import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

YEARS = (1992, 1995, 2004)
TARGETS = (2007, 2010)
QUANTITY = "PL12_MEAN_FREE_INCREMENT_FROM_2004_M"
SHRINKAGE = 0.25


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(path, expected):
    actual = digest(path)
    if actual not in expected:
        raise ValueError(f"Unmatched input digest for {path.name}: {actual}")
    return path


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def import_core(path):
    spec = importlib.util.spec_from_file_location("p04_profile_discrepancy", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def development_array(path, stations, columns, *, observation):
    table = pq.read_table(path, columns=["epoch_year", "station_id", *columns])
    rows = table.to_pylist()
    by_id = {(row["epoch_year"], row["station_id"]): row for row in rows}
    expected = {(year, station) for year in YEARS for station in stations}
    if set(by_id) != expected or len(rows) != len(expected):
        raise ValueError("Development input must contain exactly the common support")
    if observation and (
        {row["role"] for row in rows} != {"DEVELOPMENT"}
        or {row["actual_available_from_year"] for row in rows} != {2013}
    ):
        raise ValueError("Development observation role or publication date differs")
    return [np.array([[by_id[year, station][name] for station in stations] for year in YEARS])
            for name in columns]


def fit_development(protocol, inputs):
    stations = protocol["station_ids"]
    if (len(stations) != 31 or len(set(stations)) != 31
            or tuple(protocol["fit_epochs"]) != YEARS or tuple(protocol["forecast_epochs"]) != TARGETS
            or protocol["quantity_id"] != QUANTITY
            or protocol["fit_recipe"]["shrinkage_relative_to_design_gram"] != SHRINKAGE):
        raise ValueError("P04 protocol does not bind the fixed S0 comparator")
    observed_mm, width_mm, coords, *_ = development_array(
        inputs["development_observations"], stations,
        ["settlement_mm", "digitization_halfwidth_mm", "profile_distance_m_derived",
         "role", "actual_available_from_year"],
        observation=True,
    )
    if not np.array_equal(coords, np.broadcast_to(coords[0], coords.shape)):
        raise ValueError("Profile coordinates differ by epoch")
    if not np.isfinite(width_mm).all() or np.any(width_mm < 0):
        raise ValueError("Invalid raster sensitivity halfwidth")
    native_u_z, state_hashes = development_array(
        inputs["native_station_projection"], stations, ["native_u_z_m", "state_sha256"], observation=False,
    )
    for year, row in zip(YEARS, state_hashes, strict=True):
        if set(row) != {protocol["inputs"]["development_states"][str(year)]["sha256"]}:
            raise ValueError(f"Development physical lineage differs at {year}")
    core = import_core(inputs["fit_core"])
    observed = observed_mm / 1000
    modeled = -native_u_z
    s0 = core.fit_profile_trend(YEARS, coords[0], observed, np.zeros_like(observed), shrinkage=SHRINKAGE)
    o0 = core.fit_profile_trend(YEARS, coords[0], observed, modeled, shrinkage=SHRINKAGE)
    diagnostics = {}
    for year, obs, phys in zip(YEARS, observed - observed[0], modeled - modeled[0], strict=True):
        obs_centered = obs - obs.mean()
        phys_centered = phys - phys.mean()
        diagnostics[str(year)] = {
            "observed_shape_rms_mm": float(np.linalg.norm(obs_centered) / np.sqrt(len(stations)) * 1000),
            "physical_shape_rms_mm": float(np.linalg.norm(phys_centered) / np.sqrt(len(stations)) * 1000),
            "physical_mean_down_mm": float(phys.mean() * 1000),
            "observed_mean_down_datum_sensitive_mm": float(obs.mean() * 1000),
        }
    return s0, o0, width_mm / 1000, diagnostics


def run(args):
    pins = {row["path"]: row for row in read(args.bindings)["p04_pins"]}
    hashes = {}

    def p04(name):
        row = pins[name]
        path = check(args.p04 / name, (row["source_sha256"], row["published_sha256"]))
        hashes[name] = digest(path)
        return path

    protocol = read(p04("a3/d11_01/D11_PROTOCOL.json"))
    inputs = {}
    for key in ("development_observations", "native_station_projection", "fit_core"):
        ref = protocol["inputs"][key]
        override = getattr(args, key)
        inputs[key] = check(override or Path(ref["path"]), (ref["sha256"],))
        hashes[key] = ref["sha256"]
    s0, o0, widths, diagnostics = fit_development(protocol, inputs)
    forecast_fit = {
        "status": "FROZEN_DEV_ONLY",
        "years": YEARS,
        "station_ids": protocol["station_ids"],
        "basis": s0.basis.tolist(),
        "weights_per_year": s0.epoch_weights_per_year.tolist(),
        "S0_coefficients_m_per_year": s0.slope_m_per_year.tolist(),
        "O0_coefficients_m_per_year": o0.slope_m_per_year.tolist(),
        "raster_box_S0_forecast_max_mm": {
            year: float(s0.digitization_increment_envelope(year, YEARS[-1], widths).max() * 1000)
            for year in TARGETS
        },
        "development_shape": diagnostics,
        "post_origin_data_read_by_fit": False,
        "evaluation_observations_opened": False,
        "survey_covariance": "UNKNOWN",
        "source_sha256": dict(hashes),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "S0_INDEPENDENT_FIT.json").open("x", encoding="utf-8") as stream:
        json.dump(forecast_fit, stream, indent=2, allow_nan=False)
        stream.write("\n")

    # Verify a completed development fit against prior frozen aggregates only.
    frozen = read(p04("a3/d11_01/D11_FROZEN_FIT.json"))
    algebra = read(args.algebra_receipt)
    for name, file_hash in algebra["source_hashes"].items():
        if hashes.get(name) != file_hash:
            p04(name)
        if hashes[name] != file_hash:
            raise ValueError(f"Frozen algebra input differs: {name}")
    np.testing.assert_allclose(s0.basis, frozen["basis"], rtol=0, atol=1e-14)
    np.testing.assert_allclose(s0.epoch_weights_per_year, frozen["source_epoch_weights_per_year"], rtol=0, atol=1e-14)
    np.testing.assert_allclose(o0.slope_m_per_year, frozen["coefficients_m_per_year"], rtol=0, atol=1e-14)
    np.testing.assert_allclose(s0.slope_m_per_year, algebra["beta_S0_m_per_year"], rtol=0, atol=1e-14)
    score = read(p04("qa/D16_POSTHOC_RECEIPT.json"))
    if (not score["one_new_posthoc_consumed"] or score["quantity_id"] != QUANTITY
            or score["independent_field_validation"]):
        raise ValueError("Unexpected scope for prior aggregate comparison")
    predictions = []
    comparison = {}
    stations = protocol["station_ids"]
    for year in TARGETS:
        pred = s0.increment(year, YEARS[-1])
        frozen_pred = [algebra["S0_predictions_m"][str(year)][station] for station in stations]
        reconstruction = float(np.max(np.abs(pred - frozen_pred)))
        np.testing.assert_allclose(pred, frozen_pred, rtol=0, atol=1e-14)
        for station, value in zip(stations, pred, strict=True):
            predictions.append({"station_id": station, "epoch_year": year, "predicted_m": float(value),
                                "quantity_id": QUANTITY, "arm_id": "S0", "role": "PREDICTION"})
        ablation = algebra["epoch_results"][str(year)]
        score_year = score["epoch_metrics"]["O0"][str(year)]["common_support"]
        phys_year = score["epoch_metrics"]["P0"][str(year)]["common_support"]
        if score_year["count"] != len(stations) or phys_year["count"] != len(stations):
            raise ValueError("Prior aggregate does not qualify on the common support")
        center = 1000 * score_year["rmse_m"]
        radius = ablation["same_support_abs_rmse_difference_upper_mm"]
        comparison[year] = {
            "metric_scope": "POSTHOC_DISCLOSED_PRIOR_AGGREGATE; NOT_NEW_SCORE",
            "prior_common_support_metrics_mm": {
                arm: {metric: 1000 * block["common_support"][metric + "_m"] for metric in ("mae", "rmse", "max_abs")}
                for arm, year_blocks in score["epoch_metrics"].items()
                if (block := year_blocks.get(str(year))) and block["common_support"]["count"] == len(stations)
            },
            "S0_rmse_bound_mm": [max(0., center - radius), center + radius],
            "abs_O0_vs_S0_rmse_difference_bound_mm": radius,
            "abs_O0_vs_S0_max_abs_error_difference_bound_mm": ablation["physics_ablation_max_abs_mm"],
            "abs_O0_vs_S0_mae_difference_upper_mm_using_rms": radius,
            "P0_to_O0_RMSE_improvement_mm": 1000 * (phys_year["rmse_m"] - score_year["rmse_m"]),
            "upper_ratio_physical_rmse_effect_to_observed_improvement": radius / (1000 * phys_year["rmse_m"] - center),
            "independent_fit_vs_algebra_prediction_max_abs_m": reconstruction,
            "O0_reconstruction_max_abs_m": ablation["O0_reconstruction_max_abs_m"],
        }
    csv_path = args.out / "PL12_S0_FORECAST.csv"
    with csv_path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, predictions[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(predictions)
    parquet_path = args.out / "pl12_s0_forecast.parquet"
    if parquet_path.exists():
        raise FileExistsError(parquet_path)
    table = pa.Table.from_pylist(predictions)
    pq.write_table(table, parquet_path, compression="zstd")
    if not pq.read_table(parquet_path).equals(table, check_metadata=True):
        raise RuntimeError("Forecast Parquet round-trip failed")
    result = {
        "task_id": "E03", "status": "SCOPED_PASS", "quantity_id": QUANTITY,
        "comparison": comparison,
        "inference_rows": len(predictions),
        "independent_field_validation": False,
        "evaluation_observations_opened": False, "sealed_holdout_opened": False,
        "numerical_physical_state_updated": False,
        "derivation": "Reverse triangle inequalities on matched profile and epochs.",
        "scope": "Nominal retrospective profile change relative to 2004 on fixed 31 stations.",
        "input_sha256": hashes | {"frozen_algebra": digest(args.algebra_receipt), "source_bindings": digest(args.bindings)},
        "output_sha256": {path.name: digest(path) for path in (csv_path, parquet_path, args.out / "S0_INDEPENDENT_FIT.json")},
    }
    with (args.out / "E03_S0_ABLATION.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("p04", "bindings", "algebra-receipt", "out"):
        parser.add_argument("--" + option, required=True, type=Path)
    for option in ("development-observations", "native-station-projection", "fit-core"):
        parser.add_argument("--" + option, type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
