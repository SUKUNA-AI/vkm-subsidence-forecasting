"""Verify the role-isolated PL12 development view and freeze unscored B0/B1."""

import argparse
from datetime import datetime
import json
from pathlib import Path

import numpy as np
from scipy.linalg import helmert

from read_surface_forecasts import digest, read, require
from vkm_world.observations.operators import covariance_whitener, difference_covariance
from vkm_world.observations.pl12 import DEVELOPMENT_YEARS, FORECAST_YEARS, STATION_IDS, profile_baselines


def readback(archive, grant_path, binding_path):
    grant, binding = read(grant_path), read(binding_path)
    grant_sha = digest(grant_path)
    require(grant["grant_id"] == binding["grant_id"] and grant_sha == binding["grant_sha256"]
            and grant["status"] == "EFFECTIVE"
            and datetime.fromisoformat(grant["started_at"]) <= datetime.now().astimezone()
            < datetime.fromisoformat(grant["stop_no_later_than"])
            and "read-only development-only PL12 metadata/1992 1995 2004 authorized view, without new field score"
            in grant["allowed"], "No active owner grant for the development-only readback")
    verification = read(archive / "qa/P09_A01_DEVELOPMENT_SOURCE_READBACK.json")
    source = archive / "source/a01_attempt01/RECEIPT.json"
    clarification = archive / "source/A01_QUANTITY_SCOPE.json"
    scope_check = read(archive / "qa/P09_A01_QUANTITY_SCOPE_CHECK.json")
    require(digest(source) == verification["source_receipt_sha256"] == scope_check["immutable_original_receipt_sha256"]
            and digest(clarification) == scope_check["clarification_sha256"]
            and verification["development_records"] == 93, "Prior independent source/scope attestations changed")
    info, scope = read(source), read(clarification)
    firewall = info["firewall"]
    require(firewall["numeric_value_container_exact"]["sha256"] == verification["exact_development_projection_sha256"]
            and firewall["scope_verified_before_payload"] is True
            and all(firewall[key] is False for key in ("read_target_rows", "opened_mixed_series", "opened_sealed"))
            and tuple(info["development_years"]) == DEVELOPMENT_YEARS
            and scope["development_contrasts"] == dict(
                reference_year=1992, ordered_comparison_years=[1995, 2004], unit="mm",
                centered_per_epoch=True, exact_covariance_operator="D=[[-C,C,0],[-C,0,C]]"),
            "The exact source derivative must contain development contrasts only")
    projection = source.with_name("A01_DEVELOPMENT_DIFFERENCES.npz")
    projection_sha = digest(projection)
    require(projection_sha == info["outputs"][projection.name], "The role-isolated derivative bytes changed")
    n = len(STATION_IDS)
    center, zero = np.eye(n) - np.ones((n, n)) / n, np.zeros((n, n))
    expected_D = np.block([[-center, center, zero], [-center, zero, center]])
    with np.load(projection, allow_pickle=False) as data:
        require(tuple(data["station_ids"]) == STATION_IDS and tuple(data["epoch_year"]) == DEVELOPMENT_YEARS
                and np.array_equal(data["difference"], expected_D), "Development support or contrasts changed")
        differences = data["development_contrasts_mm"].reshape(2, n)
        input_bound = data["independent_raster_halfwidth_mm"]
        computed_bounds = np.abs(expected_D) @ input_bound
        require(np.isfinite(differences).all() and np.isfinite(input_bound).all()
                and (input_bound >= 0).all() and np.max(np.abs(differences.mean(axis=1))) < 1e-10
                and np.allclose(computed_bounds, data["exact_per_contrast_bound_mm"], atol=1e-12, rtol=0.),
                "The raster interval or mean-free datum identity changed")
    baselines = profile_baselines(np.vstack((np.zeros((1, n)), differences / 1000)))
    covariance_cases = []
    positive_support = np.kron(np.eye(2), helmert(n))
    for shared_epoch_correlation in (0., .5, .9, 1.):
        covariance = np.kron((1 - shared_epoch_correlation) * np.eye(3) + shared_epoch_correlation, np.eye(n))
        propagated = difference_covariance(covariance, expected_D)
        expected_rank = 2 * (n - 1) if shared_epoch_correlation < 1. else 0
        # Rounding from C Cᵀ is measured against the input covariance scale, including the zero theory case.
        if expected_rank:
            reduced_covariance = positive_support @ propagated @ positive_support.T
            whitened = covariance_whitener(reduced_covariance, expected_rank=expected_rank) @ positive_support
            parity = max(
                np.linalg.norm(whitened @ propagated @ whitened.T - np.eye(expected_rank), ord=np.inf),
                np.linalg.norm(propagated - positive_support.T @ reduced_covariance @ positive_support, ord=np.inf),
            )
            require(parity < 1e-11, "Development covariance did not whiten on its positive support")
        else:
            require(np.max(np.abs(propagated)) < 1e-12, "Shared epoch error should cancel completely")
            parity = np.max(np.abs(propagated))
        covariance_cases.append(dict(rho=shared_epoch_correlation, positive_rank=expected_rank,
                                     cross_contrast_norm_mm2=float(np.linalg.norm(propagated[:n, n:])),
                                     verification_defect=float(parity)))
    return dict(status="UNSCORED_DEVELOPMENT_PROTOCOL", grant_sha256=grant_sha,
                qa_scope_receipt_sha256=digest(clarification), development_projection_sha256=projection_sha,
                quantity=scope["prediction_target_quantity"], unit="m", cutoff_clock_s=info["native_clock_s"],
                development_years=DEVELOPMENT_YEARS, observation_count=93, source_publication_year=2013,
                historical_availability=info["internal_availability_by_2004"],
                survey_exact_timestamps=info["survey_exact_timestamps"], survey_datum=info["survey_zero_datum"],
                survey_covariance=info["survey_covariance"], conditional_horizontal_frame=info["conditional_horizontal_frame"],
                registration_loo_rms_m=info["pose_loo_rms_m"],
                digitization_interval_mm=[float(computed_bounds.min()), float(computed_bounds.max())],
                synthetic_covariance_model="1 mm marginal scale, explicit epoch correlation, independent station noise",
                synthetic_covariance_cases=covariance_cases, field_assimilation="HOLD",
                score_status="NOT_RUN", target_observations_opened=False, sealed_opened=False,
                station_ids=STATION_IDS, forecast_years=FORECAST_YEARS, baselines_m={
                    key: value.tolist() for key, value in baselines.items()
                })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Local P08/P09 run root")
    parser.add_argument("grant", type=Path, help="Current P10 OWNER_GRANT.json")
    parser.add_argument("binding", type=Path, help="Current P10 RUN_BINDING.json")
    parser.add_argument("output", type=Path, help="New private JSON output")
    args = parser.parse_args()
    result = readback(args.archive, args.grant, args.binding)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
