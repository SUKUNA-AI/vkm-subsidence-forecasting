"""Preregister and run the development-only P03 PL-12 baseline arms."""

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from vkm_world.observations import pl12


ARMS = ("B0", "B1", "P0", "R0", "H0", "A0", "A1")
PROTOCOL_ID = "P03-11A-PL12-RETROSPECTIVE-001"
COLUMNS = ("station_id", "epoch_year", "predicted_m")


def reference(path):
    path = path.resolve()
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    return {"path": path.as_posix(), "sha256": digest}


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def _validate_reference(ref):
    if reference(Path(ref["path"])) != ref:
        raise ValueError(f"Reference changed after binding: {ref['path']}")


def preregister(out, private, receipt_path):
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    source = reference(private / receipt["working_source"]["path"])
    parquet = reference(receipt_path.parent / receipt["data"]["path"])
    if (source["sha256"] != receipt["working_source"]["sha256"]
            or parquet["sha256"] != receipt["data"]["sha256"]
            or receipt["role"] != "DEVELOPMENT"
            or tuple(receipt["station_ids"]) != pl12.STATION_IDS
            or tuple(receipt["development_epoch_years"]) != pl12.DEVELOPMENT_YEARS):
        raise ValueError("Development projection and source receipt disagree")

    out.mkdir(parents=True, exist_ok=True)
    role_path = out / "PL12_ROLE_MASK.json"
    write_json(role_path, {
        "line_id": "SKRU1_PL12",
        "development_epoch_years": pl12.DEVELOPMENT_YEARS,
        "evaluation_epoch_years": pl12.FORECAST_YEARS,
        "station_ids": pl12.STATION_IDS,
        "evaluation_access": "INDEPENDENT_SCORER_ONLY_AFTER_VERIFIED_GLOBAL_FREEZE",
        "sealed_holdout_access": "FORBIDDEN",
    })
    origin_year = pl12.DEVELOPMENT_YEARS[-1]
    protocol = {
        "protocol_id": PROTOCOL_ID,
        "origin_year": origin_year,
        "origin_cutoff_s": (origin_year - 1933) * 31557600,
        "planned_arms": ARMS,
        "quantity_id": pl12.QUANTITY_ID,
        "station_ids": pl12.STATION_IDS,
        "development_epoch_years": pl12.DEVELOPMENT_YEARS,
        "evaluation_epoch_years": pl12.FORECAST_YEARS,
        "source_ref": source,
        "role_mask_ref": reference(role_path),
        "development_view_ref": parquet,
        "development_receipt_ref": reference(receipt_path),
        "implementation_refs": [reference(Path(__file__)), reference(Path(pl12.__file__))],
        "known_hindsight_conditions": [
            "Public secondary source from 2013 for surveys with nominal epoch years",
            "Published aggregate evaluation summaries may be known in hindsight",
            "No protected row-level evaluation values used in baseline generation",
        ],
        "evaluation_view_opened": False,
        "available_from_policy": "Retrospective origin; actual source publication year 2013; prospective availability unproved",
        "datum_reference": "1989 reference not reproducible; equal-weight mean-free temporal increments relative to 2004 across fixed station IDs, m positive down",
        "epoch_uncertainty_policy": "YEAR_ONLY; year start nominal in the fixed 365.25 day model-year convention; no claimed survey day or interpolation of physical state",
        "baseline_policy": {
            "B0": "Unchanged profile since the observed origin",
            "B1": "Per-station OLS slope on 1992/1995/2004 mean-free development increments, extrapolation anchored to observed 2004 profile",
        },
        "missing_station_policy": "HOLD on any support mismatch; no substitution or reweighting",
        "physical_binding_status": "HOLD_UNTIL_QUALIFIED_C1_SURFACE_STATION_BINDING",
    }
    write_json(out / "P03_11A_PROTOCOL.json", protocol)


def run(protocol_path, out):
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if (protocol["protocol_id"] != PROTOCOL_ID
            or protocol["quantity_id"] != pl12.QUANTITY_ID
            or protocol["evaluation_view_opened"] is not False
            or tuple(protocol["station_ids"]) != pl12.STATION_IDS
            or tuple(protocol["development_epoch_years"]) != pl12.DEVELOPMENT_YEARS
            or tuple(protocol["evaluation_epoch_years"]) != pl12.FORECAST_YEARS
            or protocol["origin_year"] != pl12.DEVELOPMENT_YEARS[-1]):
        raise ValueError("Protocol does not define the frozen PL-12 experiment")
    expected_implementation = [reference(Path(__file__)), reference(Path(pl12.__file__))]
    if protocol["implementation_refs"] != expected_implementation:
        raise ValueError("Running code differs from the preregistered implementation")
    for key in ("role_mask_ref", "development_view_ref", "development_receipt_ref"):
        _validate_reference(protocol[key])
    rows = pq.read_table(protocol["development_view_ref"]["path"],
                         columns=["role", "station_id", "epoch_year", "settlement_mm"]).to_pylist()
    predictions = pl12.profile_baselines(pl12.development_matrix(rows))

    out.mkdir(parents=True, exist_ok=True)
    batch = []
    receipts = {}
    for arm, predicted in predictions.items():
        forecast_path = out / f"PL12_{arm}_FORECAST.csv"
        forecast = [{"station_id": station, "epoch_year": year, "predicted_m": float(predicted[i, j])}
                    for i, year in enumerate(pl12.FORECAST_YEARS) for j, station in enumerate(pl12.STATION_IDS)]
        with forecast_path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(forecast)
        receipts[arm] = {"status": "UNSCORED", "forecast_ref": reference(forecast_path), "rows": len(forecast)}
        batch.extend(dict(row, arm_id=arm, role="PREDICTION", status="UNSCORED", quantity_id=pl12.QUANTITY_ID)
                     for row in forecast)
    parquet = out / "pl12_baseline_predictions.parquet"
    if parquet.exists():
        raise FileExistsError(parquet)
    pq.write_table(pa.Table.from_pylist(batch), parquet, compression="zstd")
    if pq.read_table(parquet).to_pylist() != batch:
        raise ValueError("Prediction Parquet did not round-trip")
    write_json(out / "P03_11B0_RECEIPT.json", {
        "status": "SCOPED_PASS",
        "research_use": "Retrospective mean-free profile only",
        "quantity_id": pl12.QUANTITY_ID,
        "protocol_ref": reference(protocol_path),
        "arms": receipts,
        "prediction_parquet_ref": reference(parquet),
        "evaluation_view_opened": False,
        "scoring_performed": False,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    register = commands.add_parser("preregister")
    register.add_argument("--private", type=Path, required=True)
    register.add_argument("--development-receipt", type=Path, required=True)
    register.add_argument("--out", type=Path, required=True)
    execute = commands.add_parser("run")
    execute.add_argument("--protocol", type=Path, required=True)
    execute.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "preregister":
        preregister(args.out, args.private, args.development_receipt)
    else:
        run(args.protocol, args.out)
