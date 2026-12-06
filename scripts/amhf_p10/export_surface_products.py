"""Export an isolated Parquet surface table and figures from admitted JSON readbacks."""

import argparse
import json
from pathlib import Path

import duckdb
import matplotlib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.tri import Triangulation

from read_surface_forecasts import digest, read, require
from vkm_world.observations.surface import surface_kinematics


VALUE_FIELDS = (
    "model_settlement_m", "relative_to_origin_m", "centered_relative_m", "physical_change_from_origin_m",
    "interval_rate_m_per_s", "instantaneous_event_jump_m", "numerical_transfer_offset_m",
)
MODEL_SCHEMA = pa.schema(
    [(key, pa.string()) for key in ("trajectory_id", "scope", "support", "station_or_node_id",
                                   "frame_id", "observation_datum", "transition", "representation_id",
                                   "generation", "parent_generation", "stop_reason")]
    + [(key, pa.int64()) for key in ("clock_s", "requested_clock_s", "achieved_clock_s", "dt_s")]
    + [("covered", pa.bool_())]
    + [(key, pa.float64()) for key in ("x_m", "y_m", *VALUE_FIELDS)]
)
BASELINE_SCHEMA = pa.schema(
    [(key, pa.string()) for key in ("variant", "station_id", "quantity", "historical_availability", "score_status")]
    + [("nominal_forecast_year", pa.int32()), ("cutoff_clock_s", pa.int64()), ("centered_increment_m", pa.float64())]
)
KINEMATICS_SCHEMA = pa.schema(
    [(key, pa.string()) for key in ("trajectory_id", "scope", "generation", "geometry", "kind")]
    + [(key, pa.int64()) for key in ("clock_s", "face", "edge_start", "edge_end")]
    + [(key, pa.float64()) for key in ("slope_x", "slope_y", "integrated_laplacian_m")]
)


def long_rows(dataset, support_type):
    for row in dataset["epochs"]:
        for i, support_id in enumerate(dataset["support_ids"]):
            x, y = dataset["support_xy_m"][i]
            yield dict(trajectory_id=dataset["trajectory_id"], scope=dataset["scope"],
                       support=support_type, station_or_node_id=support_id, x_m=x, y_m=y,
                       frame_id=dataset["frame_id"], observation_datum=dataset["observation_datum"],
                       clock_s=row["clock_s"], requested_clock_s=dataset["requested_clock_s"],
                       achieved_clock_s=dataset["achieved_clock_s"], dt_s=row["dt_s"],
                       covered=row["coverage_mask"][i], transition=row["transition"],
                       representation_id=row["representation_id"], generation=row["generation"],
                       parent_generation=row["parent_generation"], stop_reason=dataset["stop_reason"],
                       **{key: None if row[key] is None else row[key][i] for key in VALUE_FIELDS})


def surface_panel(ax, dataset, epoch, caption):
    x, y = np.asarray(dataset["support_xy_m"]).T
    triang = Triangulation(x, y, dataset["triangles"])
    covered = np.asarray(epoch["coverage_mask"], dtype=bool)
    if not covered.all():
        triang.set_mask(~covered[triang.triangles].all(axis=1))
    values = np.asarray(epoch["physical_change_from_origin_m"], dtype=float) * 1000
    ax.set(title=caption, xlabel="X SH1, м", ylabel="Y SH1, м", aspect="equal")
    return ax.tripcolor(triang, np.where(covered, values, 0), shading="gouraud", cmap="viridis")


def p09_figure(result, path):
    f, a = plt.subplots(1, 2, layout="constrained", figsize=(11, 4))
    field, profile = result["surface"], result["profile"]
    a[0].set_title("Расчётное оседание, ПЛ-12")
    origin = profile["epochs"][0]["clock_s"]
    stations = np.asarray(profile["support_xy_m"])
    chain = np.r_[0., np.linalg.norm(np.diff(stations, axis=0), axis=1).cumsum()]
    for row in profile["epochs"]:
        if row["clock_s"] in (origin + 3 * 31_557_600, profile["achieved_clock_s"]):
            change = np.asarray(row["physical_change_from_origin_m"], dtype=float)
            center = np.asarray(profile["centering_mask"], dtype=bool)
            centered = np.where(center, change - change[center].mean(), np.nan) if center.any() else np.full(len(change), np.nan)
            a[0].plot(chain, centered * 1000,
                      label=f"{2004 + (row['clock_s'] - origin) / 31_557_600:.3f}")
    a[0].set(xlabel="Расстояние по расчётной линии, м", ylabel="Центрированное приращение, мм")
    a[0].legend(title="Расчётная эпоха")
    image = surface_panel(a[1], field, field["epochs"][-1], "П09 · принятая граница расчёта")
    f.colorbar(image, ax=a[1], label="Оседание от состояния 2004, мм")
    f.savefig(path, dpi=160)
    plt.close(f)


def h05_figure(result, path):
    f, ax = plt.subplots(layout="constrained", figsize=(5.4, 4.5))
    field = result["whole_nodal_trace"]
    image = surface_panel(ax, field, field["epochs"][-1], "named_A · проверочный интервал после 2025")
    f.colorbar(image, ax=ax, label="Приращение оседания, мм")
    f.savefig(path, dpi=160)
    plt.close(f)


def derived_kinematics(dataset):
    xy = np.asarray(dataset["support_xy_m"])
    for row in dataset["epochs"]:
        # A partial mask does not establish an interior weak Laplacian across its gaps.
        if not all(row["coverage_mask"]):
            continue
        triangles = dataset["geometries"][row["geometry_digest"]]["triangles"]
        if triangles is None:
            continue
        state = np.zeros((len(xy), 3))
        state[:, 2] = -np.asarray(row["physical_change_from_origin_m"], dtype=float)
        if not np.isfinite(state).all():
            continue
        kin = surface_kinematics(xy, triangles, state)
        provenance = dict(trajectory_id=dataset["trajectory_id"], scope=dataset["scope"],
                          generation=row["generation"], clock_s=row["clock_s"], geometry=row["geometry_digest"])
        for face, direction in enumerate(kin["slope_xy"]):
            yield dict(provenance, kind="FACE_SLOPE", face=face, edge_start=None, edge_end=None,
                       slope_x=float(direction[0]), slope_y=float(direction[1]), integrated_laplacian_m=None)
        for edge, jump in zip(kin["interior_edges"], kin["integrated_laplacian_m"], strict=True):
            yield dict(provenance, kind="INTERIOR_EDGE_WEAK_LAPLACIAN", face=None,
                       edge_start=int(edge[0]), edge_end=int(edge[1]),
                       slope_x=None, slope_y=None, integrated_laplacian_m=float(jump))


def export(p09_path, h05_path, development_path, destination):
    p09, h05, development = read(p09_path), read(h05_path), read(development_path)
    destination.mkdir(exist_ok=False)
    table_path = destination / "AMHF_SURFACE_MODELS.parquet"
    datasets = ((p09["surface"], "FIELD"), (p09["profile"], "PL12"), (h05["whole_nodal_trace"], "FIELD"))
    rows = [row for dataset, kind in datasets for row in long_rows(dataset, kind)]
    with duckdb.connect() as database:
        pq.write_table(pa.Table.from_pylist(rows, schema=MODEL_SCHEMA), table_path, compression="zstd")
        table = database.read_parquet(str(table_path))
        groups = table.aggregate("trajectory_id, support, COUNT(*), COUNT(DISTINCT generation), "
                                 "MIN(clock_s), MAX(clock_s)", "trajectory_id, support").fetchall()
        require(sum(group[2] for group in groups) == len(rows) and len(groups) == 3,
                "Parquet query disagrees with the separate model-series outputs")
        require(table.filter("clock_s > achieved_clock_s OR (dt_s = 0 AND interval_rate_m_per_s IS NOT NULL)")
                .aggregate("COUNT(*)").fetchall() == [(0,)], "Invalid rates or post-frontier model rows")
        require(all(str(table.types[table.columns.index(key)]) == "DOUBLE" for key in VALUE_FIELDS),
                "Nullable surface output columns need an explicit numeric type")
    baseline_path = destination / "PL12_B0_B1_UNSCORED.parquet"
    baseline_rows = [
        dict(variant=variant, station_id=station, nominal_forecast_year=year,
             centered_increment_m=station_value, cutoff_clock_s=development["cutoff_clock_s"],
             quantity=development["quantity"], historical_availability=development["historical_availability"],
             score_status=development["score_status"])
        for variant, values in development["baselines_m"].items()
        for year, profile in zip(development["forecast_years"], values, strict=True)
        for station, station_value in zip(development["station_ids"], profile, strict=True)
    ]
    pq.write_table(pa.Table.from_pylist(baseline_rows, schema=BASELINE_SCHEMA), baseline_path, compression="zstd")
    kinematics_path = destination / "AMHF_SURFACE_KINEMATICS.parquet"
    kinematics_rows = [row for dataset, kind in datasets if kind == "FIELD" for row in derived_kinematics(dataset)]
    pq.write_table(pa.Table.from_pylist(kinematics_rows, schema=KINEMATICS_SCHEMA), kinematics_path, compression="zstd")
    p09_image = destination / "P09_ACCEPTED_FIELD_AND_PL12.png"
    h05_image = destination / "H05_SCOPED_INTERVAL.png"
    p09_figure(p09, p09_image)
    h05_figure(h05, h05_image)
    receipt = dict(
        scope="ISOLATED_MODEL_AND_UNSCORED_BASELINES_NO_CANONICAL_DATABASE_WRITE",
        model_rows=len(rows), baseline_rows=len(baseline_rows), kinematics_rows=len(kinematics_rows),
        baseline_score="NOT_RUN",
        group_order=["trajectory_id", "support", "rows", "generations", "start_clock_s", "end_clock_s"],
        grouped_duckdb_readback=groups, postgres_write="NOT_RUN",
        inputs={p.name: digest(p) for p in (p09_path, h05_path, development_path)},
        outputs={p.name: digest(p) for p in (table_path, baseline_path, kinematics_path, p09_image, h05_image)},
    )
    (destination / "EXPORT_RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("p09", type=Path)
    parser.add_argument("h05", type=Path)
    parser.add_argument("development", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export(args.p09, args.h05, args.development, args.destination)


if __name__ == "__main__":
    main()
