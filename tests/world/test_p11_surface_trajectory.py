import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from vkm_world.representations.world0.forecast_surface import SurfaceSupport, observe_accepted, surface_series


@pytest.fixture(scope="module")
def projection():
    path = Path(__file__).resolve().parents[2] / "scripts/amhf_p11/observe_trajectory.py"
    spec = importlib.util.spec_from_file_location("p11_surface_trajectory_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_horizontal_uses_exact_signed_columns_on_shared_support(projection):
    dz = sparse.csr_matrix(([1., .25, .75], ([0, 1, 1], [1, 1, 3])), shape=(2, 6))
    products = SurfaceSupport(("rep1", "rep2"), [[0., 0.], [1., 0.]], "SH1", "UNKNOWN", dz,
                              constant_mode=[0, 1, 0, 1, 0, 0])
    # Native component addresses are intentionally not consecutive or sorted.
    mapping = np.array([[4, 2, 1], [0, 5, 3]], dtype=np.int64)
    directions = np.array([3., 1., 10., 2., 4., 8.], dtype=np.float64)
    x = projection.horizontal_trace(products, mapping, 0)
    y = projection.horizontal_trace(products, mapping, 1)
    np.testing.assert_array_equal(x.settlement(-directions), [4., 3.25])
    np.testing.assert_array_equal(y.settlement(-directions), [10., 8.5])
    np.testing.assert_array_equal(products.settlement(directions), [-1., -1.75])
    assert x.location_digest == y.location_digest == products.location_digest
    with pytest.raises(ValueError, match="unique native"):
        projection.horizontal_trace(products, np.array([[4, 2, 1], [0, 4, 3]]), 0)


def test_zero_trace_expansion_preserves_observations_and_transfer_separation(projection):
    support = SurfaceSupport(("rep",), [[0., 0.]], "SH1", "UNKNOWN", [[.25, .75]])
    expanded = projection.zero_pad_trace(support, 4)
    assert expanded.trace_digest == support.trace_digest
    assert expanded.geometry_digest == support.geometry_digest
    assert expanded.operator_digest != support.operator_digest
    np.testing.assert_array_equal(expanded.pullback([2.]), [-.5, -1.5, 0., 0.])
    assert expanded.settlement([2., 4., -1e20, 1e20]) == support.settlement([2., 4.])
    with pytest.raises(ValueError, match="append-only"):
        projection.zero_pad_trace(support, 2)

    def observe(trace, fields, phase, generation, parent, rep, epoch):
        return observe_accepted(trace, fields, trajectory_id="own", representation_id=rep, generation=generation,
                                parent_generation=parent, clock_s=epoch, transition=phase, accepted=True)

    origin = observe(support, [2., 4.], "ORIGIN", "pre", None, "old", 2)
    transfer = observe(expanded, [1., 4., -1e20, 1e20], "TRANSFER", "rebase", "pre", "new", 2)
    event = observe(expanded, [1., 2., -1e20, 1e20], "EVENT", "birth", "rebase", "mixed", 2)
    ramp = observe(expanded, [1., 0., -1e20, 1e20], "INTERVAL", "post", "birth", "mixed", 4)
    rows = surface_series((origin, transfer, event, ramp), requested_clock_s=4)["epochs"]
    assert rows[1]["numerical_transfer_offset_m"] == [.25]
    assert rows[1]["physical_change_from_origin_m"] == [0.]
    assert rows[1]["interval_rate_m_per_s"] is None
    assert rows[2]["instantaneous_event_jump_m"] == [1.5]
    assert rows[2]["interval_rate_m_per_s"] is None
    assert rows[3]["interval_rate_m_per_s"] == [.75]
    assert rows[3]["physical_change_from_origin_m"] == [3.]


def _product(epochs):
    def row(stamp, side, values, rate=None):
        return dict(clock_s=stamp, transition=side, physical_change_from_origin_m=values,
                    generation=f"{stamp}-{side}", dt_s=2 if rate else 0,
                    model_displacement_m=values, model_settlement_m=values, coverage_mask=[True, True],
                    interval_rate_m_per_s=rate, instantaneous_event_jump_m=[0., 0.] if side == "EVENT" else None,
                    numerical_transfer_offset_m=None)

    def axis():
        return dict(support_digest="abc", support_ids=("one", "two"), support_xy_m=((0., 0.), (1., 0.)),
                    epochs=[row(*items) for items in epochs])

    return dict(geometry="C1", exact_parent_p10_native_sha256="unique", physical_scenario_signature="H1",
                achieved_clock_s=epochs[-1][0], supports={k: {axis_name: axis() for axis_name in (
                    "X_SH1", "Y_SH1", "DOWN")} for k in ("FIELD", "PL12")})


def test_comparison_keeps_both_actual_event_sides(projection):
    first = _product([(0, "ORIGIN", [0., 0.]), (2, "INTERVAL", [1., 0.]),
                      (2, "EVENT", [1., 0.]), (4, "INTERVAL", [2., 1.])])
    other = _product([(0, "ORIGIN", [0., 0.]), (2, "INTERVAL", [1.1, 0.]),
                      (2, "EVENT", [1.1, 0.])])
    matched = projection.compare_at_common_epochs(first, other)["rows"][:3]
    assert {(row["clock_s"], row["transition"]) for row in matched} == {
        (0, "ORIGIN"), (2, "INTERVAL"), (2, "EVENT")}
    value = next(row for row in matched if row["transition"] == "INTERVAL")
    assert value["max_abs_down_m"] == pytest.approx(.1)
    other["exact_parent_p10_native_sha256"] = "unrelated"
    with pytest.raises(ValueError, match="same own physical problem"):
        projection.compare_at_common_epochs(first, other)


def test_parquet_preserves_event_offsets_and_nullable_rates(projection, tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    task = _product([(0, "ORIGIN", [0., 0.]), (2, "INTERVAL", [1., 0.], [.5, 0.]),
                     (2, "EVENT", [1., 0.])])
    path = tmp_path / "surface.parquet"
    assert projection.export_parquet(task, path) == 12
    data = pq.read_table(path)
    assert data.schema.field("x_sh1_transfer_offset_m").type == pa.float64()
    assert data.schema.field("down_event_jump_m").type == pa.float64()
    event = next(row for row in data.to_pylist() if row["transition"] == "EVENT")
    assert event["down_event_jump_m"] == 0. and event["down_rate_m_per_s"] is None
    interval = next(row for row in data.to_pylist() if row["transition"] == "INTERVAL")
    assert interval["down_interval_increment_m"] == 1.
