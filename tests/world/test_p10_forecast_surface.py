import json

import numpy as np
import pytest
from scipy import sparse

from vkm_world.observations.surface import surface_kinematics
from vkm_world.representations.world0.forecast_surface import (
    SurfaceSupport, bind_c1_surfaces, observe_accepted, surface_series,
)
from vkm_world.uncertainty.nroy import Rule, verdict_with_bounds
from vkm_world.uncertainty.p03_inverse import screen_linear_observations


IDS = ("a", "b", "c", "d")
XY = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
TRIANGLES = np.array([[0, 1, 2], [0, 2, 3]])


def support(**kwargs):
    return SurfaceSupport.from_raw_nodes(IDS, XY, "LOCAL_XY", "UNKNOWN", np.arange(4), 4, **kwargs)


def epoch(x, native, key, clock, transition, *, parent=None, representation="native", **options):
    return observe_accepted(x, np.array(native, dtype=float), trajectory_id=options.get("trajectory", "A"),
                            representation_id=representation, generation=key, parent_generation=parent,
                            clock_s=clock, transition=transition, accepted=options.get("accepted", True))


def test_steps_hold_event_and_transfer_with_one_centering_support():
    full = support(boundary=np.ones(4, dtype=bool), triangles=TRIANGLES)
    held = support(mask=np.array([True, True, True, False]))
    epochs = [
        epoch(full, [-10, -20, -30, -40], "0", 0, "ORIGIN"),
        epoch(full, [-12, -24, -34, -42], "1", 2, "INTERVAL", parent="0"),
        epoch(full, [-112, -124, -134, -142], "2", 2, "TRANSFER", parent="1", representation="refined"),
        epoch(held, [-113, -125, -136, -145], "3", 2, "EVENT", parent="2", representation="refined"),
        epoch(held, [-114, -126, -139, -149], "4", 3, "INTERVAL", parent="3", representation="refined"),
    ]
    report = surface_series(epochs, requested_clock_s=5, stop_reason="native guard", tie_tolerance_m=3.)
    a, b, transfer, event, final = report["epochs"]
    assert [row["clock_s"] for row in report["epochs"]] == [0, 2, 2, 2, 3]
    assert report["achieved_clock_s"] == 3 and report["stop_reason"] == "native guard"
    assert report["observation_datum"] == "UNKNOWN" and report["centering_mask"] == [True, True, True, False]
    assert a["interval_rate_m_per_s"] is None
    assert b["interval_rate_m_per_s"] == [1, 2, 2, 1]
    assert transfer["numerical_transfer_offset_m"] == [100] * 4
    assert event["instantaneous_event_jump_m"] == [1, 1, 2, None]
    assert event["interval_rate_m_per_s"] is None
    assert final["relative_to_origin_m"] == [104, 106, 109, None]
    assert final["physical_change_from_origin_m"] == [4, 6, 9, None]
    assert abs(sum(final["centered_relative_m"][:3])) < 1e-12
    assert final["max_physical_change"]["support_ids"] == ["b", "c"]
    json.dumps(report, allow_nan=False)


def test_signed_hierarchical_trace_and_fp64_difference_before_projection():
    operator = sparse.csr_matrix([[0.5, 0.5, 1.]])
    with pytest.raises(ValueError, match="constant displacement"):
        SurfaceSupport(("hat",), XY[:1], "LOCAL", "UNKNOWN", operator)
    s = SurfaceSupport(("hat",), XY[:1], "LOCAL", "UNKNOWN", operator, constant_mode=np.array([1., 1., 0.]))
    u = np.array([3., 5., -2.])
    assert s.settlement(u) @ np.array([4.]) == pytest.approx(u @ s.pullback([4.]))
    prior = np.array([32., 64., 0.])
    after = np.array([np.nextafter(32., np.inf), 64., 0.])
    result = surface_series([epoch(s, prior, "a", 0, "ORIGIN"),
                             epoch(s, after, "b", 1, "INTERVAL", parent="a")], requested_clock_s=1)
    assert s.settlement(after)[0] == s.settlement(prior)[0]
    assert result["epochs"][1]["interval_rate_m_per_s"][0] == -(after[0] - prior[0]) / 2


def test_causal_lineage_no_cross_branch_or_false_coverage():
    s = support()
    u = np.zeros(4)
    a = epoch(s, u, "a", 0, "ORIGIN")
    with pytest.raises(ValueError, match="Only accepted"):
        epoch(s, u, "b", 1, "INTERVAL", parent="a", accepted=False)
    with pytest.raises(ValueError, match="causal branch"):
        surface_series([a, epoch(s, u, "b", 1, "INTERVAL", parent="a", trajectory="B")], requested_clock_s=1)
    with pytest.raises(ValueError, match="causal branch"):
        surface_series([a, epoch(s, u, "b", 1, "INTERVAL", parent="unaccepted")], requested_clock_s=1)
    with pytest.raises(ValueError, match="representation"):
        surface_series([a, epoch(s, u, "b", 1, "INTERVAL", parent="a", representation="refined")],
                       requested_clock_s=1)
    with pytest.raises(ValueError, match="times"):
        surface_series([a, epoch(s, u, "b", 1, "EVENT", parent="a")], requested_clock_s=1)
    with pytest.raises(ValueError, match="actual reason"):
        surface_series([a], requested_clock_s=1)


def test_empty_common_mask_and_sparse_mutation_keep_binding():
    left = support(mask=np.array([True, True, False, False]))
    right = support(mask=np.array([False, False, True, True]))
    operator = left.vertical_operator
    before = left.operator_digest
    operator.data[:] = -1
    operator.indices[:] = 0
    np.testing.assert_array_equal(left.vertical_operator.toarray(), np.eye(4))
    assert left.operator_digest == before
    rows = surface_series([epoch(left, [1.] * 4, "a", 0, "ORIGIN"),
                           epoch(right, [2.] * 4, "b", 1, "INTERVAL", parent="a")], requested_clock_s=1)
    assert rows["centering_mask"] == [False] * 4
    for row in rows["epochs"]:
        assert row["relative_mean_m"] is None and row["centered_relative_m"] == [None] * 4


def test_c1_station_location_and_exact_zero_extension_on_an_interior_refinement():
    kwargs = dict(xy_m=XY, triangles=TRIANGLES, frame_id="LOCAL", vertical_raw_dofs=np.arange(4),
                  station_ids=("center",), station_xy_m=[[.5, .5]], station_weights=[[.5, 0., .5, 0.]])
    _, s0 = bind_c1_surfaces(raw_size=4, **kwargs)
    _, s1 = bind_c1_surfaces(raw_size=5, **kwargs)
    assert s0.trace_digest == s1.trace_digest and s0.operator_digest != s1.operator_digest
    with pytest.raises(ValueError, match="declared C1 location"):
        bind_c1_surfaces(raw_size=4, **dict(kwargs, station_xy_m=[[0., 0.]]))
    changed = np.nextafter(32., np.inf)
    earlier = epoch(s0, [32., 0., 64., 0.], "a", 0, "ORIGIN")
    later = epoch(s1, [changed, 0., 64., 0., 5000.], "b", 0, "TRANSFER", parent="a")
    row = surface_series([earlier, later], requested_clock_s=0)["epochs"][-1]
    assert row["numerical_transfer_offset_m"] == [-(changed - 32.) / 2]
    assert row["physical_change_from_origin_m"] == [0.]


def test_plane_and_piecewise_bowl_have_signed_slope_and_expected_laplacian():
    displacement = np.zeros((4, 3))
    displacement[:, 2] = -(1 + 2 * XY[:, 0] - 3 * XY[:, 1])
    plane = surface_kinematics(XY, TRIANGLES, displacement)
    np.testing.assert_allclose(plane["slope_xy"], [[2., -3.], [2., -3.]])
    np.testing.assert_allclose(plane["integrated_laplacian_m"], [0.])
    # A sampled xy saddle has a concave diagonal ridge under this P1 triangulation.
    displacement[:, 2] = -XY[:, 0] * XY[:, 1]
    saddle = surface_kinematics(XY, TRIANGLES, displacement)
    np.testing.assert_allclose(saddle["integrated_laplacian_m"], [-2.])


def test_synthetic_inverse_with_reference_offset_preserves_unobservable_forecast():
    design = np.array([[0., 1.], [1., 1.], [2., 1.]])
    nuisance = np.ones((3, 1))
    values = np.array([3., 3.5, 4.])
    # A shared epoch offset adds correlated covariance; reference-offset elimination leaves one mode.
    covariance = 0.01 * np.eye(3) + 0.2 * (nuisance @ nuisance.T)
    bounds = [[0., 1.], [0., 2.]]
    targets = [[0., 1.]]
    result = screen_linear_observations(design, values, covariance, bounds, targets,
                                        band=1.5, nuisance=nuisance)
    shifted = screen_linear_observations(design, values + 4, covariance, bounds, targets,
                                         band=1.5, nuisance=nuisance)
    assert result.verdict == shifted.verdict == "NOT_RULED_OUT_YET"
    assert result.rank == 1 and result.trf_fit is None
    np.testing.assert_allclose(abs(result.null_directions_scaled[:, 0]), [0., 1.], atol=1e-12)
    np.testing.assert_allclose(result.forecast_bounds, [[0., 2.]], atol=1e-12)
    np.testing.assert_allclose(shifted.forecast_bounds, result.forecast_bounds, atol=1e-12)
    ruled_out = screen_linear_observations(design, [0., 3., 0.], covariance, bounds, targets,
                                           band=1.5, nuisance=nuisance)
    assert ruled_out.verdict == "RULED_OUT"
    rule = Rule(combination="BOUND_SUM", threshold=3., owner_approved=True)
    assert verdict_with_bounds([2.9], [0.2], rule) == "UNRESOLVED"
    assert verdict_with_bounds([2.4], [0.2], rule) == "NOT_RULED_OUT_YET"
    assert verdict_with_bounds([3.4], [0.2], rule) == "RULED_OUT"
