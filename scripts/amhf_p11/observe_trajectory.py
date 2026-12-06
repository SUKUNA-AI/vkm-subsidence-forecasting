"""Export an accepted P11 trajectory on the fixed C1 and nominal PL-12 surface traces."""

import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from scipy import sparse

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts/amhf_p10"))
from read_surface_forecasts import build_supports, checked, digest, read, require

from vkm_world.representations.world0.checkpoint_generation import resolve_generation
from vkm_world.representations.world0.forecast_runtime import ForecastRuntime
from vkm_world.representations.world0.forecast_surface import SurfaceSupport, observe_accepted, surface_series


AXES = ("X_SH1", "Y_SH1", "DOWN")


def current_runtime(path):
    current = resolve_generation(path)
    require(current is not None and current.admission is not None, "Missing accepted causal P11 state")
    admission = read(current.admission)
    return ForecastRuntime(path, trajectory_id=admission["identity"]["trajectory_id"])


def horizontal_trace(vertical, component_addresses, axis):
    """Use the same signed geometric trace on independently verified raw X/Y addresses."""
    coo = vertical.vertical_operator.tocoo()
    require(component_addresses.ndim == 2 and component_addresses.shape[1] == 3 and
            component_addresses.dtype.kind in "iu" and np.min(component_addresses) >= 0 and
            len(np.unique(component_addresses)) == component_addresses.size and
            np.max(component_addresses) < coo.shape[1], "Surface needs unique native X/Y/Z addresses")
    old_columns = component_addresses[:, 2]
    new_columns = component_addresses[:, axis]
    column_map = np.full(coo.shape[1], -1, dtype=np.int64)
    column_map[old_columns] = new_columns
    columns = column_map[coo.col]
    require(np.all(columns >= 0), "Unverified component of the inherited signed trace")
    operator = sparse.csr_matrix((coo.data, (coo.row, columns)), shape=coo.shape)
    mode = np.zeros(coo.shape[1])
    mode[new_columns] = vertical.constant_mode[old_columns]
    return SurfaceSupport(vertical.ids, vertical.xy_m, vertical.frame_id, vertical.datum_id, operator,
                          mask=vertical.mask, boundary=vertical.boundary, triangles=vertical.triangles,
                          constant_mode=mode)


def support_binding(p09, p10, raw_width):
    """Bind the whole-mine support and three independent WEDGE modes without reading observations."""
    locator = read(p09 / "LOCATOR_PROGRAM.json")["pins"]
    sources = read(p09 / "EXEC_PROGRAM_03.json")["pins"]
    ownership = read(checked(sources["ownership"]))
    program = read(checked(ownership["program"]))
    provider_path = checked(program["pins"]["frozen_carrier"])
    spec = importlib.util.spec_from_file_location("p11_readonly_surface_carrier", provider_path)
    provider = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(provider)
    geo, model, _, scatter, raw, compact_delta, _, _, _, _, free, dropped, slave, frozen = (
        provider.frozen_carrier()
    )
    require(frozen == ownership["provider_subpins"], "Original compact-to-raw C1 layout differs")
    field, pl12, c1, _ = build_supports(locator["surface"], locator["observation_support"],
                                       sources["trace"], raw_width)
    require(c1 == geo["geometry_id"].item() == model["geometry_id"].item(),
            "Source and accepted geometry must bind the same C1")
    assembly = read(p10 / "ASSEMBLY.json")
    proof = assembly["physical_support"]
    n_top = len(geo["xy"])
    top = np.arange(len(model["xyz"]) - n_top, len(model["xyz"]))
    compact = scatter[3 * top[:, None] + np.arange(3)]
    require(geo["horizon_names"][-1] == "SURFACE" and
            np.array_equal(model["xyz"][top, :2], geo["xy"]) and
            np.array_equal(model["xyz"][top, 2], geo["z"][:, -1]) and
            np.all(compact >= 0), "Native surface does not coincide with all nominal C1 top nodes")
    inherited = raw[compact]
    require(np.isin(inherited, free).all() and not np.intersect1d(inherited, np.r_[dropped, slave]).size,
            "An exterior component lies on a dropped or unresolved constraint")
    with (np.load(checked(sources["trace"]), allow_pickle=False) as trace,
          np.load(checked(sources["owned_forms"]), allow_pickle=False) as forms):
        extras = forms["tail_raw_dof_0"]
        extra_scale = 1. / np.sqrt(np.diagonal(forms["K"][:, 18:, 18:], axis1=1, axis2=2))
        require(np.array_equal(inherited[:, 2], trace["old_raw_dof"]) and
                np.array_equal(compact_delta[compact[:, 2]], trace["old_physical_scale"]) and
                np.array_equal(forms["parent_prisms_0"], trace["parent_prisms_0"]) and
                np.array_equal(extras[:, 2], trace["new_vertical_raw_dof"]) and
                np.array_equal(extras.ravel(), assembly["inherited_wedge_dof"]),
                "The horizontal addresses are inconsistent with the independently bound vertical trace")
    require(raw_width == assembly["raw_dof"] and proof["new_edge_basis_has_compact_support"] is True and
            not proof["overlap_with_existing_surface_wedge_tail_count"] and
            proof["tet_patch_z_range_m"][1] < min(float(np.min(geo["z"][:, -1])),
                                                 proof["five_wedge_z_range_m"][0]),
            "The own KrII carrier lacks a zero-trace proof for new local modes")
    columns = np.vstack((inherited, extras))
    scales = np.vstack((compact_delta[compact], extra_scale))
    supports = {name: {AXES[axis]: horizontal_trace(item, columns, axis) if axis < 2 else item
                       for axis in range(3)} for name, item in (("FIELD", field), ("PL12", pl12))}
    return c1, supports, columns, scales, dict(
        p10_assembly_sha256=digest(p10 / "ASSEMBLY.json"), p09_geometry_sha256=locator["surface"]["sha256"],
        p09_trace_sha256=sources["trace"]["sha256"], p09_wedge_forms_sha256=sources["owned_forms"]["sha256"],
        native_geometry_sha256=frozen["model"]["sha256"],
        compact_to_raw_sha256=frozen["B20_basis"]["sha256"], zero_trace_local_proof=proof,
    )


def observe(p09, p10, p11, horizon, *, pre_b24=None, b24=None):
    runtime = current_runtime(p11 / "accepted")
    generations = iter(runtime.accepted_states())
    origin = next(generations)
    pre_b24 = p11 if pre_b24 is None else pre_b24
    initial = read(pre_b24 / "PHYSICAL_RESUME.json")
    calendar = read(pre_b24 / "B24_SCOPE.json")
    birth = None
    registration = None
    if b24 is not None:
        birth = read(b24 / "B24_RESUME.json")
        registration = read(b24 / "OWN_B24_REGISTRATION.json")
        require(birth["status"] == "PASS_OWN_B24_H1_RAMP" and birth["all_original_thresholds_unchanged"] is True and
                birth["detached_calendar_commit_only"] is True and birth["archive_calendar_unchanged"] is True and
                birth["source_future_archive_opened"] is False and
                birth["source_p11_pre_generation"] == registration["source_pre_generation"] ==
                    initial["own_final_generation"] and
                registration["source_pre_manifest"] == initial["own_final_manifest_sha256"] and
                registration["event_ids"] == calendar["original_event_ids"] and
                registration["surface_wedge_depth_separation_m"] > 0. and
                registration["exact_original_b24_floor_and_roof_trace"] is True,
                "The own B24 event lacks an exact registered surface scope")
    post_interval = None
    if (p11 / "PHYSICAL_B25_PRE_RESUME.json").is_file():
        require(birth is not None, "A continuation beyond B24 needs the actual ramp admission")
        post_interval = read(p11 / "PHYSICAL_B25_PRE_RESUME.json")
        require(post_interval["calendar_written"] is False and post_interval["future_physical_archive_opened"] is False
                and post_interval["source_clock_s"] >= birth["actual_clock_s"],
                "Continuation receipt does not bind the admitted B24 ramp")
    prior = current_runtime(p10 / "accepted").current()
    original_path = p10 / "accepted" / prior.generation / "state.npz"
    require(initial["calendar_written"] is False and initial["future_physical_archive_opened"] is False and
            origin.admission["source_sha256"] == digest(original_path) == initial["original_p10_native_sha256"] and
            origin.admission["fields"] == prior.admission["fields"] and origin.clock_s == prior.clock_s and
            origin.clock_s == initial["source_clock_s"] and origin.event_cursor == prior.event_cursor,
            "P11 origin differs from the accepted own-P09 P10 frontier")
    raw_width = len(origin.fields["U"])
    c1, supports, indices, scales, binding = support_binding(p09, p10, raw_width)
    histories = {(kind, axis): [] for kind, by_axis in supports.items() for axis in by_axis}
    seen = []
    b24_recipe = {}

    def append(state, previous):
        transition = state.admission["transition"]
        require(state.identity.representation_sha256 == origin.identity.representation_sha256 and
                len(state.fields["U"]) == raw_width and
                state.fields["D"].shape == (raw_width,) and np.array_equal(state.fields["D"][indices], scales),
                "A new topology, transfer or constraint layout requires an explicit surface trace proof")
        if transition == "EVENT":
            require(birth is not None and state.generation == birth["alpha0_generation"] and
                    previous is not None and previous.generation == initial["own_final_generation"] and
                    state.admission["event_id"] in registration["event_ids"] and
                    state.admission["original_guards"]["research_scenario"] == registration and
                    all(state.admission["fields"][key] == previous.admission["fields"][key]
                        for key in ("U", "D", "Q")),
                    "Unqualified event or changed field on alpha-zero B24 registration")
            fields = state.fields
            clear = fields["B24_roof_birth_z_m"] - fields["B24_floor_birth_z_m"]
            require(np.all(clear > 0.), "B24 frozen PRE aperture is not positive")
            fractions = fields["B24_planned_height_m"] / clear
            fraction = float(np.median(fractions))
            declared = registration.get("fill_fraction", fraction)
            require(0. < fraction <= .70 + 1e-14 and
                    np.allclose(fractions, declared, rtol=0., atol=1e-14) and
                    np.isclose(np.sum(fields["B24_planned_mass_kg"]), registration["planned_model_mass_kg"],
                               rtol=1e-14, atol=0.),
                    "The stored B24 field does not reproduce the scenario's own fill fraction and planned mass")
            b24_recipe.update(fill_fraction=float(declared), planned_mass_kg=registration["planned_model_mass_kg"],
                              recipe_sha256=state.identity.recipe_sha256,
                              source_pre_generation=registration["source_pre_generation"],
                              source_pre_manifest=registration["source_pre_manifest"],
                              policy_sha256=registration["source_original_policy_sha256"],
                              static_sha256=registration["static_sha256"])
        else:
            require(transition in ("ORIGIN", "INTERVAL") and
                    (previous is None or state.identity == previous.identity),
                    "A new transfer or recipe change requires an explicit surface trace proof")
        for (kind, axis), epochs in histories.items():
            # The existing scalar output negates a positive-up trace. Invert the
            # argument on X/Y only so the reported displacement follows +X/+Y.
            raw = state.fields["U"] if axis == "DOWN" else -state.fields["U"]
            epochs.append(observe_accepted(
                supports[kind][axis], raw, trajectory_id=state.identity.trajectory_id,
                representation_id=state.identity.representation_sha256, generation=state.generation,
                parent_generation=state.parent_generation, clock_s=state.clock_s,
                transition=transition, accepted=True, scope="MODEL_ONLY"))
        seen.append(dict(generation=state.generation, parent_generation=state.parent_generation,
                         manifest_sha256=state.manifest_sha256, clock_s=state.clock_s,
                         event_cursor=state.event_cursor, transition=transition,
                         actual_route=state.admission.get("actual_route"),
                         native_fields=len(state.fields)))

    append(origin, None)
    frontier = origin
    for state in generations:
        append(state, frontier)
        frontier = state
    endpoints = {row["generation"]: row for row in seen}
    require(initial["own_final_generation"] in endpoints and
            endpoints[initial["own_final_generation"]]["manifest_sha256"] == initial["own_final_manifest_sha256"],
            "Own B24 PRE is missing from this trajectory")
    expected = (initial["own_final_generation"], initial["own_final_manifest_sha256"], initial["frontier_clock_s"],
                initial["event_cursor"])
    reason = initial["stop_reason"] or calendar["carrier_transfer"]
    reached = "B24_PRE" if frontier.clock_s == calendar["archived_event_clock_s"] else "INTERVAL"
    native_requested = initial["requested_clock_s"]
    if birth is not None:
        ramp = endpoints[birth["own_final_generation"]]
        require(ramp["manifest_sha256"] == birth["manifest_sha256"] and ramp["clock_s"] == birth["actual_clock_s"] and
                ramp["native_fields"] == birth["native_field_count"], "Own B24 ramp endpoint differs from admission")
        expected = (birth["own_final_generation"], birth["manifest_sha256"], birth["actual_clock_s"],
                    birth["event_cursor"])
        reached, reason = "B24_RAMP_FINAL", "NO_ACCEPTED_B25_CONTINUATION_IN_SOURCE"
        native_requested = birth["actual_clock_s"]
    if post_interval is not None:
        steps = post_interval["accepted_steps"]
        invocation_parent = steps[0]["parent_generation"] if steps else post_interval["final_generation"]
        source = endpoints.get(invocation_parent)
        require(source is not None and source["clock_s"] == post_interval["source_clock_s"] and
                source["event_cursor"] == birth["event_cursor"] and
                len(steps) < len(seen) and all(
                    all(receipt[key] == row[key] for key in (
                        "generation", "parent_generation", "manifest_sha256", "clock_s", "event_cursor"))
                    for receipt, row in zip(steps, seen[-len(steps):] if steps else (), strict=True)),
                "The resumed B25 PRE invocation does not match the admitted suffix")
        expected = (post_interval["final_generation"], post_interval["manifest_sha256"],
                    post_interval["final_clock_s"], post_interval["event_cursor"])
        reached = "B25_PRE" if frontier.clock_s == post_interval["next_calendar_s"] else "B24_INTERVAL"
        reason = post_interval["stop_reason"] or "NEXT_B25_EVENT_NOT_ADMITTED_IN_SOURCE"
        native_requested = post_interval["requested_clock_s"]
    require((frontier.generation, frontier.manifest_sha256, frontier.clock_s, frontier.event_cursor) == expected
            and horizon >= frontier.clock_s,
            "Requested output and durable P11 frontier differ")
    if horizon == frontier.clock_s:
        reason = None
    output = {"FIELD": {}, "PL12": {}}
    for (kind, axis), epochs in histories.items():
        series = surface_series(epochs, requested_clock_s=horizon, stop_reason=reason)
        if axis != "DOWN":
            series["quantity"] = f"MODEL_DISPLACEMENT_POSITIVE_{axis}"
            for row in series["epochs"]:
                row["model_displacement_m"] = row.pop("model_settlement_m")
        output[kind][axis] = series
    return dict(schema="vkm.amhf.p11.accepted-vector-surface/1", scope="MODEL_ONLY",
                geometry=c1, field_observations_opened=False, score_status="NOT_RUN",
                accepted_scope=reached, native_requested_clock_s=native_requested,
                requested_clock_s=horizon, achieved_clock_s=frontier.clock_s, stop_reason=reason,
                invocation_origin_clock_s=origin.clock_s if post_interval is None else post_interval["source_clock_s"],
                event_cursor=frontier.event_cursor, exact_parent_p10_generation=prior.generation,
                exact_parent_p10_native_sha256=initial["original_p10_native_sha256"],
                physical_scenario_signature=initial["scenario_signature"],
                event_registration_sha256=None if registration is None else digest(b24 / "OWN_B24_REGISTRATION.json"),
                b24_ramp=None if birth is None else dict(
                    birth_generation=birth["alpha0_generation"], ramp_final_generation=birth["own_final_generation"],
                    duration_s=birth["actual_clock_s"]-calendar["archived_event_clock_s"],
                    scenario=registration["scenario"], **b24_recipe),
                frontier_fields=len(frontier.fields), frontier_q_sha256=frontier.admission["fields"]["Q"],
                support_binding=binding, generations=seen, supports=output)


def summary(product):
    supports = product["supports"]
    field = supports["FIELD"]["DOWN"]
    pl12 = supports["PL12"]["DOWN"]
    xyz = np.column_stack([supports["FIELD"][name]["epochs"][-1]["physical_change_from_origin_m"] for name in AXES])
    trace = np.asarray(pl12["epochs"][-1]["physical_change_from_origin_m"])
    horizontal = np.linalg.norm(xyz[:, :2], axis=1)
    payload = dict(
        scope=product["scope"], attained=product["accepted_scope"], origin_clock_s=field["epochs"][0]["clock_s"],
        achieved_clock_s=product["achieved_clock_s"], requested_clock_s=product["requested_clock_s"],
        stop_reason=product["stop_reason"], event_cursor=product["event_cursor"],
        accepted_generations=len(field["epochs"]),
        accepted_intervals=sum(row["transition"] == "INTERVAL" for row in field["epochs"]),
        accepted_events=sum(row["transition"] == "EVENT" for row in field["epochs"]),
        surface_points=len(field["support_ids"]), pl12_points=len(pl12["support_ids"]),
        field_mean_down_m=float(np.mean(xyz[:, 2])), field_max_down_m=float(np.max(xyz[:, 2])),
        field_max_down_id=field["support_ids"][int(np.argmax(xyz[:, 2]))],
        field_max_down_at_boundary=field["boundary_mask"][int(np.argmax(xyz[:, 2]))],
        field_max_horizontal_m=float(np.max(horizontal)),
        field_max_horizontal_id=field["support_ids"][int(np.argmax(horizontal))],
        field_p95_down_m=float(np.quantile(xyz[:, 2], .95)),
        field_p95_horizontal_m=float(np.quantile(horizontal, .95)),
        pl12_mean_down_m=float(np.mean(trace)), pl12_shape_rms_m=float(np.sqrt(np.mean((trace-trace.mean())**2))),
        pl12_span_down_m=float(np.ptp(trace)), field_scoring=product["score_status"],
    )
    if product["b24_ramp"] is not None:
        birth = product["b24_ramp"]
        rows = {row["generation"]: row for row in field["epochs"]}
        birth_row = rows[birth["birth_generation"]]
        final_row = rows[birth["ramp_final_generation"]]
        delta = np.asarray(final_row["physical_change_from_origin_m"]) - birth_row["physical_change_from_origin_m"]
        payload["b24_ramp"] = dict(**birth, zero_time_max_abs_vertical_jump_m=
                                   float(np.max(np.abs(birth_row["instantaneous_event_jump_m"]))),
                                   physical_vertical_increment_max_m=float(np.max(delta)),
                                   physical_vertical_increment_mean_m=float(np.mean(delta)))
    return payload


def compare_at_common_epochs(reference, candidate, *, different_b24_scenarios=False):
    """Compare model increments on exact shared support, time and physical input scope."""
    for key in ("geometry", "exact_parent_p10_native_sha256", "physical_scenario_signature"):
        require(reference[key] == candidate[key], "Comparison requires the same own physical problem")
    ref_b24, cand_b24 = (product.get("b24_ramp") for product in (reference, candidate))
    if different_b24_scenarios:
        require(ref_b24 is not None and cand_b24 is not None and all(ref_b24[key] == cand_b24[key] for key in (
            "scenario", "duration_s", "static_sha256", "policy_sha256", "source_pre_generation", "source_pre_manifest",
        )) and ref_b24["recipe_sha256"] != cand_b24["recipe_sha256"] and
                abs(ref_b24["fill_fraction"] - cand_b24["fill_fraction"]) > 1e-14,
                "A scenario contrast needs distinct B24 fill recipes on the same accepted PRE and policy")
    elif ref_b24 is not None and cand_b24 is not None:
        require(ref_b24["recipe_sha256"] == cand_b24["recipe_sha256"],
                "Route comparisons require the same B24 recipe. Use the explicit scenario contrast")
    rows = []
    for kind in ("FIELD", "PL12"):
        reference_support = reference["supports"][kind]
        candidate_support = candidate["supports"][kind]
        for axis in AXES:
            require(reference_support[axis]["support_digest"] == candidate_support[axis]["support_digest"],
                    "Comparison requires identical observation locations")
        def keyed(support):
            return {axis: {(e["clock_s"], e["transition"]): e for e in support[axis]["epochs"]} for axis in AXES}

        by_ref, by_cand = keyed(reference_support), keyed(candidate_support)
        for key in by_ref["DOWN"]:
            if key not in by_cand["DOWN"]:
                continue
            if different_b24_scenarios:
                require(all(by_ref[a][key]["operator_digest"] == by_cand[a][key]["operator_digest"] and
                            by_ref[a][key]["coverage_mask"] == by_cand[a][key]["coverage_mask"] for a in AXES),
                        "A B24 fill contrast requires the same component operators and available rows")
            delta = np.column_stack([
                np.asarray(by_cand[a][key]["physical_change_from_origin_m"], dtype=float) -
                np.asarray(by_ref[a][key]["physical_change_from_origin_m"], dtype=float) for a in AXES
            ])
            common = np.isfinite(delta).all(axis=1)
            if common.any():
                val = delta[common]
                rows.append(dict(support=kind, clock_s=key[0], transition=key[1], common_points=int(common.sum()),
                                 max_abs_down_m=float(np.max(np.abs(val[:, 2]))),
                                 mean_down_m=float(np.mean(val[:, 2])),
                                 rms_down_m=float(np.sqrt(np.mean(val[:, 2]**2))),
                                 shape_rms_down_m=float(np.std(val[:, 2])),
                                 max_horizontal_m=float(np.max(np.linalg.norm(val[:, :2], axis=1)))))
    scope = ("MODEL_ONLY_DIFFERENT_B24_FILL_FRACTIONS_EXACT_SHARED_CLOCKS" if different_b24_scenarios else
             "MODEL_ONLY_SAME_PHYSICAL_PROBLEM_EXACT_SHARED_CLOCKS")
    return dict(scope=scope, delta="candidate_minus_reference", reference_b24=ref_b24, candidate_b24=cand_b24,
                reference_frontier_s=reference["achieved_clock_s"], candidate_frontier_s=candidate["achieved_clock_s"],
                rows=rows)


def export_parquet(product, path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    labels = [("support", pa.string()), ("support_id", pa.string()), ("generation", pa.string()),
              ("clock_s", pa.int64()), ("dt_s", pa.int64()), ("transition", pa.string()),
              ("coverage", pa.bool_()), ("xy_x_m", pa.float64()), ("xy_y_m", pa.float64())]
    kinds = ("model_m", "physical_from_origin_m", "interval_increment_m", "rate_m_per_s",
             "event_jump_m", "transfer_offset_m")
    axes = tuple(axis.lower() for axis in AXES)
    schema = pa.schema(labels + [(f"{axis}_{name}", pa.float64()) for axis in axes for name in kinds])
    rows = []
    for kind, by_component in product["supports"].items():
        down = by_component["DOWN"]
        for epochs in zip(*(by_component[axis]["epochs"] for axis in AXES), strict=True):
            epoch = epochs[-1]
            for i, key in enumerate(down["support_ids"]):
                position = down["support_xy_m"][i]
                row = dict(support=kind, support_id=key, generation=epoch["generation"],
                           clock_s=epoch["clock_s"], dt_s=epoch["dt_s"], transition=epoch["transition"],
                           coverage=epoch["coverage_mask"][i], xy_x_m=position[0], xy_y_m=position[1])
                for axis, point in zip(axes, epochs, strict=True):
                    model_key = "model_settlement_m" if axis == "down" else "model_displacement_m"
                    speed, jump, offset = [None if point[key] is None else point[key][i] for key in (
                        "interval_rate_m_per_s", "instantaneous_event_jump_m", "numerical_transfer_offset_m")]
                    values = (point[model_key][i], point["physical_change_from_origin_m"][i],
                              None if speed is None else speed * epoch["dt_s"], speed, jump, offset)
                    row.update({f"{axis}_{key}": value for key, value in zip(kinds, values, strict=True)})
                rows.append(row)
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path)
    return len(rows)


def draw(product, path):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    fig = Figure(figsize=(14, 6), layout="constrained")
    FigureCanvasAgg(fig)
    field = product["supports"]["FIELD"]["DOWN"]
    pl12 = product["supports"]["PL12"]["DOWN"]
    points = np.asarray(field["support_xy_m"])
    values = np.asarray(field["epochs"][-1]["physical_change_from_origin_m"]) * 1000.
    stations = np.asarray(pl12["support_xy_m"])
    distance = np.insert(np.cumsum(np.linalg.norm(np.diff(stations, axis=0), axis=1)), 0, 0.)
    a, b = fig.subplots(1, 2)
    traced = a.tripcolor(*points.T, field["triangles"], values, shading="gouraud", cmap="viridis")
    fig.colorbar(traced, ax=a, label="Оседание от 2010, мм")
    a.plot(*stations.T, color="white", linewidth=1.2, label="ПЛ-12")
    a.set(xlabel="X в SH1, м", ylabel="Y в SH1, м", title="Расчётная поверхность СКРУ-1")
    a.set_aspect("equal")
    a.legend(loc="upper left")
    for row in (pl12["epochs"][len(pl12["epochs"])//2], pl12["epochs"][-1]):
        b.plot(distance, np.asarray(row["physical_change_from_origin_m"])*1000.,
               marker=".", label=f"{row['clock_s']} с")
    b.set(xlabel="Расстояние вдоль номинального профиля, м", ylabel="Оседание от 2010, мм",
          title="Модельное приращение ПЛ-12")
    b.legend()
    b.grid(alpha=.2)
    fig.suptitle(f"AMHF P11 · Собственная траектория P09 · {product['achieved_clock_s']} с")
    fig.savefig(path, dpi=160)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--p09", type=Path, required=True, help="Previous refine run, geometry bindings only")
    cli.add_argument("--p10", type=Path, required=True, help="Own accepted P10 mechanics trajectory")
    cli.add_argument("--p11", type=Path, required=True, help="Accepted P11 physical trajectory and receipt")
    cli.add_argument("--pre-b24", type=Path, help="Original own PRE receipts for a continued path")
    cli.add_argument("--b24", type=Path, help="Original admitted B24 event and physical ramp receipts")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--horizon", type=int, required=True, help="Requested exact model clock in seconds")
    cli.add_argument("--plot", action="store_true")
    cli.add_argument("--parquet", action="store_true")
    comparison_input = cli.add_mutually_exclusive_group()
    comparison_input.add_argument("--reference", type=Path, help="Compare identical scenarios on exact shared epochs")
    comparison_input.add_argument("--scenario-reference", type=Path, help="Contrast different B24 fill fractions")
    args = cli.parse_args()
    product = observe(args.p09, args.p10, args.p11, args.horizon, pre_b24=args.pre_b24, b24=args.b24)
    args.out.mkdir(parents=True, exist_ok=False)
    output = args.out / "P11_SURFACE_MODEL_ONLY.json"
    output.write_text(json.dumps(product, ensure_ascii=False, allow_nan=False, separators=(",", ":"))+"\n",
                      encoding="utf-8")
    receipt = summary(product)
    receipt["surface_sha256"] = digest(output)
    if args.parquet:
        rows = args.out / "P11_SURFACE_MODEL_ONLY.parquet"
        receipt["parquet_rows"] = export_parquet(product, rows)
        receipt["parquet_sha256"] = digest(rows)
    reference = args.scenario_reference or args.reference
    if reference:
        compared = args.out / "P11_SURFACE_COMPARISON.json"
        comparison = compare_at_common_epochs(read(reference), product,
                                              different_b24_scenarios=args.scenario_reference is not None)
        comparison["reference_sha256"] = digest(reference)
        compared.write_text(json.dumps(comparison, ensure_ascii=False, allow_nan=False, indent=2)+"\n",
                            encoding="utf-8")
        receipt["comparison_sha256"] = digest(compared)
    if args.plot:
        graph = args.out / "P11_SURFACE.png"
        draw(product, graph)
        receipt["plot_sha256"] = digest(graph)
    (args.out / "P11_SURFACE_SUMMARY.json").write_text(
        json.dumps(receipt, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
