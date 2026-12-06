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
from vkm_world.representations.world0.event_state_io import array_digest
from vkm_world.representations.world0.forecast_runtime import ForecastRuntime
from vkm_world.representations.world0.forecast_surface import SurfaceSupport, observe_accepted, surface_series


AXES = ("X_SH1", "Y_SH1", "DOWN")
FINAL_S = 2903299200
STEP_KEYS = ("generation", "parent_generation", "manifest_sha256", "clock_s", "event_cursor")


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


def zero_pad_trace(trace, width):
    """Keep the original signed trace on a carrier with zero exterior support in its new modes."""
    operator = trace.vertical_operator
    old_width = operator.shape[1]
    require(width > old_width, "Only append-only surface transfer is supported")
    padded = sparse.csr_matrix((operator.data, operator.indices, operator.indptr),
                               shape=(operator.shape[0], width))
    mode = None if trace.constant_mode is None else np.pad(trace.constant_mode, (0, width - old_width))
    result = SurfaceSupport(trace.ids, trace.xy_m, trace.frame_id, trace.datum_id, padded,
                            mask=trace.mask, boundary=trace.boundary, triangles=trace.triangles,
                            constant_mode=mode)
    require(result.trace_digest == trace.trace_digest and result.geometry_digest == trace.geometry_digest,
            "B25 extension changed signed surface coefficients or original geometry")
    return result


def b25_pin(pin):
    path = Path(pin["path"])
    require(digest(path) == pin["sha256"], f"Changed selected B25 qualification artifact: {path.name}")
    return path


def verify_b25_native(state, pin):
    """Match the committed physical fields to the native stage published by the B25 solver."""
    with np.load(b25_pin(pin), allow_pickle=False) as archive:
        field_names = {name[6:] for name in archive.files if name.startswith("field_")}
        require(field_names == state.admission["fields"].keys() and all(
            array_digest(archive[f"field_{name}"]) == state.admission["fields"][name] for name in field_names),
            "The committed B25 generation differs from its qualified native stage")


def bind_b25(directory, disjoint_path, prior, predecessor, c1, raw_width, indices, binding):
    qualification_path = directory / "OWN_B25_QUALIFIED.json"
    qualification = read(qualification_path)
    event = qualification["recipe"]
    disjoint = read(disjoint_path)
    require(qualification["status"] == "QUALIFIED_OWN_B25_DETACHED" and qualification["originals_untouched"] is True
            and qualification["archive_state_used"] is False
            and qualification["source_clock_s"] == prior["next_calendar_s"] == predecessor.clock_s
            and qualification["source_b25_pre_generation"] == prior["final_generation"] == predecessor.generation
            and qualification["source_b25_pre_manifest_sha256"] == prior["manifest_sha256"] ==
            predecessor.manifest_sha256
            and predecessor.event_cursor == 24 and disjoint["status"] == "PASS_B25_DISJOINT_OWN_P09_SURFACE"
            and disjoint["C1"] == c1 and disjoint["B25_cut_to_wedge_vertical_margin_m"] > 0.
            and disjoint["original_B25_signed_delta_sha256"] == event["signed_delta"]["sha256"]
            and disjoint["original_B25_rebase_plan_sha256"] == event["rebase_plan"]["sha256"]
            and disjoint["sources"]["P09_owned_forms"]["sha256"] == binding["p09_wedge_forms_sha256"]
            and disjoint["sources"]["P10_own_L1_assembly"]["sha256"] == binding["p10_assembly_sha256"]
            and np.array_equal(disjoint["own_surface_DOF_positions_0"], indices[-5:].ravel())
            and not any(disjoint["intersections"][name] for name in (
                "raw_all_strip_prisms", "raw_all_strip_plan_faces", "signed_positive_prisms",
                "B25_floor_prisms", "B25_roof_prisms")),
            "Exact B25 PRE and disjointness of the live surface supports are required")
    level_pin = qualification["levels"][-1]["checkpoint"]
    level = read(b25_pin(level_pin))
    project = read(b25_pin(level["projection"]["proof"]))
    algebra = read(b25_pin(level["algebraic_support"]))
    require(level["level"] == 4 and level["B24_prefix_native_size"] == raw_width
            and project["status"] == "MEASURED_B25_PRE_PROJECTION" and project["budget_pass"] is True
            and project["same_physical_support_and_embedded_potential"] is True
            and project["clock_s"] == predecessor.clock_s and project["duration_s"] == 0.
            and algebra["status"] == "PASS_SCOPED_MIXED_ALGEBRAIC_SUPPORT"
            and not np.intersect1d(algebra["changed_raw_0"], indices).size,
            "Qualified same-time B25 projection or unchanged surface rows are missing")
    with np.load(b25_pin(level["layout"]), allow_pickle=False) as layout:
        full_scale, free = layout["D"], layout["free"]
        added = int(layout["B25_new_coordinates"])
        width = raw_width + added
        require(int(layout["B24_prefix"]) == raw_width and added > 0 and full_scale.shape == (width,)
                and np.array_equal(full_scale[:raw_width], predecessor.fields["D"])
                and np.all(np.diff(free) > 0) and np.array_equal(free[-added:], np.arange(raw_width, width)),
                "The B25 layout must retain the original scale and append independent local modes")
    lift = sparse.load_npz(b25_pin(level["P1"])).tocsr()
    observed_rows = np.unique(indices)
    readback_rows = np.r_[observed_rows, np.arange(raw_width, width)]
    action = lift[readback_rows]
    free_columns = np.searchsorted(free, readback_rows)
    require(lift.shape == (width, len(free)) and np.isin(readback_rows, free).all()
            and not lift[:raw_width, -added:].nnz
            and np.all(np.diff(action.indptr) == 1)
            and np.array_equal(action.indices, free_columns)
            and np.array_equal(action.data, np.ones(len(readback_rows))),
            "P1 does not preserve independent unit rows for the exterior trace and new B25 modes")
    evidence = dict(disjoint_sha256=digest(disjoint_path), qualification_sha256=digest(qualification_path),
                    l4_sha256=level_pin["sha256"], layout_sha256=level["layout"]["sha256"],
                    P1_sha256=level["P1"]["sha256"], prior_width=raw_width, active_width=width,
                    local_zero_trace_mode_count=added, independent_checked_surface_dof=len(observed_rows),
                    depth_separation_m=disjoint["B25_cut_to_wedge_vertical_margin_m"])
    return qualification, level, full_scale, evidence


def receipt_steps_match(steps, seen, first):
    rows = seen[first:first + len(steps)]
    return len(rows) == len(steps) and all(
        all(receipt[key] == row[key] for key in STEP_KEYS) for receipt, row in zip(steps, rows, strict=True))


def observe(p09, p10, p11, horizon, *, pre_b24=None, b24=None, pre_b25=None, b25=None,
            b25_disjoint=None, b25_ramp_only=False):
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
    pre_b25 = p11 if pre_b25 is None else pre_b25
    if (pre_b25 / "PHYSICAL_B25_PRE_RESUME.json").is_file():
        require(birth is not None, "A continuation beyond B24 needs the actual ramp admission")
        post_interval = read(pre_b25 / "PHYSICAL_B25_PRE_RESUME.json")
        require(post_interval["calendar_written"] is False and post_interval["future_physical_archive_opened"] is False
                and post_interval["source_clock_s"] >= birth["actual_clock_s"],
                "Continuation receipt does not bind the admitted B24 ramp")
    b25_commit = final_receipt = b25_data = None
    if b25 is not None:
        require(post_interval is not None and b25_disjoint is not None,
                "B25 observation needs the exact PRE receipt and the local support proof")
        b25_commit = read(p11 / "B25_EVENT_RESUME.json")
        require(b25_commit["status"] == "PASS_OWN_B25_ATOMIC" and b25_commit["cursor"] == 25
                and b25_commit["original_native_fine_state_bitwise_exact"] is True
                and b25_commit["original_limits_unchanged"] is True
                and b25_commit["original_calendar_changed"] is False
                and b25_commit["future_physical_archive_opened"] is False,
                "A detached or incomplete B25 candidate cannot enter the accepted observation")
        if not b25_ramp_only:
            final_receipt = read(p11 / "P11_FINAL_RESUME.json")
            require(final_receipt["status"] in ("PASS_OWN_P11_FINAL", "HOLD_ORIGINAL_PHYSICS")
                    and (final_receipt["status"] == "PASS_OWN_P11_FINAL") ==
                    (final_receipt["reason"] is None and final_receipt["reached_s"] == final_receipt["requested_s"])
                    and final_receipt["own_b25_ramp_end_s"] == b25_commit["clock_s"]
                    and final_receipt["event_cursor"] == 25 and final_receipt["no_new_material_exemptions"] is True
                    and final_receipt["frozen_archive_calendar_written"] is False
                    and final_receipt["field_validation"] == "NOT_RUN",
                    "The final receipt changes the own B25 trajectory or assumptions")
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
    b25_recipe = {}

    def append(state, previous):
        nonlocal b25_data, supports
        transition = state.admission["transition"]
        if transition == "TRANSFER":
            require(b25_commit is not None and b25_data is None and previous is not None,
                    "A new transfer requires the exact B25 carrier qualification")
            b25_data = bind_b25(b25, b25_disjoint, post_interval, previous, c1, raw_width, indices, binding)
            qualification, level, _, evidence = b25_data
            verify_b25_native(state, level["projection"]["candidate"]["data"])
            guards = state.admission["original_guards"]
            require(guards["proof"] == level["projection"]["proof"] and guards["same_time_transfer"] is True
                    and guards["physical_dissipation_J"] == 0. and state.event_cursor == previous.event_cursor
                    and state.clock_s == previous.clock_s and all(np.array_equal(
                        state.fields[key][:raw_width], previous.fields[key]) for key in ("Q", "D"))
                    and all(state.admission["fields"][key] == previous.admission["fields"][key]
                            for key in ("local_maxwell", "ep", "chi")),
                    "The observed B25 transfer changed inherited memory or physical time")
            supports = {kind: {axis: zero_pad_trace(trace, evidence["active_width"])
                               for axis, trace in traces.items()} for kind, traces in supports.items()}
            b25_recipe.update(evidence, transfer_generation=state.generation, event_clock_s=state.clock_s,
                              ramp_final_generation=b25_commit["ramp_end"],
                              duration_s=qualification["ramp_end_clock_s"] - state.clock_s)
        if b25_data is None:
            require(state.identity.representation_sha256 == origin.identity.representation_sha256,
                    "A different representation appeared before the qualified B25 transfer")
        else:
            require(np.array_equal(state.fields["D"], b25_data[2]),
                    "The live B25 state does not match the filed native scaling")
        active_width = raw_width if b25_data is None else b25_recipe["active_width"]
        require(len(state.fields["U"]) == active_width and state.fields["D"].shape == (active_width,)
                and np.array_equal(state.fields["D"][indices], scales),
                "A new topology, transfer or constraint layout requires an explicit surface trace proof")
        if transition == "EVENT" and b25_data is not None:
            qualification, level, _, _ = b25_data
            guards = state.admission["original_guards"]
            require(b25_commit["event_generation"] == state.generation
                    and previous.generation == b25_recipe["transfer_generation"]
                    and state.admission["event_id"] == "B25" and state.event_cursor == 25
                    and len(guards["adopted_c4_events"]) == b25_commit["event_count"]
                    and guards["quality"] == level["dry_qualification"]
                    and guards["birth_occupancy"] == qualification["occupancy"]
                    and guards["independent_ramp"] == level["ramp_ledger"],
                    "B25 event does not match the selected admitted cut, birth, and ramp")
            verify_b25_native(state, qualification["alpha0"]["data"])
            b25_recipe.update(event_generation=state.generation, event_ids=guards["adopted_c4_events"],
                              recipe_sha256=state.identity.recipe_sha256)
        elif transition == "EVENT":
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
        elif transition != "TRANSFER":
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
                         event_id=state.admission.get("event_id"), raw_width=active_width,
                         actual_route=state.admission.get("actual_route"),
                         native_fields=len(state.fields)))

    append(origin, None)
    frontier = origin
    for state in generations:
        append(state, frontier)
        frontier = state
        if b25_commit is not None and state.generation == b25_commit["ramp_end"]:
            verify_b25_native(state, b25_data[0]["candidate"]["data"])
            if b25_ramp_only:
                break
    endpoints = {row["generation"]: row for row in seen}
    positions = {row["generation"]: index for index, row in enumerate(seen)}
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
        pre_generation = post_interval["final_generation"]
        require(source is not None and source["clock_s"] == post_interval["source_clock_s"] and
                source["event_cursor"] == birth["event_cursor"] and pre_generation in endpoints
                and positions[invocation_parent] + len(steps) == positions[pre_generation]
                and receipt_steps_match(steps, seen, positions[invocation_parent] + 1),
                "The resumed B25 PRE invocation does not match the admitted suffix")
        expected = (post_interval["final_generation"], post_interval["manifest_sha256"],
                    post_interval["final_clock_s"], post_interval["event_cursor"])
        reached = "B25_PRE" if frontier.clock_s == post_interval["next_calendar_s"] else "B24_INTERVAL"
        reason = post_interval["stop_reason"] or "NEXT_B25_EVENT_NOT_ADMITTED_IN_SOURCE"
        native_requested = post_interval["requested_clock_s"]
    if b25_commit is not None:
        ramp = endpoints.get(b25_commit["ramp_end"])
        require(ramp is not None and ramp["event_cursor"] == 25 and ramp["clock_s"] == b25_commit["clock_s"]
                and ramp["clock_s"] == b25_data[0]["ramp_end_clock_s"]
                and ramp["manifest_sha256"] == b25_commit["causal_lineage"]
                and ramp["native_fields"] == b25_commit["native_fields"],
                "Own B25 ramp endpoint or lineage differs from its atomic admission")
        expected = (ramp["generation"], ramp["manifest_sha256"], ramp["clock_s"], 25)
        reached, reason = "B25_RAMP_FINAL", "FINAL_TAIL_NOT_INCLUDED_IN_RAMP_READBACK"
        native_requested = FINAL_S
        if final_receipt is not None:
            steps = final_receipt["accepted_tail"]
            require(receipt_steps_match(steps, seen, positions[ramp["generation"]] + 1)
                    and positions[ramp["generation"]] + len(steps) == len(seen) - 1
                    and frontier.fields.keys() == b25_data[0]["candidate"]["layout"].keys()
                    and len(frontier.fields) == final_receipt["native_field_count"],
                    "The claimed own FINAL does not reproduce the accepted B25 causal suffix")
            expected = (final_receipt["generation"], final_receipt["manifest_sha256"],
                        final_receipt["reached_s"], final_receipt["event_cursor"])
            native_requested = final_receipt["requested_s"]
            reason = final_receipt["reason"]
            reached = "FINAL_2025" if frontier.clock_s == FINAL_S and reason is None else "B25_TAIL"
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
                b25_ramp=b25_recipe or None,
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
        accepted_transfers=sum(row["transition"] == "TRANSFER" for row in field["epochs"]),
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
    rows = {row["generation"]: row for row in field["epochs"]}
    for key, event in (("b24_ramp", "birth_generation"), ("b25_ramp", "event_generation")):
        ramp = product.get(key)
        if ramp is None:
            continue
        birth_row = rows[ramp[event]]
        final_row = rows[ramp["ramp_final_generation"]]
        delta = np.asarray(final_row["physical_change_from_origin_m"]) - birth_row["physical_change_from_origin_m"]
        payload[key] = dict(**ramp, zero_time_max_abs_vertical_jump_m=
                            float(np.max(np.abs(birth_row["instantaneous_event_jump_m"]))),
                            physical_vertical_increment_max_m=float(np.max(delta)),
                            physical_vertical_increment_mean_m=float(np.mean(delta)))
        if "transfer_generation" in ramp:
            transfer_row = rows[ramp["transfer_generation"]]
            payload[key]["same_time_max_abs_vertical_transfer_m"] = float(
                np.max(np.abs(transfer_row["numerical_transfer_offset_m"])))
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
    cli.add_argument("--pre-b25", type=Path, help="Own admitted B25 PRE tail receipt")
    cli.add_argument("--b25", type=Path, help="Qualified B25 union carrier and physical ramp evidence")
    cli.add_argument("--b25-disjoint", type=Path, help="Verified B25 disjointness of exterior support")
    cli.add_argument("--b25-ramp-only", action="store_true", help="Read through the atomic B25 ramp endpoint")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--horizon", type=int, required=True, help="Requested exact model clock in seconds")
    cli.add_argument("--plot", action="store_true")
    cli.add_argument("--parquet", action="store_true")
    comparison_input = cli.add_mutually_exclusive_group()
    comparison_input.add_argument("--reference", type=Path, help="Compare identical scenarios on exact shared epochs")
    comparison_input.add_argument("--scenario-reference", type=Path, help="Contrast different B24 fill fractions")
    args = cli.parse_args()
    if any((args.pre_b25, args.b25_disjoint, args.b25_ramp_only)) and not args.b25:
        cli.error("--pre-b25, --b25-disjoint and --b25-ramp-only require --b25")
    product = observe(args.p09, args.p10, args.p11, args.horizon, pre_b24=args.pre_b24, b24=args.b24,
                      pre_b25=args.pre_b25, b25=args.b25, b25_disjoint=args.b25_disjoint,
                      b25_ramp_only=args.b25_ramp_only)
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
