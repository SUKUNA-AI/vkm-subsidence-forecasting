"""Reproduce the geometry-only surface readback of the accepted P09 trajectory."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from vkm_world.representations.world0.event_state_io import array_digest, load_native_fields
from vkm_world.representations.world0.forecast_surface import SurfaceSupport, observe_accepted, surface_series


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, description):
    if not condition:
        raise ValueError(description)


def checked(pin):
    path = Path(pin["path"])
    require(path.stat().st_size == pin["bytes"] and digest(path) == pin["sha256"],
            f"Archived dependency changed: {path.name}")
    return path


def load_record(record, parent, *, field="U"):
    path = checked(record["payload"])
    manifest_path = path.with_name("MANIFEST.json")
    manifest = read(manifest_path)
    require(digest(manifest_path) == record["manifest_sha256"]
            and path.parent.name == record["generation"] == manifest["generation"]
            and manifest.get("schema") == "vkm.detached-checkpoint-generation/1"
            and manifest["kind"] == "native" and manifest["accepted"] is True
            and manifest["parent"] == parent and manifest["files"] == {"state.npz": record["payload"]["sha256"]},
            "The committed native generation did not match its accepted parent")
    fields = load_native_fields(path, layout=record["layout"], clock_s=record["clock_s"],
                                identity=record["identity"], scope=record["scope"])
    require({name: array_digest(value) for name, value in fields.items()} == record["fields"],
            "Any changed native array invalidates the accepted endpoint")
    return fields[field]


def cloned_origin(path, source):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data["metadata_json"].item())
    require(meta["field_sha256"] == source["fields"] and meta["clock_s"] == source["clock_s"]
            and meta["scope"] == source["scope"], "Forecast origin clone differs from the qualified source")
    return dict(source, identity=meta["identity"], generation=path.parent.name,
                manifest_sha256=digest(path.with_name("MANIFEST.json")),
                payload=dict(path=str(path), sha256=digest(path), bytes=path.stat().st_size))


def build_supports(geometry_pin, station_pin, trace_pin, raw_size):
    with (np.load(checked(geometry_pin), allow_pickle=False) as geometry,
          np.load(checked(station_pin), allow_pickle=False) as stations,
          np.load(checked(trace_pin), allow_pickle=False) as trace):
        xy, elements = geometry["xy"], geometry["triangles"]
        frame_id = geometry["frame_id"].item()
        original_nodes, new_nodes = trace["old_raw_dof"], trace["new_vertical_raw_dof"]
        parent_ids = trace["plan_triangles_0"]
        owner_vertices = elements[parent_ids]
        xyz = np.column_stack((xy, geometry["z"][:, geometry["horizon_names"].tolist().index("SURFACE")]))
        centres = trace["independent_surface_nodes_xyz_m"]
        require(trace["physical_sign_up"].item() == 1
                and np.array_equal(xyz[owner_vertices], trace["old_surface_triangle_xyz_m"])
                and np.array_equal(xyz[owner_vertices].mean(axis=1), centres)
                and np.array_equal(stations["raw_vertical_dofs"], original_nodes)
                and np.array_equal(stations["shape_weights"], trace["old_W"]),
                "The P09 station and seven-node enrichment must use the exact C1 trace")
        n_original, n_new = len(original_nodes), len(new_nodes)
        require(len(np.unique(np.r_[original_nodes, new_nodes])) == n_original + n_new,
                "Surface raw DOFs overlap")
        vertices = np.arange(n_original + n_new)
        centres_rows = vertices[n_original:]
        # The source patch uses points [3,4,5] for the original top face and point 6 for its hat.
        refined = np.column_stack((owner_vertices, centres_rows))[:, trace["top_child_faces"] - 3]
        triangles = np.vstack((np.delete(elements, parent_ids, axis=0), refined.reshape(-1, 3)))
        direction = np.zeros(raw_size)
        direction[original_nodes] = 1.
        operator = sparse.csr_matrix(
            (np.r_[np.ones(n_original + n_new), np.full(3 * n_new, 1 / 3)],
             (np.r_[vertices, np.repeat(centres_rows, 3)],
              np.r_[original_nodes, new_nodes, original_nodes[owner_vertices].ravel()])),
            shape=(len(vertices), raw_size))
        station_rows, native_indices = np.nonzero(np.column_stack((trace["old_W"], trace["hat_W"])))
        station_weights = np.column_stack((trace["old_W"], trace["hat_W"]))[station_rows, native_indices]
        station_op = sparse.csr_matrix(
            (station_weights, (station_rows, np.r_[original_nodes, new_nodes][native_indices])),
            shape=(len(stations["station_ids"]), raw_size))
        surface = SurfaceSupport(
            tuple([f"C1:{i}" for i in range(n_original)] + [f"P09:face:{i}" for i in parent_ids]),
            np.vstack((xy, centres[:, :2])), frame_id, "UNKNOWN", operator,
            triangles=triangles, constant_mode=direction)
        profile = SurfaceSupport(tuple(stations["station_ids"].tolist()), trace["station_xy_m"],
                                 frame_id, "UNKNOWN", station_op, constant_mode=direction)
        return surface, profile, geometry["geometry_id"].item(), geometry["vertical_frame"].item()


def reproduce(p09, kr2_forecast=None):
    ordinary = read(p09 / "forecast_01/RESUME_00.json")
    tail = read(p09 / "x15_time_01/RESUME.json")
    require(ordinary["no_field_controls_opened"] is True and ordinary["archived_future_state_opened"] is False
            and tail["original_physical_acceptance_unchanged"] is True,
            "Only the published unscored P09 run and original-guard X15 continuation may be read")
    forecast = read(checked(ordinary["program"]))
    initial = read(checked(forecast["pins"]["initial_program"]))
    qualification = read(checked(forecast["pins"]["qualification"]))
    qualified = read(checked(ordinary["parent_qualifying_origin"]))
    require(qualification["origin_generation"] == qualified and qualification["original_guard_status"] == "PASS",
            "Missing qualifying physical origin")
    locator = read(p09 / "LOCATOR_PROGRAM.json")["pins"]
    supports = build_supports(locator["surface"], locator["observation_support"],
                              initial["pins"]["trace"], qualified["layout"]["U"][0])
    reading = [[], []]
    genealogy = []

    def append(record, native_parent, transition, reporting_parent=None, *, raw=None,
               selected_supports=None, representation="P09_C1_FIVE_WEDGE_ENRICHMENT", budget=None):
        if raw is None:
            raw = load_record(record, native_parent)
        for epochs, support in zip(reading, selected_supports or supports[:2], strict=True):
            epochs.append(observe_accepted(
                support, raw, trajectory_id="P09_B23_DETACHED_LOCAL_REFINEMENT",
                representation_id=representation,
                generation=record["generation"], parent_generation=reporting_parent or native_parent,
                clock_s=record["clock_s"], transition=transition, accepted=True))
        genealogy.append({k: record[k] for k in ("generation", "manifest_sha256", "clock_s", "identity")}
                         | {"native_parent": native_parent, "reporting_parent": reporting_parent or native_parent,
                            "state_sha256": record["payload"]["sha256"],
                            "budget_m": dict(budget) if budget is not None else None})

    first = read(checked(ordinary["steps"][0]))
    genesis = cloned_origin(p09 / "forecast_01/generations" / first["parent_generation"] / "state.npz", qualified)
    append(genesis, None, "ORIGIN")
    previous = genesis
    for step in ordinary["steps"]:
        pair = read(checked(step))
        last = pair["endpoint"]
        require(pair["status"] == "PASS" and pair["parent_generation"] == previous["generation"]
                and pair["start_s"] == previous["clock_s"] and pair["end_s"] == last["clock_s"],
                "Forecast series includes a non-admitted or non-causal P09 pair")
        append(last, previous["generation"], "INTERVAL", budget=pair["tally_m"])
        previous = last
    alias = tail["cloned_genesis"]
    require(previous == tail["original_frontier"] == ordinary["endpoint"]
            and alias["clock_s"] == previous["clock_s"] and alias["scope"] == previous["scope"]
            and alias["fields"] == previous["fields"] and alias["layout"] == previous["layout"],
            "X15 clone does not preserve the complete accepted physical state")
    append(alias, None, "TRANSFER", reporting_parent=previous["generation"])
    previous = alias
    for pair in tail["accepted_pairs"]:
        last = pair["endpoint"]
        require(pair["original_gate"] == "PASS" and pair["parent_generation"] == previous["generation"]
                and pair["from_s"] == previous["clock_s"] and pair["to_s"] == last["clock_s"],
                "Forecast series includes a non-admitted or non-causal X15 pair")
        append(last, previous["generation"], "INTERVAL", budget=pair["tally_m"])
        previous = last
    require(previous == tail["own_last_accepted"] and previous["clock_s"] == tail["native_epoch_end"],
            "X15 frontier differs from the final admitted state")
    horizon = genesis["clock_s"] + (forecast["last_year"] - 2004) * 31_557_600
    refused = tail["refused_original_guard"]
    require(refused["status"] == "HOLD" and refused["clock_s"] == previous["clock_s"] < horizon,
            "Expected the original-guard refused continuation")
    reason = refused["reason"]
    extra_intervals = 0
    kr2_evidence = None
    if kr2_forecast is not None:
        from vkm_world.representations.world0.forecast_runtime import ForecastRuntime

        assembly_path = kr2_forecast / "ASSEMBLY.json"
        assembly = read(assembly_path)
        witness = assembly["physical_support"]
        width = assembly["raw_dof"]
        coarse_width = previous["layout"]["U"][0]
        with np.load(checked(locator["surface"]), allow_pickle=False) as g:
            idx = g["horizon_names"].tolist().index("SURFACE")
            top_z = float(np.min(g["z"][:, idx]))
        require(assembly["state"] == previous["payload"] and assembly["clock_s"] == previous["clock_s"]
                and assembly["no_added_c4_event"] is True and width == coarse_width + assembly["tail_dof"]
                and witness["new_edge_basis_has_compact_support"] is True
                and witness["overlap_with_existing_surface_wedge_tail_count"] == 0
                and witness["tet_patch_z_range_m"][1] < min(top_z, witness["five_wedge_z_range_m"][0]),
                "KrII enrichment needs a positive separation from every bound surface support")
        extended = build_supports(locator["surface"], locator["observation_support"],
                                  initial["pins"]["trace"], width)
        require(all(a.trace_digest == b.trace_digest and a.geometry_digest == b.geometry_digest
                    for a, b in zip(supports[:2], extended[:2], strict=True)),
                "KrII refinement changed a supported C1 or PL12 trace coefficient")
        runtime = ForecastRuntime(kr2_forecast / "accepted", trajectory_id="P10/P09-own-PL12-KrII-L1")
        generations = iter(runtime.accepted_states())
        alias = next(generations)
        require(alias.admission["transition"] == "ORIGIN" and alias.admission["source_sha256"] == previous["payload"]["sha256"]
                and alias.clock_s == previous["clock_s"] and alias.admission["fields"] == previous["fields"],
                "P10 runtime origin does not restore the full P09 frontier")
        # The identical runtime ORIGIN is represented as an alias in source provenance, not another sampled epoch.
        logical_parent = previous["generation"]
        kr2_evidence = dict(assembly_sha256=digest(assembly_path), aliased_origin=alias.generation,
                            c1_surface_min_z_m=top_z, local_support=witness)
        accepted_intervals = []
        frontier = alias
        for state in generations:
            transition = state.admission["transition"]
            require(state.event_cursor == alias.event_cursor and len(state.fields["U"]) == width
                    and transition == ("TRANSFER" if logical_parent == previous["generation"] else "INTERVAL"),
                    "D04 readback must stay on the admitted refined carrier with no calendar event")
            record = dict(generation=state.generation, manifest_sha256=state.manifest_sha256,
                          clock_s=state.clock_s, identity=state.admission["identity"],
                          payload=dict(sha256=digest(kr2_forecast / "accepted" / state.generation / "state.npz")))
            append(record, state.parent_generation, transition, reporting_parent=logical_parent, raw=state.fields["U"],
                   selected_supports=extended[:2], representation=state.identity.representation_sha256,
                   budget=state.budget)
            logical_parent = state.generation
            extra_intervals += int(transition == "INTERVAL")
            if transition == "INTERVAL":
                accepted_intervals.append(state.generation)
            frontier = state
        terminal = kr2_forecast / "D04_RESUME.json"
        reason = "D04 has no complete admitted terminal receipt"
        if terminal.is_file():
            disposition = read(terminal)
            require(checked(disposition["accepted_pointer"]) == kr2_forecast / "accepted/CURRENT.json"
                    and disposition["actual_clock_s"] == frontier.clock_s
                    and disposition["final_generation"] == frontier.generation
                    and disposition["final_manifest_sha256"] == frontier.manifest_sha256
                    and disposition["final_field_sha256"] == frontier.admission["fields"]
                    and disposition["calendar_written"] is False
                    and disposition["exact_original_strain_gate"] == .05
                    and [item["generation"] for item in disposition["accepted_steps"]] == accepted_intervals,
                    "D04 terminal specific to this generation chain is required")
            kr2_evidence["terminal_receipt"] = digest(terminal)
            kr2_evidence["terminal_status"] = disposition["status"]
            if frontier.clock_s == horizon:
                require(disposition["status"] == "PASS_2010_OWN_P09" and disposition["cold_reopen_all_116_fields"],
                        "The admitted 2010 endpoint must have a verified cold restart")
                reason = None
            else:
                reason = disposition["stop_reason"] or disposition["status"]
    surface, profile = (surface_series(epochs, requested_clock_s=horizon, stop_reason=reason)
                        for epochs in reading)
    epoch2007 = read(checked(ordinary["target_years"]["2007"]))
    row2007 = next(row for row in profile["epochs"] if row["generation"] == epoch2007["native"]["generation"])
    with np.load(checked(epoch2007["geometry_only_observable"]), allow_pickle=False) as reference:
        error = float(np.max(np.abs(row2007["relative_to_origin_m"] - reference["positive_down_increment_m"])))
    require(error < 1e-12, "Unscored model-only 2007 profile differs from independent archived projection")
    return dict(surface=surface, profile=profile, provenance=genealogy, c1=supports[2],
                displacement_gauge=supports[3], origin_source=qualified["payload"]["sha256"],
                profile_2007_archived_difference_m=error, refused=refused["actual_localized_native_point"],
                native_intervals=len(ordinary["steps"]) + len(tail["accepted_pairs"]) + extra_intervals,
                p10_kr2_intervals=extra_intervals, p10_kr2_binding=kr2_evidence,
                score_status="NOT_RUN", field_observations_opened=False)


def scenario_final(archive, p09):
    manifest = {entry["path"]: entry for entry in read(archive / "MANIFEST.json")["members"]}

    def published(name):
        relative = f"closure_01/{name}"
        record = manifest[relative]
        return checked(dict(path=str(archive / relative), bytes=record["size_bytes"], sha256=record["sha256"]))

    final = read(published("SCENARIO_FINAL.json"))
    proof = read(published("COLD_FORWARD_PROOF.json"))
    require(final["scenario_admission"] is True and final["physical_admission"] is False
            and final["strict_history_status"] == "PARK" and final["committed_ids_count"] == 279
            and final["status"] == "SCENARIO_FINAL_ACCEPTED" and final["scenario"] == "named_A"
            and proof["status"] == "PASS_SCOPED_COLD_FORWARD" and proof["physical_admission"] is False
            and proof["calendar_write"] is False and proof["from_s"] == final["clock_s"]
            and proof["warm_and_cold_successor_byte_equal"] is True
            and proof["scenario_final"]["sha256"] == manifest["closure_01/SCENARIO_FINAL.json"]["source_sha256"],
            "The named_A result requires its exact scoped owner admission and cold-tail receipt")

    def state(reference, hashes, clock):
        name = Path(reference["data"]["path"]).name
        path = published(name)
        require(reference["clock_s"] == clock and digest(path) == reference["data"]["sha256"],
                "H05 archive differs from the admitted native endpoint")
        fields = load_native_fields(path, layout=reference["layout"], clock_s=clock, identity=reference["identity"],
                                    scope=reference["scope"])
        require({name: array_digest(value) for name, value in fields.items()} == hashes,
                "H05 U/Q, contacts or a material field changed")
        return fields

    original = state(final["native"], final["native_field_sha256"], final["clock_s"])
    successor = state(proof["detached_successor"], proof["successor_field_sha256"], proof["through_s"])
    require(proof["cold_restored_field_sha256"] == final["native_field_sha256"]
            and np.array_equal(successor["D"], original["D"])
            and len(original) == len(successor) == proof["native_field_count"],
            "H05 controlled successor did not preserve the exact input scope and carrier")
    recipe = final["operator_recipe"]
    local = recipe["B24_interior_recipe"]["local_operator"]
    size = len(original["U"])
    base_width = local["old_raw_size"]
    require(local["preserved_P1"] is True and local["same_C1_and_old_principal_basis"] is True
            and recipe["accepted_B25_operator_recipe"]["B24_prefix_native_size"] == local["raw_size"]
            and recipe["carrier"]["final_raw_size"] == size,
            "No exact retained parent basis for the named_A C1 surface")
    forecast = read(p09 / "FORECAST_PROGRAM.json")
    original_b23 = read(checked(forecast["pins"]["origin_generation"]))
    prefix_d = load_record(original_b23, None, field="D")
    require(np.array_equal(original["D"][:base_width], prefix_d[:base_width]),
            "The inherited raw addresses have different physical scaling")
    locator = read(p09 / "LOCATOR_PROGRAM.json")["pins"]
    with (np.load(checked(locator["surface"]), allow_pickle=False) as g,
          np.load(checked(locator["observation_support"]), allow_pickle=False) as o):
        require(g["geometry_id"].item() == final["geometry"] and np.all(o["raw_vertical_dofs"] < base_width)
                and max(local["new_physical_parents"]) // len(g["triangles"])
                < g["horizon_names"].tolist().index("SURFACE") - 1
                and np.array_equal(original["D"][o["raw_vertical_dofs"]], o["physical_scale"]),
                "H05 local interior refinement must leave the bound outer C1 nodal trace intact")
        xy, triangles = g["xy"], g["triangles"]
        support = SurfaceSupport.from_raw_nodes(
            (f"C1:{i}" for i in range(len(xy))), xy, g["frame_id"].item(), "UNKNOWN",
            o["raw_vertical_dofs"], size, triangles=triangles)
        gauge = g["vertical_frame"].item()
    initial_id = final["native"]["data"]["sha256"]
    next_id = proof["detached_successor"]["data"]["sha256"]
    common = dict(trajectory_id="NAMED_A_H05", representation_id="NAMED_A_C1_B25_COMPOSED",
                  scope="OWNER_ACCEPTED_FIVE_TET_SCENARIO_ONLY", accepted=True)
    forecast_epochs = [
        observe_accepted(support, original["U"], generation=initial_id, parent_generation=None,
                         clock_s=final["clock_s"], transition="ORIGIN", **common),
        observe_accepted(support, successor["U"], generation=next_id, parent_generation=initial_id,
                         clock_s=proof["through_s"], transition="INTERVAL", **common),
    ]
    return dict(c1=final["geometry"], displacement_gauge=gauge, state_field_count=len(original),
                scenario_admission=final["scenario_admission"], status=final["status"], physical_admission=False,
                strict_history_status=final["strict_history_status"], source_receipt=proof["scenario_final"]["sha256"],
                recipe_sha256=final["operator_recipe_sha256"], protected_goal_delta_m=proof["goal_delta_m"],
                guarded_paired_goal_error_m=proof["paired_goal_error_m"],
                whole_nodal_trace=surface_series(forecast_epochs, requested_clock_s=proof["through_s"]),
                score_status="NOT_RUN", field_observations_opened=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Local P09 refine directory")
    parser.add_argument("output", type=Path, help="New private JSON output")
    parser.add_argument("--scenario-closure", type=Path, help="Read the separate published H05 scenario")
    parser.add_argument("--kr2-forecast", type=Path, help="Append an admitted P10 KrII continuation")
    args = parser.parse_args()
    if args.scenario_closure and args.kr2_forecast:
        parser.error("H05 and the P09 forecast are separate trajectories")
    result = (scenario_final(args.scenario_closure, args.archive) if args.scenario_closure
              else reproduce(args.archive, args.kr2_forecast))
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, allow_nan=False, ensure_ascii=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
