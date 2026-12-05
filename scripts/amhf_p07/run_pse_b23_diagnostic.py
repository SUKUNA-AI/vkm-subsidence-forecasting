"""Exercise untrained structured PSE at the pinned B23 current native parents."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy import sparse
import torch


def build_scope(matrix, fingerprint, graph_record, packet, p, free_rows, contact_rows, rate):
    from port_alignment import kernel_graph
    from vkm_world.representations.world0.p03_neural import SparseOperatorGraph
    from vkm_world.representations.world0.pse_decoder import PhysicalDecoder
    from vkm_world.representations.world0.pse_features import PORT_UNITS, FiberLayout, FieldSpec, SignedValues
    from vkm_world.representations.world0.structured_pse import PhysicalGraphBinding, PhysicsStructuredEncoder

    raw_graph = kernel_graph(p, graph_record, free_rows, matrix, contact_rows).graph
    blocks = graph_record["graphs"]["blocks"]
    keys = tuple(f"b23:wedge-{entry['prism_0']}" for entry in blocks)
    if keys != tuple(row.kernel_id for row in packet.ports.incidences):
        raise ValueError("Current D05 graph and signed packet use different owner addresses")
    if any(row.boundary.value != "OPAQUE" for row in packet.ports.incidences):
        raise ValueError("This branch expects the declared B23 opaque-side scope")
    original_rows = np.concatenate([entry["interior_free"] for entry in blocks])
    d_ptr = np.r_[0, np.cumsum([len(entry["interior_free"]) for entry in blocks])]
    m_widths = [len(entry["interior_free"]) if entry["has_hereditary_storage"] else 0 for entry in blocks]
    m_ptr = np.r_[0, np.cumsum(m_widths)]
    m_rows = np.repeat(np.asarray(m_widths) > 0, np.diff(d_ptr))
    layout = FiberLayout(keys, d_ptr, m_ptr)
    lift = sparse.csr_matrix((np.ones(len(original_rows)), (original_rows, np.arange(len(original_rows)))),
                             shape=(matrix.shape[0], len(original_rows)))
    # Two predeclared retained port directions test the bypass in original
    # coordinates. This is a scoped numerical diagnostic, without an E03 basis.
    selector = packet.ports.trace
    if np.any(np.diff(selector.indptr) != 1) or np.any(selector.data <= 0.):
        raise ValueError("B23 protected directions require the known positive scaled native selectors")
    selected = np.unique(selector.indices)[[0, -1]]
    protected = sparse.csr_matrix((np.ones(2), (selected, [0, 1])), shape=(matrix.shape[0], 2))
    decoder = PhysicalDecoder(matrix, fingerprint, layout, lift, protected)
    typed = {("shared_native_address" if name == "shared_physical_port" else name): value
             for name, value in raw_graph.edge_kinds.items()}
    graph = SparseOperatorGraph(raw_graph.system, raw_graph.positions, native_dofs=raw_graph.native_dofs,
                                coarse_levels=2, row_masks=raw_graph.row_masks,
                                edge_kinds=typed, message_support=raw_graph.message_support)
    # Output and input scales are fixed in the run contract. The diagonal
    # coefficient defines an operator-only native effort scale before any RHS.
    bound = PhysicalGraphBinding(
        graph, decoder, packet.ports, effort_scale=1e-4 * np.sqrt(matrix.diagonal()[original_rows]),
        coefficient_scale=np.full(len(original_rows), 1e-6),
    )
    port_scales = dict(displacement=1., increment=1e-4, velocity=1e-9, effort=1e6,
                      memory_trace=1., strain=0.01, stress=1e6)
    mats = sorted({entry["material_card_index_0"] for entry in blocks})
    specs = tuple(FieldSpec(name, "port", "port", unit, port_scales[name]) for name, unit in PORT_UNITS.items()) + (
        FieldSpec("local_U", "mechanical", "kinematic", "m", 1.),
        FieldSpec("local_Q", "memory", "hereditary", "m", 1.),
        FieldSpec("maxwell_rate", "kernel", "hereditary", "1/s", 1e-10),
        FieldSpec("local_storage", "kernel", "energy", "J", 1e5),
        FieldSpec("local_goal", "mechanical", "goal", "1", 1.),
    ) + tuple(FieldSpec(f"material_{mat}", "kernel", "operator", "1", 1.) for mat in mats)
    rate_valid = np.asarray(m_widths) > 0
    mats_per_block = np.asarray([entry["material_card_index_0"] for entry in blocks])

    raw_local = free_rows[original_rows]

    def fields(context, _u, _q):
        values = {
            "local_U": SignedValues(context.parent_fields["U"][raw_local], np.ones(original_rows.size, dtype=bool)),
            "local_Q": SignedValues(context.parent_fields["Q"][raw_local[m_rows]], np.ones(m_ptr[-1], dtype=bool)),
            "maxwell_rate": SignedValues(np.full(len(keys), rate), rate_valid),
            "local_storage": SignedValues.unknown(len(keys)),
            "local_goal": SignedValues.unknown(len(original_rows)),
        }
        values.update({f"material_{mat}": SignedValues(mats_per_block == mat, np.ones(len(keys), dtype=bool))
                       for mat in mats})
        return values

    model = PhysicsStructuredEncoder(specs, row_mask_names=tuple(graph.row_masks), edge_kind_names=tuple(graph.edge_kinds),
                                     coarse_levels=2, width=8, processor_size=1).eval()
    scope = dict(
        physical_kernels=len(keys), original_coordinate_count=matrix.shape[0], represented_local_dof=int(d_ptr[-1]),
        scoped_local_memory_components=int(m_ptr[-1]), opaque_exterior_dof=int(matrix.shape[0] - d_ptr[-1]),
        physical_port_incidences=len(packet.ports.incidences), physical_port_rows=int(packet.offsets[-1]),
        protected_port_directions=len(selected),
        graph_levels=[len(keys), *(level.system.shape[0] for level in graph.levels)],
        edge_types={name: support.nnz for name, support in typed.items()},
        qualified_tied_contact_messages=0, global_action="NO_NATIVE_E03_E04_GLOBAL_BASIS_IN_THIS_DIAGNOSTIC",
        raw_port_memory="current parent full raw Q restricted through actual incidence addresses",
        scale_scope="fixed physical channel scales and original-operator effort congruence before RHS",
    )
    return bound, model, specs, fields, scope


def graph_action(model, binding, features_at, exact, original_packet, events, mode, global_action=None):
    from vkm_world.representations.world0.pse_context import audit_original_correction
    from vkm_world.representations.world0.event_state_io import array_digest

    def solve(rhs, context):
        entry = dict(context=context.provenance(), correction_operator=mode)
        events.append(entry)

        def raw(residual):
            now = features_at(context)
            for name in ("displacement", "memory_trace"):
                new = now.packet.fields[name].values
                old = original_packet.fields[name].values
                entry[f"{name}_sha256"] = array_digest(new)
                entry[f"{name}_changes_from_origin_max_abs"] = float(np.max(np.abs(new - old)))
            entry["feature_widths"] = dict(physical_port=now.p_i.tolist(), d=now.layout.d_i.tolist(),
                                           m=now.layout.m_i.tolist())
            entry["available_counts"] = {name: int(row.source.valid.sum()) for name, row in now.rows.items()}
            if context.phase in {"FULL", "HALF1"} and any(
                entry[f"{field}_changes_from_origin_max_abs"] > 1e-13 for field in ("displacement", "memory_trace")
            ):
                raise ValueError("Initial substep context does not match the B23 signed source packet")
            raw_value = model.propose(binding, now, residual, operator_sha256=context.operator_sha256,
                                      global_action=global_action)
            if global_action is not None:
                original_A = binding.decoder.matrix
                entry["whole_global_seed_relative_residual"] = float(
                    np.linalg.norm(residual - original_A @ raw_value.global_seed) /
                    max(1., np.linalg.norm(residual))
                )
            return raw_value

        result = audit_original_correction(binding.decoder, rhs, raw, exact)
        entry.update(route=result.route, raw_relative_residual=result.raw_relative_residual,
                     corrected_relative_residual=result.corrected_relative_residual,
                     mechanical_relative_residual=result.final_relative_residual,
                     alpha=result.alpha, reason=result.reason,
                     protected_defect=result.raw.protected_defect if result.raw is not None else None)
        if result.route == "EXACT_FALLBACK":
            # The existing hook owns the authoritative fallback. Do not have a
            # rejected proposal recorded there as a successful candidate.
            raise ValueError("Raw structured proposal rejected; original authority retained")
        return result.value

    return solve


def bound_global_action(adopted, matrix, operator, recipe, dt, config):
    from vkm_world.representations.world0.global_mechanics import GlobalAction
    from vkm_world.representations.world0.solver_capability import Capability, matrix_fingerprint

    def pinned(ref):
        return adopted.pin(ref["path"], ref["sha256"])

    manifest_ref, program_ref = pinned(config["manifest"]), pinned(config["program"])
    manifest, program = adopted.read(manifest_ref), adopted.read(program_ref)
    if (manifest["status"] != "BASIS_NUMERICALLY_QUALIFIED"
            or manifest["operator"] != program["operator"] or manifest["operator"] != f"B23_D01_DT_{dt}"
            or manifest["matrix_sha256"] != operator or manifest["recipe_sha256"] != recipe
            or manifest["shape"] != list(matrix.shape) or manifest["factor_action_defect"] > 1e-10):
        raise ValueError("E03 Galerkin basis does not bind this exact B23 tangent")
    bank = adopted.read(pinned(program["pack"]))
    source, = [row for row in bank["operators"] if row["id"] == manifest["operator"]]
    if source["exact_matrix"]["matrix_digest"] != operator:
        raise ValueError("E03 SPD factor source differs from the original operator")
    factor_ref = pinned(source["original_factor"])
    basis_ref = adopted.pin(manifest["basis"], manifest["basis_sha256"])
    with np.load(basis_ref["path"], allow_pickle=False) as data:
        basis = data["global_protected_basis"]
    if basis.shape != (matrix.shape[0], manifest["rank"]):
        raise ValueError("E03 basis dimensions changed")
    work = float(abs(matrix).sum(axis=1).max())
    asymmetry = float(abs(matrix - matrix.T).sum(axis=1).max() / work)
    if not np.isfinite(asymmetry) or asymmetry > 32. * np.finfo(float).eps:
        raise ValueError("Original operator symmetry exceeds the native factor qualification")
    capability = Capability(matrix_fingerprint(matrix), "SPD", "PCG",
                            "Pinned E03 original Cholesky and factor-action witness", None,
                            symmetric_part_defect=asymmetry)
    action = GlobalAction(matrix, capability, basis)
    if action.operator_sha256 != operator:
        raise ValueError("GlobalAction must use the exact original correction operator")
    return action, dict(basis=basis_ref, manifest=manifest_ref, program=program_ref, exact_factor=factor_ref,
                        rank=action.rank, gram_condition=action.gram_condition)


def run(args, program):
    started = perf_counter()
    p04 = args.public / "scripts" / "amhf_p04"
    p05 = args.public / "scripts" / "amhf_p05"
    sys.path[0:0] = [str(p04), str(p05)]
    from native_binding import DT_S, bind_origin, matrix_digest
    from native_hook import LinearCandidate, advance_bound, compare_states, PROTECTED_GOAL_TOLERANCE_M
    from vkm_world.representations.world0.physical_port_io import read_signed_packet

    args.output.mkdir(parents=True, exist_ok=False)
    destination = args.output / "D03_NATIVE_PSE_RECEIPT.json"
    receipt = dict(
        status="RUNNING", scope="B23_CURRENT_CONTEXT_UNTRAINED_PSE_DETACHED_DIAGNOSTIC",
        program=str(args.program), seeded_path="STOCHASTIC_UNTRAINED_FIXED_REPRODUCIBLE_WEIGHTS",
        optimizer_steps=0, events=[], graph_bindings={}, native_learned_admission=False,
        field_observations_opened=False, calendar_write=False, normalizing_heldout_data=False,
    )
    save_receipt(destination, receipt)
    try:
        adopted, bound, fields, origin_ref, _, origin = bind_origin(args)
        pinned = {key: adopted.pin(value["path"], value["sha256"]) for key, value in program["pins"].items()}
        b23 = adopted.read(pinned["D01"])
        graph = adopted.read(pinned["D05"])
        b = adopted.read(pinned["B01"])["records"]["b23"]
        packet = read_signed_packet(pinned["B23_PACKET"]["path"])
        adopted.require(b["packet"]["sha256"] == pinned["B23_PACKET"]["sha256"]
                        and b["map_id"] == packet.map_id and not b["training_eligible"], "B23 source scope differs")
        adopted.require(b23["origin"] == origin_ref and b23["dt_s"] == DT_S
                        and graph["native_operator"] == b23["outputs"]["A_NATIVE_CSR"], "Origin or graph identity changed")
        begin, end = origin["clock_s"], origin["clock_s"] + DT_S
        adopted.require(end < bound.window.finish_s, "Diagnostic step crossed the next physical event")
        receipt.update(pins=pinned, from_s=begin, to_s=end, origin=origin_ref)
        snapshot_before = bound.engine.fields_sha(fields)
        cal = adopted.pin(bound.store / "checkpoint.json")
        tally = dict(bound.tally)
        candidates = {}
        free = bound.model["free"]
        p = bound.model["P"]
        contact = bound.model["interface"]
        raw_port_rows = np.concatenate([row.native_rows for row in packet.ports.incidences])
        if (not np.array_equal(free[packet.ports.trace.indices], raw_port_rows)
                or not np.array_equal(fields["D"][raw_port_rows], packet.ports.trace.data)):
            raise ValueError("The B-layer scaled selector is incompatible with the current original coordinates")

        def exact_memory_trace(context, _q):
            return context.parent_fields["Q"][raw_port_rows]

        torch.manual_seed(program["seed"])
        from vkm_world.representations.world0.pse_context import CausalFeatureBinding

        case_models = {}
        globals_by_dt = program.get("e03_globals", {})
        if globals_by_dt and set(globals_by_dt) != {str(DT_S), str(DT_S // 2)}:
            raise ValueError("A matched E-bound diagnostic requires both exact B23 tangent actions")
        for dt, operand in ((DT_S, "A_NATIVE_CSR"), (DT_S // 2, "A_HALF_NATIVE_CSR")):
            mark = perf_counter()
            factor = bound.factor(dt)
            original = factor["A"]
            fingerprint = matrix_digest(original)
            adopted.require(fingerprint == b23["outputs"][operand]["matrix_digest"], "Original tangent changed")
            graph_binding, loaded, specs, local_fields, scope = build_scope(
                original, fingerprint, graph, packet, p, free, contact, b23["rate_per_s"],
            )
            # The full and half tangents use the same fixed diagnostic weights.
            if case_models:
                equivalent = case_models[DT_S]
                loaded.load_state_dict(equivalent.state_dict(), strict=True)
            case_models[dt] = loaded
            current = CausalFeatureBinding(graph_binding, specs, free, recipe_sha256=bound.recipe_sha256,
                                           dt_s=dt, local_fields=local_fields, port_memory=exact_memory_trace)
            global_action = None
            if globals_by_dt:
                global_action, global_proof = bound_global_action(adopted, original, fingerprint, bound.recipe_sha256,
                                                                  dt, globals_by_dt[str(dt)])
                scope["global_action"] = global_proof
            scope.update(operator_sha256=fingerprint, setup_s=perf_counter() - mark)
            receipt["graph_bindings"][str(dt)] = scope
            candidates[dt] = LinearCandidate(
                "UNTRAINED_PSE_ORIGINAL_CORRECTOR_DIAGNOSTIC", fingerprint,
                context_action=graph_action(loaded, graph_binding, current, factor["solve"], packet,
                                            receipt["events"], operand, global_action),
            )
        reference, original_step, _ = advance_bound(adopted, bound, fields, begin, end,
                                                     args.output / "original", {})
        bound.tally = dict(tally)

        def accept(result, step):
            checks = compare_states(bound.model, reference, result)
            return (step["status"] == "PASS"
                    and max(checks["protected_goals_abs_m"]) <= PROTECTED_GOAL_TOLERANCE_M)

        value, step, hook = advance_bound(adopted, bound, fields, begin, end, args.output / "structured_trial",
                                          candidates, accept=accept)
        phases = [item["context"]["phase"] for item in receipt["events"]]
        if phases != ["FULL", "HALF1", "HALF2"]:
            raise ValueError("Structured diagnostic did not consume all three native substep contexts")
        second, third = receipt["events"][1:]
        advanced_memory = (second["context"]["parent_sha256"] != third["context"]["parent_sha256"]
                           and second["memory_trace_sha256"] != third["memory_trace_sha256"])
        if not advanced_memory:
            raise ValueError("HALF2 did not consume the current hereditary trace")
        adopted.require(snapshot_before == bound.engine.fields_sha(fields) and cal == adopted.pin(bound.store / "checkpoint.json"),
                        "Canonical inputs were changed by the diagnostic")
        receipt.update(
            status="SCOPED_PASS", physical_trial_step_status=step["status"],
            original_trial_step_status=original_step["status"], current_HALF2_memory_used=advanced_memory,
            guarded_original_hook=hook, final_state_comparison=compare_states(bound.model, reference, value),
            calendar_unchanged=True, original_state_unchanged=True, elapsed_s=perf_counter() - started,
        )
    except Exception as error:
        receipt.update(status="FAILED", error=f"{type(error).__name__}: {error}",
                       elapsed_s=perf_counter() - started)
        raise
    finally:
        save_receipt(destination, receipt)


def save_receipt(path, body):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(body, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("public", "p03", "history", "output", "program"):
        parser.add_argument("--" + path, type=Path, required=True)
    parser.add_argument("--program-sha", required=True)
    parser.add_argument("--max-wall-s", type=float, default=300.0)
    args = parser.parse_args(argv)
    if not 0. < args.max_wall_s <= 300.:
        parser.error("A single bounded 300-second CPU trial is permitted")
    payload = args.program.read_bytes()
    if hashlib.sha256(payload).hexdigest() != args.program_sha:
        raise ValueError("Diagnostic execution program changed")
    program = json.loads(payload)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    run(args, program)


if __name__ == "__main__":
    main()
