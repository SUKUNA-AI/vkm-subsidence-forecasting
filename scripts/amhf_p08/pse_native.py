"""Read-only B23 full/half forwards through the unified P08 schema and exact original hook."""

import argparse
from dataclasses import asdict
from hashlib import file_digest
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy import sparse
import torch


def sha(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def put(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def build_scope(original, digest, declaration, packet, bound, d_raw, rate, model, *, capability=None,
                full_domain_geometry=None):
    from port_alignment import kernel_graph
    from vkm_world.representations.world0.p03_neural import SparseOperatorGraph
    from vkm_world.representations.world0.pse_block import PackedBlockMechanics
    from vkm_world.representations.world0.pse_decoder import PhysicalDecoder
    from vkm_world.representations.world0.pse_features import FiberLayout, SignedValues
    from vkm_world.representations.world0.structured_pse import PhysicalGraphBinding, ResidentPSECarrier

    blocks = declaration["graphs"]["blocks"]
    keys = tuple(f"b23:wedge-{entry['prism_0']}" for entry in blocks)
    if keys != tuple(row.kernel_id for row in packet.ports.incidences):
        raise ValueError("Native port incidences differ from immutable graph ownership")
    if any(row.boundary.value != "OPAQUE" for row in packet.ports.incidences):
        raise ValueError("Use only the B23-qualified opaque address semantics")
    free = bound.model["free"]
    if getattr(model, "full_domain", False):
        if full_domain_geometry is None:
            raise ValueError("Full-domain inference needs its pinned carrier geometry")
        from vkm_world.representations.world0.pse_full_domain import build_full_domain

        selected = np.unique(packet.ports.trace.indices)[[0, -1]]
        # Preserve the exact directions qualified by the original port adapter.
        # Surface and convergence goals remain in the original numerical tests.
        protected = sparse.csr_matrix((np.ones(len(selected)), (selected, np.arange(len(selected)))),
                                      shape=(len(free), len(selected)))
        case = build_full_domain(original, free, protected=protected, coordinate_scale=d_raw[free],
                                 xyz=full_domain_geometry, levels=model.signature["levels"],
                                 carrier_id="B23:full-native-constrained")
        carrier = case.resident(model, device=next(model.parameters()).device, capability=capability)
        if carrier.binding.decoder.operator_sha256 != digest:
            raise ValueError("The full-domain decoder bound a different B23 operator")

        def frame(ctx):
            if ctx.operator_sha256 != digest or ctx.recipe_sha256 != bound.recipe_sha256:
                raise ValueError("Full-domain feature context differs from the native substep")
            parent = ctx.parent_fields
            if not np.array_equal(parent["D"], d_raw):
                raise ValueError("A change of the active D map requires a new carrier")
            return case.frame(parent["U"][free], parent["Q"][free], dt_s=ctx.dt_s)

        return carrier, frame, dict(owned_local_dofs=len(free), original_dofs=len(free),
            scope="FULL_CONSTRAINED_OPERATOR", protected_rank=protected.shape[1],
            legacy_port_binding_retained=True, full_domain_port_scope="OPAQUE_NATIVE_COORDINATE_TRACES")

    graph_data = kernel_graph(bound.model["P"], declaration, free, original, bound.model["interface"]).graph
    rows = np.concatenate([entry["interior_free"] for entry in blocks])
    raw_rows = free[rows]
    widths = np.array([len(entry["interior_free"]) for entry in blocks])
    history = np.array([entry["has_hereditary_storage"] for entry in blocks], dtype=bool)
    local_memory = np.repeat(history, widths)
    layout = FiberLayout(keys, np.r_[0, np.cumsum(widths)], np.r_[0, np.cumsum(widths * history)])
    if not np.isfinite(d_raw[raw_rows]).all() or np.any(d_raw[raw_rows] <= 0.) or len(np.unique(rows)) != len(rows):
        raise ValueError("Owned B23 coordinates require unique rows and the exact physical D map")
    lift = sparse.csr_matrix((1. / d_raw[raw_rows], (rows, np.arange(len(rows)))),
                              shape=(original.shape[0], len(rows)))
    selected = np.unique(packet.ports.trace.indices)[[0, -1]]
    protected = sparse.csr_matrix((np.ones(2), (selected, [0, 1])), shape=(original.shape[0], 2))
    decoder = PhysicalDecoder(original, digest, layout, lift, protected)
    mechanics = PackedBlockMechanics(decoder)

    legacy = graph_data.edge_kinds
    coordinate = mechanics.matrix.tocoo()
    row_nodes, col_nodes = mechanics.owner[coordinate.row], mechanics.owner[coordinate.col]
    block_links = sparse.csr_matrix((np.ones(coordinate.nnz, dtype=bool), (row_nodes, col_nodes)),
                                    shape=graph_data.system.shape)
    induced = block_links.maximum(legacy["operator_induced"])
    kinds = dict(contact_trace=legacy["contact_trace"], operator_induced=induced,
                 shared_native_address=legacy["shared_physical_port"],
                 shared_physical_port=sparse.csr_matrix(graph_data.system.shape, dtype=bool))
    graph = SparseOperatorGraph(graph_data.system, graph_data.positions, native_dofs=graph_data.native_dofs,
                                coarse_levels=model.signature["levels"], row_masks=dict(has_history=history,
                                owned_mechanics=widths > 0), edge_kinds=kinds,
                                message_support=induced.maximum(legacy["shared_physical_port"]))
    binding = PhysicalGraphBinding(graph, decoder, packet.ports, effort_scale=np.sqrt(mechanics.diagonal),
                                   coefficient_scale=np.full(len(rows), model.schema.coordinate_scale_m))
    carrier = ResidentPSECarrier(model.schema, binding, mechanics, device=next(model.parameters()).device,
                                 capability=capability)
    count = len(keys)
    unmeasured = SignedValues.unknown(count)

    def frame(ctx):
        if ctx.operator_sha256 != digest or ctx.recipe_sha256 != bound.recipe_sha256:
            raise ValueError("Unified feature packet cannot use stale B23 operator or parent recipe")
        parent = ctx.parent_fields
        if not np.array_equal(parent["D"], d_raw):
            raise ValueError("Current B23 D scaling changed without a new carrier")
        physical_u = parent["U"][raw_rows]
        physical_q = parent["Q"][raw_rows[local_memory]]
        fields = dict(local_U=SignedValues(physical_u, np.ones(len(physical_u), dtype=bool)),
                      local_Q=SignedValues(physical_q, np.ones(len(physical_q), dtype=bool)),
                      shear_modulus=unmeasured, plastic_strain=unmeasured, damage=unmeasured,
                      maxwell_rate=SignedValues(np.full(count, rate), history))
        from vkm_world.representations.world0.physical_ports import PortField

        raw_ports = free[packet.ports.trace.indices]
        trace = packet.ports.sample(ctx.scaled_uq(free)[0], dt_s=ctx.dt_s,
                                   fields={"memory_trace": PortField.available(parent["Q"][raw_ports], "m")})
        return model.schema.frame(layout, trace, fields)

    report = dict(owned_kernels=count, owned_local_dofs=len(rows), original_dofs=original.shape[0],
                  opaque_dofs=original.shape[0] - len(rows), block_nnz=mechanics.matrix.nnz,
                  block_links=int(block_links.nnz), prior_rank_one_links=int(legacy["operator_induced"].nnz),
                  port_incidences=len(packet.ports.incidences), actual_trace_rows=packet.ports.trace.shape[0],
                  learned_schema_masks=list(graph.row_masks), typed_edges={k: v.nnz for k, v in kinds.items()},
                  physical_D_mapping="d_phys[raw owned rows] = D_raw * d_original; V = D_raw^-1 selector",
                  W_mapping="not used in model lift; protected and raw checks on original A")
    return carrier, frame, report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("public", "p03", "history", "output", "program", "checkpoint"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--program-sha", required=True)
    parser.add_argument("--checkpoint-sha", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--max-wall-s", type=int, default=340)
    parser.add_argument("--admit-frozen-candidate", action="store_true")
    args = parser.parse_args(argv)
    if sha(args.program) != args.program_sha or sha(args.checkpoint) != args.checkpoint_sha:
        parser.error("The checkpoint or native source program changed")
    program = json.loads(args.program.read_bytes())
    sys.path[0:0] = [str(args.public / "scripts" / directory) for directory in ("amhf_p04", "amhf_p05", "amhf_p07")]
    from native_binding import DT_S, bind_origin, matrix_digest
    from native_hook import LinearCandidate, PROTECTED_GOAL_TOLERANCE_M, advance_bound, compare_states
    from run_pse_b23_diagnostic import bound_global_action
    from vkm_world.representations.world0.event_state_io import array_digest
    from vkm_world.representations.world0.correction_contract import guarded_correction
    from vkm_world.representations.world0.physical_port_io import read_signed_packet
    from vkm_world.representations.world0.pse_schema import load_schema_checkpoint
    from vkm_world.representations.world0.structured_pse import UnifiedPhysicsPSE

    started = perf_counter()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model = UnifiedPhysicsPSE().to(args.device).eval()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    load_schema_checkpoint(model, checkpoint)
    if args.admit_frozen_candidate and not checkpoint.get("epoch", 0) > 0:
        raise ValueError("An initialized diagnostic model cannot be used for native admission")
    args.output.mkdir(parents=True, exist_ok=False)
    receipt = dict(status="RUNNING", scope="READ_ONLY_CURRENT_PARENT_B23_SAME_ARTIFACT_FORWARD",
                   actual_device=args.device, signature=model.signature, checkpoint_sha256=args.checkpoint_sha,
                   checkpoint_lineage=checkpoint["lineage"], state_advanced_by_model=False, events=[], graphs={})
    target = args.output / "B23_SCHEMA_NATIVE.json"
    try:
        adopted, bound, initial, origin_ref, _, origin = bind_origin(args)
        pinned = {key: adopted.pin(data["path"], data["sha256"]) for key, data in program["pins"].items()}
        source, graph = adopted.read(pinned["D01"]), adopted.read(pinned["D05"])
        enrollment = adopted.read(pinned["B01"])["records"]["b23"]
        packet = read_signed_packet(pinned["B23_PACKET"]["path"])
        if (enrollment["packet"]["sha256"] != pinned["B23_PACKET"]["sha256"] or enrollment["training_eligible"]
                or enrollment["map_id"] != packet.map_id or source["origin"] != origin_ref
                or graph["native_operator"] != source["outputs"]["A_NATIVE_CSR"]):
            raise ValueError("B23 evaluation-only packet or exact carrier changed")
        raw_port_rows = np.concatenate([row.native_rows for row in packet.ports.incidences])
        if (not np.array_equal(bound.model["free"][packet.ports.trace.indices], raw_port_rows)
                or not np.array_equal(initial["D"][raw_port_rows], packet.ports.trace.data)):
            raise ValueError("Native port primal map does not match the declared original D")
        begin = origin["clock_s"]
        end = begin + DT_S
        if end >= bound.window.finish_s:
            raise ValueError("Fixed B23 diagnostic crossed the next physical event")
        input_hash = bound.engine.fields_sha(initial)
        calendar = adopted.pin(bound.store / "checkpoint.json")
        tally = dict(bound.tally)
        candidates = {}

        native_goals = np.asarray(bound.model["goals"], dtype=np.float64)
        primal_goal = bound.model["P"].T @ bound.model["raw_goals"]
        if native_goals.shape != (len(bound.model["free"]), 2) or not np.allclose(
            native_goals, np.asarray(primal_goal), rtol=2e-13, atol=1e-16,
        ):
            raise ValueError("Protected B23 goals must use the exact work-conjugate original carrier")
        goal_map = sparse.csr_matrix(native_goals.T)

        def capture(carrier, make_frame, global_action, exact):
            def action(rhs, context):
                frame = make_frame(context)
                stamp = perf_counter()
                raw = model.propose(carrier, frame, rhs, operator_sha256=context.operator_sha256,
                                    global_action=global_action)
                forward_s = perf_counter() - stamp
                decoder = carrier.binding.decoder
                original = decoder.matrix
                oracle_start = perf_counter()
                reference = exact(rhs.copy())
                oracle_s = perf_counter() - oracle_start
                base = raw.global_seed + raw.protected_bypass
                guarded = guarded_correction(original, rhs, base, raw.learned_complement,
                                             goal_rows=goal_map, reference=reference,
                                             goal_absolute_tolerance=PROTECTED_GOAL_TOLERANCE_M,
                                             protected_basis=decoder.protected, relative_tolerance=1e-10)
                label = context.phase
                path = args.output / f"{label}_NUMERICAL_WITNESS.npz"
                safeguarded = guarded.safeguarded.direction if guarded.safeguarded is not None else np.empty(0)
                np.savez_compressed(path, rhs=rhs, raw=raw.value, base=base, learned=raw.learned_complement,
                                    safest=safeguarded, independent_exact=reference)
                selected = guarded.selected if args.admit_frozen_candidate else None
                receipt["events"].append(dict(context=context.provenance(),
                                              raw=asdict(guarded.raw.assessment) if guarded.raw is not None else None,
                                              safeguarded=asdict(guarded.safeguarded.assessment)
                                              if guarded.safeguarded is not None else None,
                                              alpha=guarded.alpha, gate_tolerance=1e-10,
                                              protected_defect=raw.protected_defect, rhs_norm=float(np.linalg.norm(rhs)),
                                              model_forward_s=forward_s, independent_exact_oracle_s=oracle_s,
                                              original_assessment_s=guarded.seconds,
                                              port_q=array_digest(frame.physical.packet.fields["memory_trace"].values),
                                              available={k: int(v.source.valid.sum()) for k, v in frame.physical.rows.items()},
                                              output_witness=dict(path=path.name, sha256=sha(path)),
                                              route=selected.route if selected is not None else "ORIGINAL_AUTHORITY"))
                if selected is not None:
                    return selected.direction
                raise ValueError("Detached qualification explicitly retains original physical authority")
            return action

        for dt, operand in ((DT_S, "A_NATIVE_CSR"), (DT_S // 2, "A_HALF_NATIVE_CSR")):
            factor = bound.factor(dt)
            original = factor["A"]
            digest = matrix_digest(original)
            if digest != source["outputs"][operand]["matrix_digest"]:
                raise ValueError("Same-schema trial opened a different original operator")
            carrier, make_frame, detail = build_scope(original, digest, graph, packet, bound, initial["D"],
                                                       source["rate_per_s"], model)
            global_action, proof = bound_global_action(adopted, original, digest, bound.recipe_sha256, dt,
                                                        program["e03_globals"][str(dt)])
            receipt["graphs"][str(dt)] = dict(operator_sha256=digest, global_proof=proof, **detail)
            candidates[dt] = LinearCandidate("P08_SAME_SCHEMA_DIAGNOSTIC", digest,
                                              context_action=capture(carrier, make_frame, global_action, factor["solve"]))
        reference, direct, _ = advance_bound(adopted, bound, initial, begin, end, args.output / "direct_baseline", {})
        bound.tally = dict(tally)

        def verify_complete(detached, step):
            check = compare_states(bound.model, reference, detached)
            return (step["status"] == "PASS" and direct["status"] == "PASS"
                    and max(check["protected_goals_abs_m"]) <= PROTECTED_GOAL_TOLERANCE_M
                    and (args.admit_frozen_candidate or check["different_fields"] == 0))

        state, step, hook = advance_bound(adopted, bound, initial, begin, end, args.output / "direct_trial",
                                          candidates, accept=verify_complete)
        events = receipt["events"]
        if [item["context"]["phase"] for item in events] != ["FULL", "HALF1", "HALF2"]:
            raise ValueError("Original native execution did not call all schema-compatible phases")
        changed = events[1]["port_q"] != events[2]["port_q"]
        unchanged = input_hash == bound.engine.fields_sha(initial) and calendar == adopted.pin(bound.store / "checkpoint.json")
        if not changed or not unchanged or step["status"] != "PASS":
            raise ValueError("Detached original authority or current HALF2 memory qualification failed")
        converged = sum(row["kind"] == "CANDIDATE_ACCEPTED" for row in hook["linear_calls"])
        receipt.update(status="SCOPED_PASS", origin=origin_ref, physical_trial_step_status=step["status"],
                       unchanged_parent_calendar=True, half2_current_memory=True, actual_hook=hook,
                       accepted_linear_candidates=converged,
                       detached_accepted_learned_calls=converged if hook["route"] == "TRIAL_PASSED" else 0,
                       final_original_state_comparison=compare_states(bound.model, reference, state))
    except Exception as error:
        receipt.update(status="FAILED", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        receipt["elapsed_s"] = perf_counter() - started
        put(target, receipt)


if __name__ == "__main__":
    main()
