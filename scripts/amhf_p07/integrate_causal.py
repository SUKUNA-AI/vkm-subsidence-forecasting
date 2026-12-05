"""Run two detached native B23 pairs through original guards and recover the first atomically."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace


REPO = Path(__file__).resolve().parents[2]
CPU_ENV = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")
SCOPE = "P07_DETACHED_B23_CAUSAL"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def pin(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=sha(path), bytes=path.stat().st_size)


def verify(ref):
    path = Path(ref["path"]).resolve()
    require(sha(path) == ref["sha256"], f"Different bound bytes: {path.name}")
    return path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def write(path, content):
    path = Path(path)
    stage = path.with_suffix(path.suffix + ".tmp")
    with stage.open("x", encoding="utf-8") as stream:
        json.dump(content, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(stage, path)


def bind_inputs(program):
    from datetime import datetime

    cfg = read(program)
    paths = {key: verify(value) for key, value in cfg["inputs"].items()}
    require(paths["runner"] == Path(__file__).resolve(), "Bound launcher is not the executed launcher")
    grant = read(paths["grant"])
    now = datetime.now().astimezone()
    require(grant["campaign"] == "P07" and grant["status"] == "EFFECTIVE"
            and datetime.fromisoformat(grant["started_at"]) <= now < datetime.fromisoformat(grant["heavy_stop_at"]),
            "Native experiment requires current explicit P07 owner grant")
    require(0 < cfg["threads"] <= 2 and cfg["step_s"] == 3524220,
            "This detached example binds the original full/half durations and CPU budget")
    return cfg, paths


def imports(cpu_threads):
    for env in CPU_ENV:
        os.environ[env] = str(cpu_threads)
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(REPO / directory) for directory in ("src", "scripts/amhf_p04", "scripts/amhf_p05")]


def compare_context_chain(step, callbacks, initial, fields_after):
    rows = step["substep_contexts"]
    require([row["phase"] for row in rows] == ["FULL", "HALF1", "HALF2"] and
            [row["phase"] for row in callbacks] == ["FULL", "HALF1", "HALF2"], "Native paired phase order changed")
    a, b, c = rows
    require(a["parent_field_sha256"] == b["parent_field_sha256"] == initial
            and a["parent_sha256"] == b["parent_sha256"]
            and c["parent_field_sha256"] == b["result_field_sha256"]
            and c["parent_field_sha256"]["Q"] != b["parent_field_sha256"]["Q"]
            and c["result_field_sha256"] == fields_after, "HALF2 must inherit the actual full HALF1 result")
    require(a["begin_s"] == b["begin_s"] and b["end_s"] == c["begin_s"] and a["end_s"] == c["end_s"]
            and a["recipe_sha256"] == b["recipe_sha256"] == c["recipe_sha256"]
            and a["operator_sha256"] != b["operator_sha256"] == c["operator_sha256"],
            "Native paired clock or exact factor changed")
    require(all(row["parent_sha256"] == cb["parent_sha256"] for row, cb in zip(rows, callbacks, strict=True)),
            "Structured callback got another material parent")
    return {
        "full_and_half1_same_parent": True,
        "half2_is_half1_full_state": True,
        "half2_Q_changed": True,
        "full_and_half_exact_factors_distinct": True,
        "selected_half2_digest_matches_output": True,
    }


def generation_metadata(fields, clock, identity):
    return dict(layout={key: list(value.shape) for key, value in fields.items()},
                clock_s=clock, identity=identity, scope=SCOPE)


def generation_ref(generation):
    require(generation is not None and generation.kind == "native", "Missing accepted C05 native generation")
    return dict(name=generation.generation, parent=generation.parent,
                payload=pin(generation.payload), manifest_sha256=generation.manifest_sha256)


def pack_native_packet(port_map, raw, free, fields, out, cfg):
    import numpy as np
    from vkm_world.representations.world0.physical_port_io import read_signed_packet, write_signed_packet
    from vkm_world.representations.world0.physical_ports import PortField

    normalized = fields["U"][free] / fields["D"][free]
    packet = port_map.sample(normalized, fields={"memory_trace": PortField.available(fields["Q"][raw], "m")})
    write_signed_packet(out, packet)
    cold = read_signed_packet(out)
    require(cold.map_id == packet.map_id and
            all(np.array_equal(item.values, cold.fields[name].values, equal_nan=True)
                and np.array_equal(item.valid, cold.fields[name].valid) for name, item in packet.fields.items()),
            "Signed physical packet cold readback changed original packed arrays")
    gap = float(np.max(np.abs(cold.fields["displacement"].values - fields["U"][raw])))
    require(gap <= cfg["port_abs_tolerance_m"] and np.array_equal(cold.fields["memory_trace"].values, fields["Q"][raw]),
            "Current native displacement or original raw Q does not match signed map")
    return dict(file=pin(out), map_id=packet.map_id, rows=int(port_map.offsets[-1]),
                max_displacement_defect_m=gap,
                quantities={name: int(np.count_nonzero(channel.valid)) for name, channel in packet.fields.items()})


def split_native_rhs(bound, factor, context):
    import numpy as np

    model = bound.model
    z, q = context.scaled_uq(model["free"])
    denominator = 1.0 + bound.engine.physics.RATE * context.dt_s
    P = model["P"]
    off = bound.engine.physics.check_virtual_memory(model, context.parent_fields)
    old_load = sum((item["force"] for item in bound.cohorts), start=np.zeros_like(model["D"]))
    tangent = factor["A"] @ z
    native_static = model["forms"]["F"]
    installed = np.asarray(P.T @ old_load).ravel()
    affine_offset = np.asarray(P.T @ (model["raw_forms"]["S"] @ off)).ravel() / denominator
    hereditary = model["forms"]["S"] @ q / denominator
    # Match the original floating-point operations tested by C01 before any
    # split. Near equilibrium the regrouped correction suffers cancellation.
    ordered = tangent - hereditary - (native_static + affine_offset + installed)
    mechanical = tangent - (native_static + installed)
    affine = -(hereditary + affine_offset)
    return ordered, mechanical, affine




def play_pair(adopted, bound, fields, begin, folder, cfg, paths):
    import numpy as np
    from native_binding import matrix_digest
    from native_dispatch import DIRECT, Cost, Route, TrialSolution, advance_dispatched
    from run_scoped_r0 import audit_step
    from scipy.sparse import load_npz
    from vkm_world.representations.world0.physical_port_io import read_signed_packet
    from vkm_world.representations.world0.physical_schur import BoundPhysicalSchur, SchurIdentity, operator_digest
    from vkm_world.representations.world0.solver_capability import Capability

    engine = bound.engine
    dt = cfg["step_s"]
    times = (dt, dt // 2)
    end = begin + dt
    require(end < bound.window.finish_s, "Detached pair would cross the original next event")
    original = read(paths["linear_binding"])
    expected = dict(zip(times, [original["outputs"][key]["matrix_digest"]
                                for key in ("A_NATIVE_CSR", "A_HALF_NATIVE_CSR")], strict=True))
    start_factor = time.perf_counter()
    authority = {step: bound.factor(step) for step in times}
    cold_reopen = time.perf_counter() - start_factor
    for step, item in authority.items():
        require(matrix_digest(item["A"]) == expected[step], "Exact native factor binding differs from P04")
    initial = engine.fields_sha(fields)
    tally = dict(bound.tally)
    require(len(initial) == cfg["native_field_count"], "Detached prior is missing native material fields")
    paths_map = read_signed_packet(paths["b23_signed_packet"])
    port_map = paths_map.ports
    free = bound.model["free"]
    raw = np.concatenate(tuple(np.asarray(inc.native_rows, dtype=np.int64) for inc in port_map.incidences))
    expected_map = bound.model["P"][raw, :].multiply(bound.model["D"][raw, None]).tocsr()
    require((expected_map != port_map.trace).nnz == 0 and len(raw) == 3276,
            "B01 raw signed transmission does not describe the live original native map")
    goals = load_npz(paths["goal"]).tocsr()
    baseline = copy.copy(bound)
    baseline.tally = dict(tally)

    def verify_unchanged(_result, step):
        return step["status"] == "PASS"

    first_tick = time.perf_counter()
    p0, p0_step, p0_route = advance_dispatched(
        adopted, baseline, fields, begin, end, folder / "P0_AUTO_DIRECT",
        routes_by_dt={step: [] for step in times}, capabilities={}, direct_costs={},
        pinned_matrix_sha256=expected,
    )
    p0_elapsed = time.perf_counter() - first_tick
    require(all(row["selected"] == DIRECT for row in p0_route["decisions"])
            and all(row["kind"] == "NO_CANDIDATE" for row in p0_route["linear_calls"]),
            "Unqualified route unexpectedly entered the original AUTO physical solve")

    # Exact B04 Schur construction is an additional audit of the full step
    # only. The physical solve and complete fallback continue to use original factors.
    declared = read(paths["b23_ownership"])["owned_prisms"]
    interior = np.concatenate([np.asarray(row["eliminated_free"], dtype=np.int64) for row in declared])
    ends = np.cumsum([len(row["eliminated_free"]) for row in declared])
    groups = np.split(np.arange(len(interior), dtype=np.int64), ends[:-1])
    start_schur = time.perf_counter()
    full = authority[dt]["A"]
    retained = BoundPhysicalSchur(full, interior, groups, SchurIdentity(
        operator_digest(full), port_map.map_id, dt, "original-native-constraint-scale",
        "named_A:Maxwell-BE", "B23-fixed-support", "original-P1", "native-FP64-tangent"))
    b04 = read(paths["b04_receipt"])
    require((len(interior), len(retained.port_rows), len(retained.exterior)) ==
            (b04["owned"], b04["unique_ports"], b04["opaque_outside"]), "B04 owned/opaque depth changed")
    schur_setup_s = time.perf_counter() - start_schur

    trial = copy.copy(bound)
    trial.tally = dict(tally)
    details = []
    port_packet_folder = folder / "structured_packets"
    port_packet_folder.mkdir()

    def exact_context(rhs, context):
        factor = authority[context.dt_s]
        require(context.operator_sha256 == expected[context.dt_s], "C01 changed live duration/operator binding")
        require(len(context.parent_fields) == cfg["native_field_count"] and not context.parent_fields["Q"].flags.writeable,
                "Current full Q must be present and read-only")
        ordered, structural, affine = split_native_rhs(bound, factor, context)
        relative = float(np.linalg.norm(rhs - ordered) / max(1.0, np.linalg.norm(rhs)))
        require(relative <= cfg["rhs_relative_tolerance"], f"Original ordered affine native RHS changed: {relative}")
        split_roundoff = float(np.linalg.norm(rhs - (structural + affine)) / max(1.0, np.linalg.norm(rhs)))
        # Retain exact supplied RHS and the explicit history part for the
        # Schur audit. Roundoff of the large structural/affine split is data.
        structural = rhs - affine
        raw_record = pack_native_packet(port_map, raw, free, context.parent_fields,
                                        port_packet_folder / f"{context.phase}.npz", cfg)
        value = factor["solve"](rhs)
        row = dict(**context.provenance(), rhs_relative=relative, regrouped_rhs_roundoff_relative=split_roundoff,
                   parent_Q_sha256=context.field_sha256["Q"],
                   signed_raw_packet=raw_record, parent_field_count=len(context.parent_fields),
                   original_factor_is_the_exact_diagnostic_solver=True)
        if context.phase == "FULL":
            source = retained.affine_source(structural, affine)
            drop = retained.affine_source(structural, np.zeros_like(affine))
            action = retained.apply(value[retained.exterior])
            reconstructed = retained.recover(value[retained.exterior], source)
            goal_error = float(np.max(np.abs(goals @ (reconstructed - value)), initial=0.0))
            residual = float(np.linalg.norm(action - source.exterior) / max(1.0, np.linalg.norm(source.exterior)))
            memory_effect = float(np.linalg.norm(source.exterior - drop.exterior) /
                                  max(1.0, np.linalg.norm(source.exterior)))
            require(residual <= cfg["schur_relative_tolerance"] and goal_error <= cfg["goal_tolerance_m"]
                    and memory_effect > cfg["affine_loss_minimum"], "B04 fixed-step affine reconstruction failed")
            row["schur_full_step_diagnostic"] = dict(remaining_residual_relative=residual,
                     reconstructed_goal_error_m=goal_error, drop_memory_effect_relative=memory_effect,
                     owned_interior=len(interior), physical_port_rows=len(retained.port_rows),
                     original_retained_and_opaque=len(retained.exterior))
        details.append(row)
        return TrialSolution(value, "DETERMINISTIC", 1)

    routes, capabilities = {}, {}
    key = "P07_EXACT_CONTEXT_DIAGNOSTIC"
    for step in times:
        proof_path = folder / f"QUALIFICATION_{step}.json"
        write(proof_path, dict(status="SCOPED_PASS", scope="NATIVE_NUMERICAL_DISPATCH_ADMISSION",
                              matrix_sha256=expected[step], dt_s=step, kind="DETERMINISTIC", original_operator_guard=True,
                              qualification_only=True, prior_c01=pin(paths["c01_status"]),
                              original_factor=bound.factor_refs[str(step)]))
        route = Route(key, "DETERMINISTIC", expected[step], step, frozenset({"SPD"}), proof_path,
                      sha(proof_path), Cost(0., 0., 0., 1, False, False), None, context_action=exact_context)
        routes[step] = [route]
        capabilities[step] = Capability(expected[step], "SPD", "PCG", "Pinned original native factor", None)
    comparison = []

    def accept(candidate, step):
        ok, dist = audit_step(bound.model, goals, p0, candidate, p0_step, step)
        comparison.append(dist)
        return ok and engine.fields_sha(p0) == engine.fields_sha(candidate)

    diagnostic_tick = time.perf_counter()
    diag, diag_step, diag_route = advance_dispatched(
        adopted, trial, fields, begin, end, folder / "STRUCTURED_EXACT_DIAGNOSTIC",
        routes_by_dt=routes, capabilities=capabilities, direct_costs={},
        accept=accept, experiment_by_dt={step: key for step in times}, pinned_matrix_sha256=expected,
    )
    diag_elapsed = time.perf_counter() - diagnostic_tick
    selected = engine.fields_sha(p0)
    require(len(details) == 3 and diag_step["status"] == p0_step["status"] == "PASS"
            and all(row["kind"] == "CANDIDATE_ACCEPTED" for row in diag_route["linear_calls"])
            and engine.fields_sha(diag) == selected and trial.tally == baseline.tally and
            not diag_route["learned_contribution_committed"] and engine.fields_sha(fields) == initial,
            "Original physics and diagnostic route must agree on all native fields")
    causal = compare_context_chain(diag_step, details, initial, selected)
    require(len(comparison) == 1, "The complete original pressure/energy/goal comparison was not applied exactly once")
    result = dict(
        prior_field_sha256=initial, selected_field_sha256=selected, start_s=begin, end_s=end,
        original_guard_status=p0_step["status"], factored_durations_s=list(times), original_operator_sha256=expected,
        paired_time_defect_m=p0_step["time_pair_difference_m"], original_tally=baseline.tally,
        actual_route=DIRECT, actual_route_kind="P0_AUTO_DIRECT", structured_route_kind="QUALIFICATION_ONLY",
        candidate_from_pse=False, learned_committed=False, solve_or_fallback_evidence={
            "p0":pin(folder / "P0_AUTO_DIRECT" / "SOLVER_DISPATCH.json"),
            "structural_diagnostic":pin(folder / "STRUCTURED_EXACT_DIAGNOSTIC" / "SOLVER_DISPATCH.json")},
        native_steps={"p0":pin(folder / "P0_AUTO_DIRECT" / "trial" / f"STEP_{end}.json"),
                      "structural_diagnostic":pin(folder / "STRUCTURED_EXACT_DIAGNOSTIC" / "trial" / f"STEP_{end}.json")},
        native_comparison=comparison[0], context_chain=causal, callback_readbacks=details,
        timings_s={"matched_p0":p0_elapsed,"matched_structural_exact":diag_elapsed,
                   "original_factor_reopen_shared":cold_reopen,"separate_schur_audit_setup":schur_setup_s},
        timing_population="Single matched sample per route, separate two-process pairs on different parents",
        original_fallback_preserved=True, artifact_training_eligible=False,
    )
    return p0, result


def publish(root, fields, metadata, parent, *, fault_marker=None, timeout_s=120):
    from vkm_world.representations.world0.checkpoint_generation import commit_generation, resolve_generation
    from vkm_world.representations.world0.event_state_io import array_digest, load_native_fields, save_native_fields

    expected = {key: array_digest(value) for key, value in fields.items()}

    def writer(path, notify):
        save_native_fields(path, fields, **metadata)
        notify("full_native_payload_written")

    def validator(path):
        cold = load_native_fields(path, **metadata)
        require({key: array_digest(value) for key, value in cold.items()} == expected,
                "Generation validation did not reproduce all accepted native fields")

    def on_phase(phase):
        if fault_marker is None or phase != "after_pointer_replace":
            return
        write(fault_marker, dict(pid=os.getpid(), phase=phase, generation=generation_ref(resolve_generation(root)),
                                 current_pointer=pin(root / "CURRENT.json")))
        # The orchestrator owns this exact subprocess and terminates it here.
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            time.sleep(.1)
        raise TimeoutError("Expected orchestrated C05 process termination did not occur")

    return commit_generation(root, expected_parent=parent, kind="native",
                             write_payload=writer, validate_payload=validator, on_phase=on_phase)


def validate_parent(root, evidence, prepared, *, program_sha):
    from vkm_world.representations.world0.checkpoint_generation import resolve_generation
    from vkm_world.representations.world0.event_state_io import load_native_fields, array_digest

    require(evidence["phase"] == "after_pointer_replace" and evidence["pid"] == prepared["pid"]
            and prepared["program_sha256"] == program_sha,
            "Restart receipt is not the prepared I01 generation under this program")
    require(pin(root / "CURRENT.json") == evidence["current_pointer"], "Unexpected C05 CURRENT before recovery")
    current = resolve_generation(root)
    require(generation_ref(current) == evidence["generation"] and current.parent == prepared["prior_generation"]["name"],
            "Recovered C05 generation does not descend from the pinned I01 parent")
    fields = load_native_fields(current.payload, **prepared["generation_metadata"])
    result = {key: array_digest(value) for key, value in fields.items()}
    require(result == prepared["pair"]["selected_field_sha256"], "Fresh process lost an accepted I01 state byte")
    return current, fields


def bind_native(paths, program, cfg):
    from native_binding import bind_origin, DT_S
    from vkm_world.representations.world0.event_state_io import signature

    p03 = paths["origin"].parents[2]
    history = paths["engine"].parent
    adopted, bound, fields, origin_ref, _, origin = bind_origin(SimpleNamespace(
        public=REPO, p03=p03, history=history, max_wall_s=cfg["worker_wall_s"],
    ))
    require(Path(bound.engine.__file__).resolve() == paths["engine"] and
            origin_ref["sha256"] == sha(paths["origin"]) and origin["clock_s"] == cfg["initial_clock_s"] and
            DT_S == cfg["step_s"] and len(fields) == cfg["native_field_count"],
            "Wrong original model, accepted clock or state carrier")
    source_c01 = read(paths["c01_status"])
    source_c05 = read(paths["c05_status"])
    require(all(source_c01["gates"].values()) and source_c01["origin"] == origin_ref
            and source_c05["verified_cases"] >= 17 and source_c05["process_death"],
            "Missing authoritative C01 actual phase or C05 process-death premise")
    original_b04 = read(paths["b04_receipt"])
    require(original_b04["case"] == "B23" and original_b04["archived_affine_rhs"],
            "B04 full inherited affine source is outside the actual original scope")
    calendar = pin(bound.store / "checkpoint.json")
    return adopted, bound, fields, origin, calendar


def run_i01(program, output, cfg, paths):
    from vkm_world.representations.world0.event_state_io import signature

    started = time.perf_counter()
    adopted, bound, origin_fields, origin, calendar = bind_native(paths, program, cfg)
    storage = output / "generations"
    storage.mkdir()
    folder = output / "i01"
    folder.mkdir()
    begin = origin["clock_s"]
    pg = generation_metadata(origin_fields, begin, signature(dict(
        program=sha(program), recipe=bound.recipe_sha256, clock=begin,
        source=sha(paths["origin"]), stage="original_numerical_origin")))
    old = publish(storage, origin_fields, pg, None)
    old_ref = generation_ref(old)
    endpoint, pair = play_pair(adopted, bound, origin_fields, begin, folder, cfg, paths)
    require(calendar == pin(bound.store / "checkpoint.json"), "I01 canonical calendar was advanced")
    meta = generation_metadata(endpoint, pair["end_s"], signature(dict(
        program=sha(program), recipe=bound.recipe_sha256, clock=pair["end_s"],
        parent=old.manifest_sha256, stage="I01_COMPLETE")))
    prepared = dict(stage="VALIDATED_AND_READY_FOR_C05", pid=os.getpid(),
                    program_sha256=sha(program), prior_generation=old_ref, prior_generation_metadata=pg,
                    generation_metadata=meta, pair=pair, calendar=calendar,
                    before_publish_seconds=time.perf_counter() - started)
    write(output / "I01_PREPARED.json", prepared)
    publish(storage, endpoint, meta, old.generation, fault_marker=output / "I01_AFTER_POINTER.json")
    raise AssertionError("I01 must terminate at its registered process-death boundary")


def run_i02(program, output, cfg, paths):
    from vkm_world.representations.world0.checkpoint_generation import resolve_generation
    from vkm_world.representations.world0.event_state_io import signature, load_native_fields

    started = time.perf_counter()
    storage = output / "generations"
    evidence = read(output / "I01_AFTER_POINTER.json")
    parent = read(output / "I01_PREPARED.json")
    supervisor = read(output / "I01_PROCESS_EXIT.json")
    death = supervisor["i01_pid"] == evidence["pid"] == parent["pid"] and supervisor["killed_owned_process"]
    require(death and os.getpid() != parent["pid"], "I02 must be a fresh process after actual I01 termination")
    require(pin(output / "I01_PREPARED.json") == supervisor["prepared"] and
            pin(output / "I01_AFTER_POINTER.json") == supervisor["marker"], "I01 bridge metadata changed")
    old, fields = validate_parent(storage, evidence, parent, program_sha=sha(program))
    resume_s = time.perf_counter() - started
    adopted, bound, initial_only_for_readonly_operator, _, calendar = bind_native(paths, program, cfg)
    del initial_only_for_readonly_operator
    require(calendar == parent["calendar"], "Canonical calendar changed between detached processes")
    bound.tally = dict(parent["pair"]["original_tally"])
    require(bound.engine.fields_sha(fields) == parent["pair"]["selected_field_sha256"] and
            parent["pair"]["end_s"] == parent["generation_metadata"]["clock_s"],
            "Recovered I02 prior or native physical time changed during fresh engine binding")
    folder = output / "i02"
    folder.mkdir()
    end, pair = play_pair(adopted, bound, fields, parent["pair"]["end_s"], folder, cfg, paths)
    require(pair["start_s"] == parent["pair"]["end_s"] and calendar == pin(bound.store / "checkpoint.json"),
            "Independent direct next pair changed original clock or canonical calendar")
    new_meta = generation_metadata(end, pair["end_s"], signature(dict(
        program=sha(program), recipe=bound.recipe_sha256, clock=pair["end_s"],
        parent=old.manifest_sha256, stage="I02_COMPLETE")))
    current = publish(storage, end, new_meta, old.generation)
    native = load_native_fields(current.payload, **new_meta)
    require(generation_ref(resolve_generation(storage)) == generation_ref(current)
            and bound.engine.fields_sha(native) == pair["selected_field_sha256"],
            "I02 publishing did not preserve all original native fields")
    # The generation before process death must remain byte-valid for existing
    # readers, including the origin and the recovered I01 endpoint.
    for ref, metadata in (
        (parent["prior_generation"]["payload"], parent["prior_generation_metadata"]),
        (evidence["generation"]["payload"], parent["generation_metadata"]),
    ):
        load_native_fields(verify(ref), **metadata)
    write(output / "I02_RESULT.json", dict(
        status="ready_for_review", pid=os.getpid(), program=pin(program), generation=generation_ref(current),
        generation_metadata=new_meta, recovered_i01=evidence["generation"],
        fresh_process_recovered_i01=death, recovery_seconds=resume_s,
        wake_used_calendar_state_as_new_prior=False, original_calendar_unchanged=True, pair=pair,
        wall_seconds=time.perf_counter() - started,
    ))


def run_child(program, output, phase, cfg):
    command = [sys.executable, "-B", __file__, phase, "--program", str(program), "--output", str(output)]
    environment = {**os.environ, "PYTHONDONTWRITEBYTECODE":"1", "CUDA_VISIBLE_DEVICES":"-1",
                   **{key:str(cfg["threads"]) for key in CPU_ENV}}
    with (output / (phase.upper() + ".log")).open("xb") as log:
        proc = subprocess.Popen(command, cwd=REPO, env=environment, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        try:
            if phase == "i02":
                require(proc.wait(timeout=cfg["worker_wall_s"]) == 0, "I02 process failed; inspect bound log")
                return dict(i02_pid=proc.pid, exit_code=proc.returncode)
            t = time.monotonic() + cfg["worker_wall_s"]
            marker = output / "I01_AFTER_POINTER.json"
            while not marker.is_file():
                if proc.poll() is not None:
                    raise RuntimeError(f"I01 exited {proc.returncode} before the C05 boundary")
                if time.monotonic() >= t:
                    raise TimeoutError("I01 did not reach its declared atomic checkpoint boundary")
                time.sleep(.05)
            bridge = read(marker)
            require(bridge["pid"] == proc.pid and bridge["phase"] == "after_pointer_replace" and proc.poll() is None,
                    "Refuse to terminate anything except the known I01 child at the declared boundary")
            proc.terminate()
            proc.wait(timeout=10)
            require(proc.returncode != 0, "I01 worker did not die at the test boundary")
            return dict(i01_pid=proc.pid, exit_code=proc.returncode, killed_owned_process=True, marker=pin(marker),
                        prepared=pin(output / "I01_PREPARED.json"), preserved_original_C05_pointer=True)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)


def orchestrate(program, output, cfg, paths):
    output.mkdir()
    started = time.perf_counter()
    report = dict(status="RUNNING", sources=pin(program), pid=os.getpid(), owner_grant=pin(paths["grant"]),
                  heldout_or_control_observation_read=False, detached_only=True)
    write(output / "RESUME.json", report)
    try:
        death = run_child(program, output, "i01", cfg)
        write(output / "I01_PROCESS_EXIT.json", death)
        report.update(status="I01_POINTER_COMMITTED_AND_PROCESS_TERMINATED", i01=death)
        write(output / "RESUME.json", report)
        child = run_child(program, output, "i02", cfg)
        result = read(output / "I02_RESULT.json")
        require(result["pid"] == child["i02_pid"] and result["status"] == "ready_for_review",
                "I02 child did not publish its own accepted detached successor")
        ps = read(paths["d03_receipt"])
        report.update(status="ready_for_review", scope="I01 and I02 fixed-carrier B23, FP64 CPU only",
                      i01_prepared=pin(output / "I01_PREPARED.json"), i02=pin(output / "I02_RESULT.json"),
                      native_field_count=cfg["native_field_count"], finish_s=result["pair"]["end_s"],
                      recent_learned_probe=dict(input=pin(paths["d03_receipt"]), status=ps["status"],
                                                evaluated_in_this_run=False, selected_in_this_run=False),
                      previous_comparison=dict(input=pin(paths["p06_f23"]), linked_historical_only=True),
                      E05_route_treatment="Await independent cost-gated admission; no external route in this detached run",
                      b24_admitted=False, wall_seconds=time.perf_counter() - started)
        write(output / "I01_I02_RECEIPT.json", report)
    except BaseException as error:
        report.update(status="STOPPED", why=repr(error), wall_seconds=time.perf_counter() - started)
        raise
    finally:
        write(output / "RESUME.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("run", "i01", "i02"))
    parser.add_argument("--program", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    program, output = args.program.resolve(), args.output.resolve()
    cfg, paths = bind_inputs(program)
    root = Path(cfg["authorized_output_root"]).resolve()
    require(root in output.parents, "Detached writes must stay under the authorized private lane")
    imports(cfg["threads"])
    if args.phase == "run":
        orchestrate(program, output, cfg, paths)
    elif args.phase == "i01":
        run_i01(program, output, cfg, paths)
    else:
        run_i02(program, output, cfg, paths)


if __name__ == "__main__":
    main()
