"""Compare a resident iterative action with direct B23 in the guarded causal executor."""

import argparse
import copy
from dataclasses import asdict
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/amhf_p07"))
from integrate_causal import (bind_native, compare_context_chain, generation_ref, imports, pin, publish,
                              read, require, sha, split_native_rhs, validate_parent, verify, write)


SCOPE = "P08_DETACHED_B23_RESIDENT"


def original_pair(adopted, bound, fields, begin, folder, cfg, paths):
    import numpy as np
    import torch
    from scipy.sparse import load_npz
    from scipy.sparse.linalg import LinearOperator, cg

    from native_binding import matrix_digest
    from native_hook import LinearCandidate, advance_bound
    from run_scoped_r0 import audit_step
    from vkm_world.representations.world0.batched_native_pcg import solve as solve_resident_pcg
    from vkm_world.representations.world0.correction_contract import guarded_correction
    from vkm_world.representations.world0.native_core import ResidentCSR, load_resident_ops

    torch.set_num_threads(cfg["threads"])
    device = cfg.get("device", "cpu")
    if device == "cuda":
        capacity = int(os.environ["P08_DEVICE_CAP_BYTES"])
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(capacity / total, 1.0))
    load_resident_ops(paths["dll"])
    end = begin + cfg["step_s"]
    durations = cfg["step_s"], cfg["step_s"] // 2
    require(end < bound.window.finish_s, "A fixed B23 operation cannot cross the next event")
    registered = read(paths["linear_binding"])["outputs"]
    expected = {dt: registered[key]["matrix_digest"]
                for dt, key in zip(durations, ("A_NATIVE_CSR", "A_HALF_NATIVE_CSR"), strict=True)}
    original_factor_start = time.perf_counter()
    factors = {dt: bound.factor(dt) for dt in durations}
    factor_open_s = time.perf_counter() - original_factor_start
    for dt, factor in factors.items():
        require(matrix_digest(factor["A"]) == expected[dt], "Exact B23 tangent changed")

    folder.mkdir()
    witness = folder / "numerical_witness"
    witness.mkdir()
    direct = copy.copy(bound)
    direct.tally = dict(bound.tally)
    initial = bound.engine.fields_sha(fields)
    start = time.perf_counter()
    reference, reference_step, reference_receipt = advance_bound(
        adopted, direct, fields, begin, end, folder / "authority", {},
    )
    direct_seconds = time.perf_counter() - start
    goal = load_npz(paths["goal"]).tocsr()
    details, setup, comparisons = [], {}, []
    resident_cache = {}

    def candidate(rhs, context):
        require(context.operator_sha256 == expected[context.dt_s]
                and len(context.parent_fields) == cfg["native_field_count"]
                and not context.parent_fields["Q"].flags.writeable, "Incorrect live substep identity")
        tangent = factors[context.dt_s]["A"]
        row = dict(**context.provenance(), rhs_l2=float(np.linalg.norm(rhs)))
        details.append(row)
        ordered, _, _ = split_native_rhs(bound, factors[context.dt_s], context)
        denom = max(1.0, np.linalg.norm(rhs))
        row["original_affine_rhs_mixed_error"] = float(np.linalg.norm(rhs - ordered) / denom)
        require(row["original_affine_rhs_mixed_error"] <= cfg["rhs_relative_tolerance"],
                "The callback is missing a native load or memory contribution")

        if context.dt_s not in resident_cache:
            setup_start = time.perf_counter()
            diag = np.asarray(tangent.diagonal(), dtype=np.float64)
            require(np.all(diag > 0) and np.isfinite(diag).all(), "Invalid original Jacobi scale")
            scale = np.reciprocal(np.sqrt(diag))
            compiled = ResidentCSR.from_scipy(tangent, device=device)
            scale_device = torch.as_tensor(scale, device=device).unsqueeze(1)
            resident_cache[context.dt_s] = compiled, scale, scale_device
            setup[str(context.dt_s)] = time.perf_counter() - setup_start
        compiled, scale, scale_device = resident_cache[context.dt_s]
        actions, action_seconds = 0, 0.0
        parity_start = time.perf_counter()
        observed = compiled.apply(torch.as_tensor(rhs, device=device)).cpu().numpy()
        expected_action = tangent @ rhs
        defect = float(np.linalg.norm(observed - expected_action) / max(
            np.finfo(np.float64).tiny, np.linalg.norm(expected_action)))
        row["resident_original_csr_parity"] = defect
        row["parity_s"] = time.perf_counter() - parity_start
        require(defect <= cfg["sparse_parity_relative_tolerance"], "Original CSR parity failed")

        def action(y):
            nonlocal actions, action_seconds
            called = time.perf_counter()
            result = scale * compiled.apply(torch.from_numpy(np.ascontiguousarray(scale * y))).numpy()
            action_seconds += time.perf_counter() - called
            actions += 1
            return result

        def solve_iteratively(load, initial_value):
            if device == "cuda":
                def device_action(y):
                    nonlocal actions, action_seconds
                    called = time.perf_counter()
                    result = scale_device * compiled.apply(scale_device * y)
                    action_seconds += time.perf_counter() - called
                    actions += 1
                    return result

                device_rhs = scale_device * torch.as_tensor(load[:, None], device=device)
                result = solve_resident_pcg(
                    device_action, lambda value: value, device_rhs, tolerance=cfg["inner_rtol"],
                    max_iterations=cfg["iterations"], check_every=16, resident_optimized=True,
                )
                row["torch_pcg_status"] = result.reason[0]
                row["congruent_true_relative_residual"] = result.scaled_true_relative_residual[0]
                row["iterations"] = result.iterations[0]
                row["gpu_vector_transfer_scope"] = "One RHS H2D and final correction D2H inside PCG"
                return (scale_device * result.solution).cpu().numpy().ravel()
            operator = LinearOperator(tangent.shape, matvec=action, dtype=np.float64)
            value, status = cg(operator, scale * load, x0=initial_value / scale,
                               maxiter=cfg["iterations"], rtol=cfg["inner_rtol"], atol=0.)
            row["scipy_cg_exit"] = int(status)
            return scale * value

        solution = guarded_correction(tangent, rhs, None, None, iterative_solve=solve_iteratively)
        attempted = solution.iterative
        row.update(attempted_route=attempted.route, resident_actions=actions, resident_action_s=action_seconds,
                   resident_action_clock="cuda_enqueue_only" if device == "cuda" else "synchronous_cpu",
                   inner_total_s=solution.seconds, iterative_error=attempted.error,
                   iterative_assessment=(asdict(attempted.assessment) if attempted.assessment else None),
                   linear_selected=(solution.selected.route if solution.selected else "FULL_EXACT_FALLBACK"),
                   iterative_used_learned_candidate=False)
        file = witness / f"{context.phase}.npz"
        arrays = {"rhs": rhs}
        if attempted.direction is not None:
            arrays["iterative"] = attempted.direction
        np.savez_compressed(file, **arrays)
        row["witness"] = pin(file)
        require(solution.selected is not None, "Resident iteration failed the original strict residual")
        return solution.selected.direction

    def accept(actual, step):
        ok, delta = audit_step(bound.model, goal, reference, actual, reference_step, step)
        comparisons.append({"passed": bool(ok), "metrics": delta})
        return ok

    candidates = {dt: LinearCandidate("P08_RESIDENT_JACOBI_CG", expected[dt], context_action=candidate)
                  for dt in durations}
    start = time.perf_counter()
    fields_out, step, receipt = advance_bound(
        adopted, bound, fields, begin, end, folder / "resident", candidates, accept=accept,
    )
    resident_seconds = time.perf_counter() - start
    selected = bound.engine.fields_sha(fields_out)
    compare_context_chain(step, details, initial, selected)
    require(len(comparisons) == 1 and step["status"] == reference_step["status"] == "PASS",
            "Matched original physical comparison failed")
    return fields_out, {
        "begin_s": begin, "end_s": end, "selected_field_sha256": selected, "prior_field_sha256": initial,
        "original_tally": bound.tally, "original_guard_status": step["status"],
        "exact_field_equality_count": sum(selected[name] == value for name, value in
                                          bound.engine.fields_sha(reference).items()),
        "original_matrix_sha256": expected, "native_backend_device": device,
        "pair_error_m": step["time_pair_difference_m"], "reference_dispatch": reference_receipt,
        "resident_dispatch": receipt, "substeps": details, "physical_comparison": comparisons[0],
        "original_factor_reopen_s": factor_open_s, "resident_setup_s_by_dt": setup,
        "matched_original_authority_s": direct_seconds, "matched_resident_s": resident_seconds,
        "native_learned_route": "NOT_RUN_IN_THIS_EXPERIMENT",
        "calendar_write": False, "training_eligible": False,
    }


def metadata(fields, clock, program, parent_sha):
    from vkm_world.representations.world0.event_state_io import signature

    return dict(layout={key: list(value.shape) for key, value in fields.items()}, clock_s=clock, scope=SCOPE,
                identity=signature(dict(recipe="P08 B23 resident", program=sha(program), parent=parent_sha)))


def worker(phase, program, output, cfg, paths):
    from vkm_world.representations.world0.event_state_io import load_native_fields

    adopted, bound, origin_fields, origin, calendar = bind_native(paths, program, cfg)
    store = output / "generations"
    if phase == "first":
        store.mkdir()
        begin = origin["clock_s"]
        prior = publish(store, origin_fields, metadata(origin_fields, begin, program, sha(paths["origin"])), None)
        fields = origin_fields
    else:
        event = read(output / "I01_AFTER_POINTER.json")
        prepared = read(output / "I01_PREPARED.json")
        require(calendar == prepared["calendar"] and event["pid"] != os.getpid(),
                "Cold start bound to a different calendar or reused the first process")
        prior, fields = validate_parent(store, event, prepared, program_sha=sha(program))
        begin = prepared["pair"]["end_s"]
        bound.tally = dict(prepared["pair"]["original_tally"])
    del origin_fields
    after, pair = original_pair(adopted, bound, fields, begin, output / phase, cfg, paths)
    require(pin(bound.store / "checkpoint.json") == calendar, "Detached trial changed the accepted calendar")
    meta = metadata(after, pair["end_s"], program, prior.manifest_sha256)
    prepared = dict(pid=os.getpid(), program_sha256=sha(program), calendar=calendar, pair=pair,
                    prior_generation=generation_ref(prior), generation_metadata=meta)
    if phase == "first":
        write(output / "I01_PREPARED.json", prepared)
        publish(store, after, meta, prior.generation, fault_marker=output / "I01_AFTER_POINTER.json")
        raise RuntimeError("The supervisor must stop its known worker at pointer commit")
    accepted = publish(store, after, meta, prior.generation)
    require(bound.engine.fields_sha(load_native_fields(accepted.payload, **meta)) == pair["selected_field_sha256"],
            "Cold readback changed one or more native state fields")
    write(output / "I02_RESULT.json", dict(**prepared, generation=generation_ref(accepted), cold_restart=True))


def spawn(phase, program, output, timeout):
    executable = sys.executable
    environment = os.environ.copy()
    if os.name == "nt" and sys.prefix != sys.base_prefix:
        # A Windows venv launcher redirects to another process. Launch the
        # pinned interpreter directly so the recorded marker and owned PID agree.
        executable = str(Path(sys.base_prefix) / "python.exe")
        runtime_site = str(Path(sys.prefix) / "Lib/site-packages")
        configured = environment.get("PYTHONPATH")
        environment["PYTHONPATH"] = runtime_site if not configured else os.pathsep.join((runtime_site, configured))
    argv = [executable, "-B", __file__, phase, "--program", str(program), "--output", str(output)]
    with (output / f"{phase}.log").open("xb") as log:
        process = subprocess.Popen(argv, cwd=ROOT, env=environment, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        try:
            if phase == "second":
                require(process.wait(timeout=timeout) == 0, "Second native worker failed; inspect second.log")
            else:
                marker = output / "I01_AFTER_POINTER.json"
                deadline = time.monotonic() + timeout
                while not marker.is_file():
                    require(process.poll() is None and time.monotonic() < deadline,
                            "First native worker did not reach atomic pointer; inspect first.log")
                    time.sleep(.10)
                event = read(marker)
                require(event["pid"] == process.pid and event["phase"] == "after_pointer_replace"
                        and process.poll() is None, "Refusing to stop a process outside the test boundary")
                process.terminate()
                require(process.wait(timeout=10) != 0, "The killed worker exited successfully")
            return {"pid": process.pid, "exit_code": process.returncode}
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("run", "first", "second", "pair"))
    parser.add_argument("--program", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    program, output = args.program.resolve(), args.output.resolve()
    cfg = read(program)
    paths = {key: verify(value) for key, value in cfg["inputs"].items()}
    grant = read(paths["grant"])
    require(paths["runner"] == Path(__file__).resolve() and grant["status"] == "EFFECTIVE"
            and datetime.fromisoformat(grant["started_at"]) <= datetime.now().astimezone()
            < datetime.fromisoformat(grant["heavy_stop_at"])
            and Path(cfg["authorized_output_root"]).resolve() in output.parents
            and cfg["step_s"] == 3524220 and 1 <= cfg["threads"] <= 2,
            "P08 resident run must bind the current grant and fixed B23 outputs/clock")
    device = cfg.get("device", "cpu")
    require(device in ("cpu", "cuda"), "Only the published CPU and leased CUDA bindings are supported")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    imports(cfg["threads"])
    if device == "cuda":
        require(args.phase == "pair" and os.environ.get("P08_DEVICE_CAP_BYTES")
                and os.environ.get("P08_STOP_FILE"),
                "The CUDA trial must run inside the single P08 GPU lease")
        if visible is None:
            del os.environ["CUDA_VISIBLE_DEVICES"]
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = visible
    if "site_fallback" in cfg:
        # An existing isolated Torch runtime may need the host PyArrow wheel
        # for the native source reader. The isolated packages stay first.
        sys.path.append(str(Path(cfg["site_fallback"]).resolve(strict=True)))
    if args.phase == "pair":
        output.mkdir()
        adopted, bound, fields, origin, calendar = bind_native(paths, program, cfg)
        _, record = original_pair(adopted, bound, fields, origin["clock_s"], output / "pair", cfg, paths)
        require(pin(bound.store / "checkpoint.json") == calendar, "Detached trial changed the accepted calendar")
        write(output / "RESULT.json", dict(status="READY_FOR_REVIEW", program=pin(program), pair=record))
        return
    if args.phase != "run":
        worker(args.phase, program, output, cfg, paths)
        return
    output.mkdir()
    started = time.perf_counter()
    report = {"program": pin(program), "status": "RUNNING", "scope": SCOPE}
    write(output / "RESUME.json", report)
    try:
        first = spawn("first", program, output, cfg["worker_wall_s"])
        second = spawn("second", program, output, cfg["worker_wall_s"])
        report.update(status="READY_FOR_REVIEW", worker_processes=[first, second],
                      first=pin(output / "I01_PREPARED.json"), second=pin(output / "I02_RESULT.json"),
                      canonical_history_changed=False)
        write(output / "RESULT.json", report)
    except Exception as error:
        report.update(status="HOLD", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        report["wall_s"] = time.perf_counter() - started
        write(output / "RESUME.json", report)


if __name__ == "__main__":
    main()
