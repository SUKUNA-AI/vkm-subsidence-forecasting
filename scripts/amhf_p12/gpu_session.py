"""Run one bounded P12 job with the existing workstation GPU lease."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from hashlib import file_digest
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from time import monotonic, time


ROOT = Path(__file__).resolve().parents[2]
MOSCOW = timezone(timedelta(hours=3))
MIB = 1024**2
ENTRIES = {"train": ROOT / "scripts/amhf_p11/train_residual_pse.py",
           "native": ROOT / "scripts/amhf_p11/run_hybrid_b23.py",
           "profile": ROOT / "scripts/amhf_p12/profile_runtime.py",
           "qualify": ROOT / "scripts/amhf_p12/verify_runtime.py",
           "audit": ROOT / "scripts/amhf_p12/native_readiness.py",
           "residual": ROOT / "scripts/amhf_p12/hp_residuals.py",
           "hard-bank": ROOT / "scripts/amhf_p12/hp_hard_bank.py"}


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def write_new_grant(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def load_smoke(path, expected):
    path = Path(path).resolve()
    if sha(path) != expected:
        raise ValueError("The qualified shared GPU lease provider changed")
    spec = spec_from_file_location("p12_existing_host_gpu_lease", path)
    smoke = module_from_spec(spec)
    spec.loader.exec_module(smoke)
    return smoke


def authorize(args):
    now = datetime.now(MOSCOW)
    if args.authorize_ten_hour:
        if args.job != "train":
            raise ValueError("Ten-hour mode requires a training job")
        if not args.ready or not args.harness_status:
            raise ValueError("Long execution requires a validated readiness and harness binding")
        ready = read(args.ready)
        harness = read(args.harness_status)
        git_head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
        if (ready.get("status") != "TRAINING_READY" or ready.get("public_sha256") != git_head
                or not harness.get("source_current") or not harness.get("evidence_current")
                or harness.get("status") != "accepted" or ready.get("harness_status_sha256") != sha(args.harness_status)):
            raise ValueError("The long-run candidate has no matching readiness qualification")
        harness_tool = Path(ready["harness_status"]["tool"])
        if sha(harness_tool) != ready["harness_status"]["tool_sha256"]:
            raise ValueError("The installed harness version changed after preparation")
        live = json.loads(subprocess.check_output([sys.executable, "-B", str(harness_tool), "status",
            "--run-dir", ready["harness_status"]["run_dir"], "--verify-evidence"], cwd=ROOT, timeout=30))
        if (live.get("status") != "accepted" or not live.get("evidence_current") or not live.get("source_current")
                or live.get("accepted") != harness.get("accepted")):
            raise ValueError("Current harness acceptance differs from the frozen readiness")
        for key in ("bank", "plan"):
            pin = ready[key]
            path = Path(pin["path"]).resolve()
            if sha(path) != pin["sha256"]:
                raise ValueError(f"Requested training input differs from readiness: {key}")
        lease_provider = ready["lease_provider"]
        smoke_path = Path(args.smoke).resolve()
        if (smoke_path != Path(lease_provider["path"]).resolve()
                or args.smoke_sha256 != lease_provider["sha256"]
                or sha(smoke_path) != lease_provider["sha256"]):
            raise ValueError("The requested shared GPU lease provider differs from readiness")
        args.command = check_long_training(args.command, ready)
        if ready.get("launch", {}).get("r2_contract"):
            return authorize_r2_wall_time(args, ready, now, git_head)
        grant = dict(campaign="AMHF_P12", status="EFFECTIVE", scope="TEN_HOUR",
                     starts_at=now.isoformat(), deadline=(now + timedelta(seconds=36000)).isoformat(),
                     wall_s=36000, reserve_mib=1024, max_reservation_mib=15360,
                     authority="Explicit owner invocation with --authorize-ten-hour",
                     public_commit=git_head, ready_sha256=sha(args.ready))
        write_new_grant(args.grant, grant)
        return grant

    grant = read(args.grant)
    binding = read(args.grant.parent / "RUN_BINDING.json")
    if (grant.get("campaign") != "AMHF_P12" or grant.get("status") != "EFFECTIVE"
            or grant.get("scope") != "PILOT" or binding["owner"]["sha256"] != sha(args.grant)
            or not datetime.fromisoformat(grant["starts_at"]) <= now < datetime.fromisoformat(grant["deadline"])):
        raise ValueError("No valid P12 short pilot grant is bound to this run")
    return grant


def check_resume_lineage(path, initial_sha, source_step, expected_run_config=None, *,
                         immutable_sha=None, warm_source_step=None):
    """Check the actual optimizer state against the independent readiness pin on CPU."""
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if expected_run_config is not None and checkpoint.get("run_config") != expected_run_config:
        raise ValueError("The exact optimizer resume configuration differs from readiness")
    report = checkpoint.get("report", {})
    incumbent = report.get("incumbent", {})
    incumbent_sha = initial_sha if immutable_sha is None else immutable_sha
    if (report.get("initial_checkpoint_sha256") != initial_sha
            or incumbent.get("checkpoint_sha256") != incumbent_sha
            or incumbent.get("source_optimizer_step") != source_step
            or sha(path.with_name("incumbent.pt")) != incumbent_sha):
        raise ValueError("The resume checkpoint descends from a different P12 incumbent")
    if immutable_sha is not None and report.get("warm_initialization") != {
        "checkpoint_sha256": initial_sha, "source_optimizer_step": warm_source_step,
    }:
        raise ValueError("The resume checkpoint has a different P12 warm initialization")


def check_warm_development(ready, initial, frozen, record):
    """Verify that a separate warm start beat the immutable incumbent on the same B08 tasks."""
    if __package__:
        from .selection import adjudicate, summarize_development
    else:
        from selection import adjudicate, summarize_development

    pin = ready["warm_development_receipt"]
    path = Path(pin["path"])
    if sha(path) != pin["sha256"]:
        raise ValueError("The warm initialization development receipt changed")
    warm = read(path)
    expected = dict(status="QUALIFIED_P12_WARM_START", policy="p12-full-dev",
                    checkpoint_sha256=initial["sha256"], source_optimizer_step=initial["source_optimizer_step"],
                    incumbent_checkpoint_sha256=frozen["sha256"],
                    incumbent_receipt_sha256=ready["incumbent_receipt"]["sha256"],
                    plan_sha256=ready["plan"]["sha256"], bank_sha256=ready["bank"]["sha256"])
    if any(warm.get(key) != value for key, value in expected.items()):
        raise ValueError("The warm initialization evaluation does not bind both P12 checkpoints")
    candidate = summarize_development(warm["development"]["families"])
    baseline = summarize_development(record["development"]["families"])
    if (candidate != warm["development"] or baseline != record["development"]
            or not adjudicate(candidate, baseline, 1.)["improved"]):
        raise ValueError("The warm initialization did not improve the full P12 development selection")


def check_long_training(command, ready):
    """Bind the owner-approved run to the full-bank selection and exact learner settings."""
    launch = ready["launch"]
    hp = launch.get("hp_prepared") is not None
    r2 = launch.get("r2_contract") is not None
    boolean_options = {"--reuse-actions": launch.get("reuse_actions", False),
                       "--plateau-schedule": launch.get("plateau_schedule", False),
                       "--hp-objective": launch.get("hp_objective", False),
                       "--hp-real-updates-go": hp}
    if any(type(value) is not bool or command.count(flag) != int(value)
           for flag, value in boolean_options.items()):
        raise ValueError("The sparse action policy or HP optimization flags differ from readiness")
    if not hp and (boolean_options["--plateau-schedule"] or boolean_options["--hp-objective"]):
        raise ValueError("The HP optimization flags require a bound R1 plan")
    command = [arg for arg in command if arg not in boolean_options]
    if (len(command) < 3 or command[0] != "train" or (len(command) - 3) % 2
            or launch["selection_policy"] != "p12-full-dev"):
        raise ValueError("The corrected P12 launch requires the full-development training entry")
    plan_path, model_path = Path(command[1]).resolve(), Path(command[2]).resolve()
    if plan_path != Path(ready["plan"]["path"]).resolve():
        raise ValueError("The requested positional training plan differs from readiness")
    keys, values = command[3::2], command[4::2]
    supplied = dict(zip(keys, values, strict=True))
    expected = {"--" + key.replace("_", "-"): str(value) for key, value in launch.items()
                if "--" + key.replace("_", "-") not in boolean_options}
    expected.update({"--bank": ready["bank"]["path"], "--bank-sha256": ready["bank"]["sha256"], "--device": "cuda"})
    if r2:
        if not hp or not boolean_options["--reuse-actions"] or boolean_options["--hp-objective"] or boolean_options["--plateau-schedule"]:
            raise ValueError("R2 requires its fixed C1 and coverage scheduler without legacy switches")
        return check_r2_training(command, ready, plan_path, model_path, keys, supplied, expected, boolean_options)
    initial = ready["warm_initialization"]
    incumbent = ready["incumbent_receipt"]
    frozen = ready.get("immutable_incumbent")
    if hp:
        from scripts.amhf_p12.hp_checkpoint import CHECKPOINT_STEP, matches_selected_checkpoint
        if (frozen is not None or not matches_selected_checkpoint(initial["sha256"])
                or ready.get("source_optimizer_step") != CHECKPOINT_STEP
                or launch.get("execution_policy") != "resident-fp32-hp"
                or launch.get("epochs") != 1
                or any(not boolean_options[flag] for flag in
                       ("--reuse-actions", "--plateau-schedule", "--hp-objective"))):
            raise ValueError("HP launch must bind one R1 window and its exact immutable selected incumbent")
        for key in ("hp_prepared", "hp_development_bank"):
            if sha(Path(launch[key])) != launch.get(key + "_sha256"):
                raise ValueError(f"The HP launch input changed: {key}")
    if frozen is not None and (not ready.get("resume_config") or "max_steps" in launch
                               or not 0. < float(launch.get("min_lr_ratio", 0.)) < 1.):
        raise ValueError("The time-limited P12 launch must bind resume settings and a positive scheduler floor")
    incumbent_sha = initial["sha256"] if frozen is None else frozen["sha256"]
    source_step = ready.get("source_optimizer_step", 192) if frozen is None else frozen["source_optimizer_step"]
    path = Path(incumbent["path"])
    if (sha(path) != incumbent["sha256"] or sha(Path(initial["path"])) != initial["sha256"]
            or (frozen is not None and sha(Path(frozen["path"])) != incumbent_sha)):
        raise ValueError("The frozen incumbent and its full development evaluation must match readiness")
    record = read(path)
    if (record.get("status") != "FROZEN_P12_INCUMBENT" or record.get("policy") != "p12-full-dev"
            or record.get("checkpoint_sha256") != incumbent_sha
            or record.get("source_optimizer_step") != source_step
            or record.get("plan_sha256") != ready["plan"]["sha256"]
            or record.get("bank_sha256") != ready["bank"]["sha256"]
            or record.get("development", {}).get("task_count") != 32
            or hp and record.get("development_bank_sha256") != launch.get("hp_development_bank_sha256")):
        raise ValueError("The full B08 evaluation does not bind the exact P12 incumbent")
    if frozen is not None:
        if initial["sha256"] != incumbent_sha:
            check_warm_development(ready, initial, frozen, record)
        elif initial["source_optimizer_step"] != source_step:
            raise ValueError("Identical P12 weights must have the same source optimizer step")
    if "--resume" in supplied:
        expected["--resume"] = str(model_path / "last.pt")
    else:
        expected.update({"--initial-checkpoint": initial["path"], "--initial-checkpoint-sha256": initial["sha256"]})
        if frozen is not None:
            expected.update({"--incumbent-checkpoint": frozen["path"],
                             "--incumbent-checkpoint-sha256": incumbent_sha})
    native_library = launch.get("native_library")
    if native_library is not None and sha(Path(native_library)) != launch.get("native_library_sha256"):
        raise ValueError("The qualified native extension changed")
    admission = launch.get("teacher_admission")
    if admission is not None and sha(Path(admission)) != launch.get("teacher_admission_sha256"):
        raise ValueError("The exact teacher admission changed after readiness")
    for key in ("--bank", "--resume", "--initial-checkpoint", "--incumbent-checkpoint",
                "--native-library", "--teacher-admission", "--hp-prepared", "--hp-development-bank"):
        if key in supplied and key in expected:
            supplied[key], expected[key] = (str(Path(path).resolve()) for path in (supplied[key], expected[key]))
    if len(keys) != len(supplied) or supplied != expected:
        raise ValueError("Requested training options differ from corrected P12 readiness")
    if "--resume" in supplied:
        check_resume_lineage(Path(supplied["--resume"]), initial["sha256"], source_step,
                             ready.get("resume_config"), immutable_sha=None if frozen is None else incumbent_sha,
                             warm_source_step=initial.get("source_optimizer_step"))
    return [command[0], str(plan_path), str(model_path),
            *(arg for key in keys for arg in (key, supplied[key])),
            *(flag for flag, enabled in boolean_options.items() if enabled)]


def check_r2_training(command, ready, plan_path, model_path, keys, supplied, expected, switches):
    from scripts.amhf_p12.hp_r2_contract import checked_file, load_run_contract

    launch = ready["launch"]
    contract = load_run_contract(launch["r2_contract"], launch["r2_contract_sha256"], data_only=False)
    if (model_path != Path(contract["run_directory"]).resolve()
            or contract["max_optimizer_updates"] != launch.get("max_steps")
            or launch.get("optimizer_route") != "adamw-tuned"
            or launch.get("execution_policy") != "resident-fp32-hp" or launch.get("epochs") != 1):
        raise ValueError("The R2 launch differs from the only authorized single-run contract")
    for role in ("hp_prepared", "hp_development_bank", "native_library"):
        checked_file({"path": launch[role], "sha256": launch[role + "_sha256"]}, role)
    if "--resume" in supplied:
        expected["--resume"] = str(model_path / "last.pt")
        if not ready.get("resume_config"):
            raise ValueError("R2 continuation needs its exact signed launch configuration")
    for key in ("--bank", "--resume", "--native-library", "--hp-prepared", "--hp-development-bank", "--r2-contract"):
        if key in supplied and key in expected:
            supplied[key], expected[key] = (str(Path(value).resolve()) for value in (supplied[key], expected[key]))
    if len(keys) != len(supplied) or supplied != expected:
        raise ValueError("Requested R2 options differ from qualified readiness")
    if "--resume" in supplied:
        import torch

        if (model_path / "R2_TERMINAL_STOP.json").exists():
            raise ValueError("The single R2 training run has already reached its terminal state")
        initial = contract["training_initialization"]["sha256"]
        incumbent = contract["evaluation_incumbent"]["sha256"]
        last = Path(supplied["--resume"])
        pin = sha(last)
        state = torch.load(last, map_location="cpu", weights_only=True)
        report = state.get("report", {})
        if (sha(last) != pin or sha(model_path / "INITIALIZATION.pt") != initial
                or sha(model_path / "incumbent.pt") != incumbent
                or state.get("run_config") != ready["resume_config"]
                or report.get("training_initialization", {}).get("checkpoint_sha256") != initial
                or report.get("incumbent", {}).get("checkpoint_sha256") != incumbent):
            raise ValueError("R2 continuation lost its exact checkpoint lineage or initialization")
    return [command[0], str(plan_path), str(model_path),
            *(arg for key in keys for arg in (key, supplied[key])),
            *(flag for flag, enabled in switches.items() if enabled)]


def authorize_r2_wall_time(args, ready, now, git_head):
    """Reserve one start, then permit only a resume inside its fixed wall horizon."""
    from scripts.amhf_p12.hp_r2_contract import load_run_contract

    launch = ready["launch"]
    pin = launch["r2_contract_sha256"]
    contract = load_run_contract(launch["r2_contract"], pin, data_only=False)
    model_path = Path(args.command[2]).resolve()
    marker = model_path.parent / "R2_RUN_START.json"
    if "--resume" in args.command:
        record = read(marker)
        if record.get("contract_sha256") != pin:
            raise ValueError("The existing single-run marker belongs to a different contract")
        start = datetime.fromisoformat(record["starts_at"])
        if not start.tzinfo or start > now:
            raise ValueError("The first R2 start time is invalid")
    else:
        if model_path.exists() or model_path.is_symlink():
            raise ValueError("A second fresh R2 start is not permitted")
        start = now
        write_new_grant(marker, dict(contract_sha256=pin, starts_at=start.isoformat()))
    deadline = start + timedelta(seconds=contract["max_wall_time_s"])
    remaining = int((deadline - now).total_seconds())
    if remaining <= 310:
        raise ValueError("The fixed R2 wall-time budget is exhausted")
    grant = dict(campaign="AMHF_P12", status="EFFECTIVE", scope="TEN_HOUR", starts_at=now.isoformat(),
                 deadline=deadline.isoformat(), wall_s=remaining, reserve_mib=1024, max_reservation_mib=15360,
                 authority="Explicit owner invocation for the single pinned R2 run",
                 public_commit=git_head, ready_sha256=sha(args.ready))
    write_new_grant(args.grant, grant)
    return grant


def child(manifest_file):
    spec = read(manifest_file)
    smoke = load_smoke(spec["smoke"], spec["smoke_sha256"])
    lease = read(smoke.LOCK)
    if (lease["pid"] != spec["parent_pid"] or lease["owner_nonce"] != spec["lease_nonce"]
            or sha(Path(spec["grant"])) != spec["grant_sha256"] or time() >= spec["stop_at"]):
        raise ValueError("The process has no current bound GPU lease")
    import torch

    free, total = torch.cuda.mem_get_info(0)
    inventory = smoke.gpu_inventory()
    cap = min(spec["max_reservation_mib"], total // MIB - spec["reserve_mib"],
              min(free // MIB, inventory["vram_free_mib"]) - spec["reserve_mib"])
    if torch.cuda.get_device_capability(0) != (12, 0) or cap < 256:
        raise RuntimeError("The bound SM120 GPU or required usable VRAM is unavailable")
    torch.cuda.set_per_process_memory_fraction(cap * MIB / total, 0)
    os.environ.update(P12_CUDA_LEASE="ACTIVE", P12_ACTIVE_GPU_MANIFEST=str(manifest_file),
                      P03_STOP_FILE=str(manifest_file.parent / "STOP"),
                      P03_JOB_DEADLINE_UNIX_S=str(spec["stop_at"]))
    write(manifest_file.parent / "CUDA_ADMISSION.json", {"allocation_cap_mib": cap,
          "reserve_mib": spec["reserve_mib"], "board": inventory, "torch_version": torch.__version__})
    os.chdir(ROOT)
    sys.path[:0] = [str(ROOT), str(ROOT / "src")]
    if spec.get("extra_site"):
        sys.path.append(spec["extra_site"])
    entry = ENTRIES[spec["job"]]
    sys.argv = [str(entry), *spec["command"]]
    runpy.run_path(str(entry), run_name="__main__")


def sample_process(smoke, process):
    import psutil

    board = smoke.gpu_inventory()
    # Driver releases differ on whether the temperature is integer-valued.
    sensor = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                            capture_output=True, text=True, timeout=5, check=False)
    temperatures = sensor.stdout.splitlines()
    try:
        temperature = float(temperatures[0].strip()) if temperatures else None
    except ValueError:
        temperature = None
    rss = 0
    try:
        owner = psutil.Process(process.pid)
        for member in [owner, *owner.children(recursive=True)]:
            try:
                rss += member.memory_info().rss
            except psutil.NoSuchProcess:
                continue
    except psutil.NoSuchProcess:
        pass
    return dict(time_unix=time(), board=board, temperature_C=temperature,
                worker_tree_rss_bytes=rss, system_available_ram_bytes=psutil.virtual_memory().available)


def stop_owned(process, grace_s):
    import psutil

    try:
        return process.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        pass
    try:
        owner = psutil.Process(process.pid)
        owned = [*owner.children(recursive=True), owner]
        for member in owned:
            try:
                member.terminate()
            except psutil.NoSuchProcess:
                continue
        _, survivors = psutil.wait_procs(owned, timeout=5)
        for member in survivors:
            try:
                member.kill()
            except psutil.NoSuchProcess:
                continue
    except psutil.NoSuchProcess:
        pass
    return process.wait(timeout=10)


def launch(args):
    start = monotonic()
    args.attempt = args.attempt.resolve()
    args.grant = args.grant.resolve()
    args.smoke = args.smoke.resolve()
    grant = authorize(args)
    cutoff = min(time() + min(args.wall_s, grant["wall_s"]), datetime.fromisoformat(grant["deadline"]).timestamp())
    reserve = 300 if grant["scope"] == "TEN_HOUR" else 30
    if cutoff - time() <= reserve + 10:
        raise ValueError("No useful compute window remains after checkpoint reserve")
    args.attempt.mkdir(parents=True, exist_ok=False)
    smoke = load_smoke(args.smoke, args.smoke_sha256)
    manifest = args.attempt / "PROGRAM.json"
    receipt = args.attempt / "GPU_LEASE_RECEIPT.json"
    state = dict(job=args.job, command=args.command, grant=str(args.grant), grant_sha256=sha(args.grant),
                 smoke=str(args.smoke), smoke_sha256=args.smoke_sha256, status="STARTING",
                 extra_site=None if args.extra_site is None else str(args.extra_site.resolve(strict=True)),
                 max_reservation_mib=grant["max_reservation_mib"], reserve_mib=grant["reserve_mib"],
                 stop_at=cutoff - reserve, hard_cutoff=cutoff, start_at=time())
    write(receipt, state)
    child_status = 1
    try:
        with smoke.gpu_lock():
            if time() + 10 >= state["stop_at"]:
                raise ValueError("No useful compute window remains after acquiring the GPU lease")
            lease = read(smoke.LOCK)
            state.update(parent_pid=os.getpid(), lease_nonce=lease["owner_nonce"], status="RUNNING",
                         initial=smoke.gpu_inventory())
            write(manifest, state)
            with ((args.attempt / "job.log").open("xb") as log,
                  (args.attempt / "telemetry.jsonl").open("x", encoding="utf-8", buffering=1) as monitor):
                command = [sys.executable, "-B", "-X", "utf8", __file__, "--child", str(manifest)]
                stop = args.attempt / "STOP"
                process = None
                transient = 0
                try:
                    environment = os.environ.copy()
                    if args.job == "train" and any(value == "--hp-prepared" or value.startswith("--hp-prepared=")
                                                  for value in args.command):
                        # The leased child imports Torch before the trainer runs. Bind the
                        # publisher's reconstruction threads before any BLAS import.
                        environment.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
                    if args.job == "train" and "--r2-contract" in args.command:
                        environment["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
                    process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                               env=environment)
                    state["owned_process_pid"] = process.pid
                    write(receipt, state)
                    while True:
                        try:
                            child_status = process.wait(timeout=min(10., max(0., cutoff - time())))
                            break
                        except subprocess.TimeoutExpired:
                            pass
                        if time() >= cutoff:
                            stop.touch(exist_ok=True)
                            child_status = stop_owned(process, 0.)
                            break
                        try:
                            sample = sample_process(smoke, process)
                            monitor.write(json.dumps(sample) + "\n")
                            transient = 0
                        except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                            transient += 1
                            monitor.write(json.dumps({"time_unix": time(), "telemetry_error": str(error)}) + "\n")
                            if transient >= 3:
                                stop.touch(exist_ok=True)
                            sample = None
                        if (time() >= state["stop_at"] or
                                sample is not None and sample["board"]["vram_free_mib"] < grant["reserve_mib"]):
                            stop.touch(exist_ok=True)
                except BaseException as error:
                    if process is not None:
                        grace = min(30., max(0., cutoff - time()))
                        try:
                            stop.touch(exist_ok=True)
                        except OSError as stop_error:
                            error.add_note(f"Could not request a graceful stop: {stop_error}")
                            grace = 0.
                        stop_owned(process, grace)
                    raise
                state["exit_code"] = child_status
                state["final_gpu"] = smoke.gpu_inventory()
    finally:
        state["status"] = "EXITED_VERIFY_OUTPUT" if child_status == 0 else "FAILED_OR_INTERRUPTED"
        state["elapsed_s"] = monotonic() - start
        active_error = sys.exception()
        try:
            write(receipt, state)
        except OSError as receipt_error:
            if active_error is None:
                raise
            active_error.add_note(f"Could not write the final GPU lease receipt: {receipt_error}")
    return child_status


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--child":
        child(Path(sys.argv[2]))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        for key in ("grant", "smoke", "attempt"):
            parser.add_argument(f"--{key}", type=Path, required=True)
        parser.add_argument("--smoke-sha256", required=True)
        parser.add_argument("--job", choices=tuple(ENTRIES), required=True)
        parser.add_argument("--wall-s", type=int, default=900)
        parser.add_argument("--authorize-ten-hour", action="store_true")
        parser.add_argument("--start-date", help=argparse.SUPPRESS)
        parser.add_argument("--ready", type=Path)
        parser.add_argument("--harness-status", type=Path)
        parser.add_argument("--extra-site", type=Path)
        parser.add_argument("command", nargs=argparse.REMAINDER)
        cli = parser.parse_args()
        if cli.command[:1] == ["--"]:
            cli.command = cli.command[1:]
        raise SystemExit(launch(cli))
