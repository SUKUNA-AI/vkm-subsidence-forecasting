"""Process-owned Windows control loop for the authorized AMHF FULL campaign."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
from contextlib import contextmanager, ExitStack
from hashlib import file_digest, sha256
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from uuid import uuid4

import psutil


TERMINAL = {
    "COMPLETED", "TIME_BUDGET_EXHAUSTED", "EARLY_STOPPED", "USER_STOPPED",
    "NUMERICAL_FAILURE", "UNRECOVERABLE_FAILURE",
}
SUCCESS = {"COMPLETED", "EARLY_STOPPED"}
RETRYABLE = {"CUDA_OOM", "TEMPORARY_IO", "TEMPORARY_CUDA", "WATCHDOG_TIMEOUT",
             "WORKER_DISAPPEARED"}
POLL_S = 1.0
SAMPLE_S = 30.0
STARTUP_S = 900.0
STOP_GRACE_S = 30.0
DEADLINE_GRACE_S = 10.0
MAX_PHASE_S = 900.0
MAX_RETRIES = 3
STABLE_UPDATES = 32
GPU_FLOOR_MIB = 9216
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _sha(path):
    with open(path, "rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _read(path):
    try:
        value = json.loads(path.read_bytes())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def _write(path, value):
    body = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(body)
            stream.flush()
            os.fsync(stream.fileno())
        for retry in range(5):
            try:
                os.replace(temporary, path)
                return
            except PermissionError:
                if retry == 4:
                    raise
                time.sleep(0.02 * (retry + 1))
    finally:
        Path(temporary).unlink(missing_ok=True)


def _append(path, value):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def _native(name, result, *arguments):
    call = getattr(ctypes.WinDLL("kernel32", use_last_error=True), name)
    call.restype = result
    call.argtypes = arguments
    return call


def _powercfg(*args):
    try:
        result = subprocess.run(
            ["powercfg", *args], capture_output=True,
            encoding=f"cp{_native('GetOEMCP', wintypes.UINT)()}", errors="replace",
            timeout=4, creationflags=_NO_WINDOW, check=False,
        )
        return {"exit_code": result.returncode, "output": (result.stdout + result.stderr).strip()}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"error": type(error).__name__}


@contextmanager
def _power_guard(job):
    if os.name != "nt":
        raise RuntimeError("WINDOWS_POWER_GUARD_REQUIRED")
    continuous = 0x80000000
    flags = continuous | 0x00000001  # ES_SYSTEM_REQUIRED, without ES_DISPLAY_REQUIRED.
    set_state = _native("SetThreadExecutionState", wintypes.DWORD, wintypes.DWORD)
    previous = set_state(flags)
    receipt = {"pid": os.getpid(), "method": "SetThreadExecutionState", "flags": flags,
               "acquired_at": time.time(), "previous_flags": previous, "active": False}
    observed = 0
    try:
        observed = set_state(flags) if previous else 0
        receipt.update(previous_flags_readback=observed, active=bool(observed & 1))
        if not receipt["active"]:
            raise RuntimeError("POWER_REQUEST_NOT_VERIFIED")
        receipt["active_scheme"] = _powercfg("/getactivescheme")
        receipt["sleep_settings"] = _powercfg("/query", "SCHEME_CURRENT", "SUB_SLEEP")
        receipt["requests"] = _powercfg("/requests")
        _write(job / "POWER_GUARD_RECEIPT.json", receipt)
        yield
    finally:
        released_from = set_state(previous | continuous) if previous else 0
        receipt.update(active=False, released_at=time.time(), released_from_flags=released_from,
                       released=bool(released_from & 1))
        _write(job / "POWER_GUARD_RECEIPT.json", receipt)
        if observed and not receipt["released"]:
            raise RuntimeError("POWER_REQUEST_RELEASE_FAILED")


@contextmanager
def _campaign_lock(job):
    # Keep the byte and its pathname stable across owner processes. The OS releases
    # the byte-range lock if the supervisor crashes.
    path = job / "SUPERVISOR.lock"
    with path.open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError("CAMPAIGN_ALREADY_SUPERVISED") from error
        else:
            import fcntl
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise RuntimeError("CAMPAIGN_ALREADY_SUPERVISED") from error
        yield


def _lease_provider(provider):
    path = Path(provider["path"]).resolve(strict=True)
    source = path.read_bytes()
    if sha256(source).hexdigest() != provider["sha256"]:
        raise RuntimeError("GPU_LEASE_PROVIDER_HASH_MISMATCH")
    spec = importlib.util.spec_from_file_location("amhf_full_lease", path)
    module = importlib.util.module_from_spec(spec)
    exec(compile(source, str(path), "exec"), module.__dict__)
    if Path(module.LOCK).resolve() != path.parents[2] / "gpu.lock":
        raise RuntimeError("GPU_LEASE_PROVIDER_LOCK_PATH_MISMATCH")
    return module


class _BasicLimits(ctypes.Structure):
    _fields_ = [
        ("ProcessTimeLimit", ctypes.c_longlong), ("JobTimeLimit", ctypes.c_longlong),
        ("LimitFlags", wintypes.DWORD), ("MinWorkingSet", ctypes.c_size_t),
        ("MaxWorkingSet", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _ExtendedLimits(ctypes.Structure):
    _fields_ = [("Basic", _BasicLimits), ("IoCounters", ctypes.c_ulonglong * 6),
                ("MemoryLimits", ctypes.c_size_t * 4)]


class _Accounting(ctypes.Structure):
    _fields_ = [("Times", ctypes.c_longlong * 4), ("TotalPageFaultCount", wintypes.DWORD),
                ("TotalProcesses", wintypes.DWORD), ("ActiveProcesses", wintypes.DWORD),
                ("TotalTerminatedProcesses", wintypes.DWORD)]


class _ProcessJob:
    """Own the whole process tree, including the Windows venv launcher."""
    def __init__(self):
        handle = wintypes.HANDLE
        dword = wintypes.DWORD
        pointer = wintypes.LPVOID
        boolean = wintypes.BOOL
        self.close_handle = _native("CloseHandle", boolean, handle)
        self.assign = _native("AssignProcessToJobObject", boolean, handle, handle)
        self.query = _native("QueryInformationJobObject", boolean, handle, ctypes.c_int,
                             pointer, dword, pointer)
        self.terminate = _native("TerminateJobObject", boolean, handle, wintypes.UINT)
        self.open_process = _native("OpenProcess", handle, dword, boolean, dword)
        self.is_member = _native("IsProcessInJob", boolean, handle, handle, ctypes.POINTER(boolean))
        self.handle = _native("CreateJobObjectW", handle, pointer, wintypes.LPCWSTR)(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        limits = _ExtendedLimits()
        limits.Basic.LimitFlags = 0x00002000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        configure = _native("SetInformationJobObject", boolean, handle, ctypes.c_int, pointer, dword)
        if not configure(self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            error = ctypes.WinError(ctypes.get_last_error())
            self.close()
            raise error

    def start(self, command, **kwargs):
        process = subprocess.Popen(command, creationflags=_NO_WINDOW | 0x00000004, **kwargs)
        try:
            if not self.assign(self.handle, int(process._handle)):
                raise ctypes.WinError(ctypes.get_last_error())
            # Popen closes the primary thread handle. A suspended process has just
            # one thread and cannot spawn children before being assigned to the job.
            launcher = psutil.Process(process.pid)
            self.launcher_created_at = launcher.create_time()
            [primary] = launcher.threads()
            open_thread = _native("OpenThread", wintypes.HANDLE, wintypes.DWORD,
                                  wintypes.BOOL, wintypes.DWORD)
            resume = _native("ResumeThread", wintypes.DWORD, wintypes.HANDLE)
            thread = open_thread(0x0002, False, primary.id)
            if not thread:
                raise ctypes.WinError(ctypes.get_last_error())
            try:
                if resume(thread) != 1:
                    raise RuntimeError("WORKER_PRIMARY_THREAD_RESUME_FAILED")
            finally:
                self.close_handle(thread)
        except BaseException:
            process.kill()
            process.wait(timeout=10)
            raise
        return process

    def contains(self, pid):
        process = self.open_process(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not process:
            return False
        member = wintypes.BOOL()
        try:
            return bool(self.is_member(process, self.handle, ctypes.byref(member)) and member.value)
        finally:
            self.close_handle(process)

    def alive(self):
        accounting = _Accounting()
        if not self.query(self.handle, 1, ctypes.byref(accounting), ctypes.sizeof(accounting), None):
            raise ctypes.WinError(ctypes.get_last_error())
        return bool(accounting.ActiveProcesses)

    def kill(self):
        if self.alive() and not self.terminate(self.handle, 1):
            raise ctypes.WinError(ctypes.get_last_error())

    def close(self):
        self.close_handle(self.handle)


def _gpu_metrics():
    # Unsupported sensors are reported as N/A by nvidia-smi.
    fields = ("utilization.gpu", "memory.used", "memory.free", "temperature.gpu",
              "clocks.current.sm", "clocks.current.memory", "clocks_event_reasons.active")
    try:
        result = subprocess.run(
            ["nvidia-smi", "--id=0", f"--query-gpu={','.join(fields)}",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, errors="replace", timeout=2,
            creationflags=_NO_WINDOW, check=True,
        )
        return dict(zip(fields, (value.strip() for value in result.stdout.split(",")), strict=True))
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        return {"status": "UNAVAILABLE", "reason": type(error).__name__}


def _resources(job, pid):
    cpu_freq = psutil.cpu_freq()
    sample = {"timestamp": time.time(), "pid": pid, "cpu_percent": psutil.cpu_percent(),
              "cpu_frequency_mhz": cpu_freq.current if cpu_freq else None,
              "ram_available_bytes": psutil.virtual_memory().available,
              "disk_free_bytes": shutil.disk_usage(job).free,
              "gpu": _gpu_metrics()}
    try:
        process = psutil.Process(pid)
        with process.oneshot():
            cpu = process.cpu_times()
            io = process.io_counters()
            sample.update(process_created_at=process.create_time(), process_state=process.status(),
                          process_cpu_seconds=cpu.user + cpu.system,
                          process_rss_bytes=process.memory_info().rss,
                          process_read_bytes=io.read_bytes, process_write_bytes=io.write_bytes)
    except psutil.Error as error:
        sample["process_probe"] = type(error).__name__
    return sample


def _checkpoint(job, *, verify=False):
    manifest = _read(job / "CHECKPOINT_MANIFEST.json")
    for item in (manifest, manifest.get("previous")):
        if not isinstance(item, dict):
            continue
        name, update, digest = (item.get(key) for key in ("file", "update", "sha256"))
        if (not isinstance(name, str) or Path(name).name != name or ":" in name or
                type(update) is not int or update < 0 or not isinstance(digest, str) or len(digest) != 64):
            continue
        path = job / name
        try:
            if path.resolve(strict=True).parent == job and path.is_file() and (not verify or _sha(path) == digest):
                return {"file": name, "update": update, "sha256": digest,
                        "verified": verify, "previous": item is not manifest}
        except OSError:
            continue
    return None


_COLD_PHASES = {"STARTUP", "PREPARING", "PREFLIGHT", "PREPARING_DATA", "EVALUATING"}
_COLD_CONTROL_FILES = {
    "LAUNCH.json", "CAMPAIGN_CONTRACT.json", "OWNER_AUTHORIZATION.json", "RESUME.json",
    "SUPERVISOR.lock", "SUPERVISOR_STATE.json", "POWER_GUARD_RECEIPT.json",
    "RECOVERY_HISTORY.jsonl", "RESOURCE_METRICS.jsonl", "WORKER_STOP.json",
    "HEARTBEAT.json", "WORKER_RESULT.json", "TRANSITIONS.jsonl", "ENVIRONMENT.json", "ERRORS.jsonl",
}


def _cold_start_safe(job, attempt, heartbeat, worker):
    """Fail closed on any sign that this campaign left initial setup."""
    def setup_tick(tick):
        return (tick.get("phase") in _COLD_PHASES
                and all(type(tick.get(key)) is int and tick[key] == 0 for key in ("update", "durable")))

    def fail_scan(error):
        raise error

    if heartbeat and not setup_tick(heartbeat):
        return False
    if worker and not all(type(worker.get(key)) is int and worker[key] == 0 for key in ("update", "durable")):
        return False
    allowed = _COLD_CONTROL_FILES | {f"worker-{i:03d}.log" for i in range(1, attempt + 1)}
    try:
        # Temporary checkpoint files and unfamiliar artifacts also veto a cold start.
        for item in job.iterdir():
            if item.is_symlink() or item.is_junction():
                return False
            if item.is_file() and item.name in allowed:
                continue
            if not (item.is_dir() and item.name in {"inductor", "nvtmp"}):
                return False
            for folder, directories, files in item.walk(on_error=fail_scan):
                if any((folder / name).is_junction() or (folder / name).is_symlink()
                       for name in (*directories, *files)):
                    return False
                if any(name.lower().endswith(".pt") for name in (*directories, *files)):
                    return False
        path = job / "HEARTBEAT.json"
        if path.exists() and not setup_tick(_read(path)):
            return False
        path = job / "WORKER_RESULT.json"
        if path.exists():
            receipt = _read(path)
            if not all(type(receipt.get(key)) is int and receipt[key] == 0 for key in ("update", "durable")):
                return False
        path = job / "TRANSITIONS.jsonl"
        if path.exists():
            with path.open(encoding="utf-8") as stream:
                if not all(setup_tick(json.loads(line)) for line in stream):
                    return False
        path = job / "RESOURCE_METRICS.jsonl"
        if path.exists():
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    sample = json.loads(line)
                    if all(sample.get(key) is None for key in ("phase", "update", "durable")):
                        continue
                    if not setup_tick(sample):
                        return False
    except (OSError, ValueError, AttributeError):
        return False
    return True


def _identity(receipt, attempt_id):
    return receipt.get("attempt_id") == attempt_id and type(receipt.get("pid")) is int and receipt["pid"] > 0


def _heartbeat(job, attempt_id, tree, started):
    heartbeat = _read(job / "HEARTBEAT.json")
    if not _identity(heartbeat, attempt_id) or not tree.contains(heartbeat["pid"]):
        return {}
    try:
        heartbeat["process_created_at"] = psutil.Process(heartbeat["pid"]).create_time()
    except psutil.Error:
        return {}
    if heartbeat["process_created_at"] < started - 2:
        return {}
    timestamp = heartbeat.get("timestamp")
    if (type(timestamp) not in (int, float) or not math.isfinite(timestamp)
            or not started <= timestamp <= time.time() + 2):
        return {}
    for key in ("update", "durable"):
        if type(heartbeat.get(key)) is not int or heartbeat[key] < 0:
            return {}
    timeout = heartbeat.get("timeout_s")
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        return {}
    return heartbeat


def _worker_result(job, attempt_id, seen_pid, exit_code, log):
    receipt = _read(job / "WORKER_RESULT.json")
    if _identity(receipt, attempt_id) and (seen_pid is None or receipt["pid"] == seen_pid):
        status, reason = receipt.get("status"), receipt.get("reason")
        if status in TERMINAL and isinstance(reason, str):
            if exit_code != 0 and status in SUCCESS:
                return "UNRECOVERABLE_FAILURE", "SUCCESS_RECEIPT_WITH_NONZERO_EXIT", receipt
            return status, reason, receipt
        if status == "RETRYABLE_FAILURE" and reason in RETRYABLE:
            return status, reason, receipt
        return "UNRECOVERABLE_FAILURE", "UNKNOWN_WORKER_RESULT", receipt
    if exit_code:
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 8192))
            tail = stream.read()
        if b"Traceback (most recent call last):" not in tail:
            return "RETRYABLE_FAILURE", "WORKER_DISAPPEARED", {}
    return "UNRECOVERABLE_FAILURE", "MISSING_VALID_WORKER_RESULT", {}


class _Campaign:
    def __init__(self, job, deadline, initial_update=0):
        self.initial_update = initial_update
        self.job = job
        self.deadline = deadline
        self.monotonic_deadline = time.monotonic() + (deadline - time.time())
        self.attempt = 0
        self.state = {}

    def remaining(self):
        return min(self.deadline - time.time(), self.monotonic_deadline - time.monotonic())

    def event(self, event, **details):
        _append(self.job / "RECOVERY_HISTORY.jsonl",
                {"event": event, "timestamp": time.time(), "attempt": self.attempt, **details})

    def transition(self, status, reason, **details):
        self.state = {"status": status, "reason": reason, "timestamp": time.time(),
                      "supervisor_pid": os.getpid(), "attempt": self.attempt,
                      "deadline": self.deadline, **details}
        _write(self.job / "SUPERVISOR_STATE.json", self.state)
        self.event("STATE", **{key: value for key, value in self.state.items()
                              if key not in {"attempt", "timestamp"}})

    def stop_request(self, attempt_id, reason):
        _write(self.job / "WORKER_STOP.json",
               {"attempt_id": attempt_id, "reason": reason, "timestamp": time.time()})
        self.event("WORKER_STOP_REQUESTED", attempt_id=attempt_id, reason=reason,
                   artifact="WORKER_STOP.json")

    def attempt_worker(self, command, provider, lease, ownership, resume):
        self.attempt += 1
        attempt_id = uuid4().hex
        log = self.job / f"worker-{self.attempt:03d}.log"
        if (_sha(provider["path"]) != provider["sha256"]
                or _read(Path(lease.LOCK)) != ownership or ownership.get("pid") != os.getpid()):
            raise RuntimeError("GPU_LEASE_OWNERSHIP_CHANGED")
        env = dict(os.environ, AMHF_FULL_ATTEMPT=str(self.attempt), AMHF_FULL_ATTEMPT_ID=attempt_id,
                   AMHF_FULL_RESUME=str(int(resume)), AMHF_FULL_DEADLINE=str(self.deadline),
                   AMHF_R3_LEASE_PID=str(os.getpid()), AMHF_R3_LEASE_PATH=str(lease.LOCK),
                   CUBLAS_WORKSPACE_CONFIG=":4096:8", MKL_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                   TORCHINDUCTOR_CACHE_DIR=str(self.job / "inductor"),
                   CUDA_CACHE_PATH=str(self.job / "nvtmp"), TEMP=str(self.job), TMP=str(self.job),
                   PYTHONDONTWRITEBYTECODE="1")
        self.transition("RESUMING" if resume else "RUNNING", "LAUNCHING_WORKER",
                        artifact=log.name, attempt_id=attempt_id)
        started = time.time()
        process = None
        tree = _ProcessJob()
        try:
            with log.open("xb") as stream:
                process = tree.start(command, env=env, stdin=subprocess.DEVNULL,
                                     stdout=stream, stderr=subprocess.STDOUT)
            self.event("WORKER_STARTED", launcher_pid=process.pid, attempt_id=attempt_id,
                       artifact=log.name, started_at=started, resume=resume,
                       launcher_created_at=tree.launcher_created_at)
            heartbeat, stop_reason = self.monitor(tree, process, attempt_id, started, log.name)
        finally:
            try:
                tree.kill()
                if process is not None:
                    process.wait(timeout=10)
                timeout = time.monotonic() + 10
                while tree.alive():
                    if time.monotonic() >= timeout:
                        raise RuntimeError("WORKER_TREE_DID_NOT_EXIT")
                    time.sleep(0.02)
            finally:
                tree.close()

        status, reason, receipt = _worker_result(self.job, attempt_id, heartbeat.get("pid"),
                                                 process.returncode, log)
        if status != "NUMERICAL_FAILURE" and not receipt:
            if stop_reason == "USER_STOP":
                status, reason = "USER_STOPPED", "USER_STOP"
            elif stop_reason == "TIME_BUDGET_EXHAUSTED":
                status, reason = "TIME_BUDGET_EXHAUSTED", stop_reason
            elif stop_reason == "WATCHDOG_TIMEOUT":
                status, reason = "RETRYABLE_FAILURE", stop_reason
        self.event("WORKER_EXITED", artifact=log.name, attempt_id=attempt_id,
                   launcher_pid=process.pid, worker_pid=heartbeat.get("pid", receipt.get("pid")),
                   observed_worker_pid=heartbeat.get("pid"), exit_code=process.returncode,
                   status=status, reason=reason, stop_requested=stop_reason,
                   result_artifact="WORKER_RESULT.json" if receipt else None)
        return status, reason, process.returncode, heartbeat, receipt

    def monitor(self, tree, process, attempt_id, started, artifact):
        progress_at = time.monotonic()
        progress = None
        last_heartbeat = {}
        worker_identity = None
        activity_confirmed = False
        suspicion = None
        stop_reason = None
        stop_at = None
        sample_at = progress_at
        while tree.alive():
            now = time.monotonic()
            remaining = self.remaining()
            if remaining <= 0:
                return last_heartbeat, stop_reason or "TIME_BUDGET_EXHAUSTED"
            heartbeat = _heartbeat(self.job, attempt_id, tree, started)
            if heartbeat:
                identity = (heartbeat["pid"], heartbeat["process_created_at"])
                if worker_identity is None:
                    worker_identity = identity
                    self.event("WORKER_IDENTIFIED", attempt_id=attempt_id, pid=identity[0],
                               process_created_at=identity[1], artifact="HEARTBEAT.json")
                if identity != worker_identity:
                    heartbeat = {}
            if heartbeat and heartbeat["timestamp"] >= last_heartbeat.get("timestamp", 0):
                last_heartbeat = heartbeat
                phase = str(heartbeat.get("phase", "RUNNING")).upper()
                checkpoint = _checkpoint(self.job)
                operation = heartbeat.get("operator", heartbeat.get("group"))
                signature = (phase, heartbeat["update"], heartbeat["durable"], operation)
                if signature != progress:
                    progress, progress_at, suspicion = signature, now, None
                    activity_confirmed = False
                    status = {"CHECKPOINT": "CHECKPOINTING", "CHECKPOINTING": "CHECKPOINTING",
                              "EVALUATION": "EVALUATING", "EVALUATING": "EVALUATING"}.get(phase, "RUNNING")
                    if self.state.get("status") != status:
                        self.transition(status, phase, artifact="HEARTBEAT.json",
                                        launcher_pid=process.pid, worker_pid=heartbeat["pid"],
                                        checkpoint=checkpoint)

            desired_stop = None
            if (self.job / "STOP").exists():
                desired_stop = "USER_STOP"
            elif remaining <= DEADLINE_GRACE_S:
                desired_stop = "TIME_BUDGET_EXHAUSTED"
            if desired_stop is not None and stop_reason != desired_stop:
                stop_reason, stop_at = desired_stop, now
                self.stop_request(attempt_id, stop_reason)

            limit = min(last_heartbeat.get("timeout_s", STARTUP_S), MAX_PHASE_S)
            stale = (now - progress_at >= limit or
                     (last_heartbeat and time.time() - last_heartbeat["timestamp"] >= limit))
            if stop_reason is None and stale and suspicion is None and remaining > 2:
                suspicion = _resources(self.job, last_heartbeat.get("pid", process.pid))
                self.event("WATCHDOG_SUSPECTED", artifact=artifact,
                           attempt_id=attempt_id, heartbeat=last_heartbeat, sample=suspicion)
            elif stop_reason is None and stale and remaining > 2:
                latest = _resources(self.job, last_heartbeat.get("pid", process.pid))
                cpu_io_active = any(latest.get(key, 0) > suspicion.get(key, 0)
                                    for key in ("process_cpu_seconds", "process_read_bytes",
                                                "process_write_bytes"))
                gpu_active = latest["gpu"].get("utilization.gpu", "0") not in {"0", "N/A"}
                if not activity_confirmed and (cpu_io_active or gpu_active):
                    self.event("WATCHDOG_ACTIVITY_GRACE", artifact=artifact, attempt_id=attempt_id,
                               cpu_io_active=cpu_io_active, gpu_active=gpu_active, sample=latest)
                    activity_confirmed, suspicion = True, latest
                else:
                    self.event("WATCHDOG_CONFIRMED", artifact=artifact, attempt_id=attempt_id,
                               heartbeat=last_heartbeat, first_sample=suspicion, second_sample=latest)
                    stop_reason, stop_at = "WATCHDOG_TIMEOUT", time.monotonic()
                    self.stop_request(attempt_id, stop_reason)

            if stop_at is not None and now - stop_at >= STOP_GRACE_S:
                self.event("WORKER_FORCE_STOP", artifact=artifact, reason=stop_reason,
                           attempt_id=attempt_id)
                return last_heartbeat, stop_reason
            if now >= sample_at and remaining > 3 and stop_reason is None:
                last_sample = _resources(self.job, last_heartbeat.get("pid", process.pid))
                _append(self.job / "RESOURCE_METRICS.jsonl",
                        dict(last_sample, attempt=self.attempt, remaining_s=max(self.remaining(), 0),
                             update=last_heartbeat.get("update"), durable=last_heartbeat.get("durable"),
                             phase=last_heartbeat.get("phase")))
                checkpoint = _checkpoint(self.job)
                self.state.update(
                    last_observed_at=time.time(), heartbeat=last_heartbeat, resources=last_sample,
                    checkpoint=checkpoint, remaining_s=max(self.remaining(), 0),
                )
                _write(self.job / "SUPERVISOR_STATE.json", self.state)
                sample_at = time.monotonic() + SAMPLE_S
            time.sleep(min(POLL_S, max(0, self.remaining())))
        return last_heartbeat, stop_reason

    def run(self, provider, command):
        self.transition("PREPARING", "CAMPAIGN_SUPERVISOR_STARTED")
        if (self.job / "STOP").exists():
            return {"status": "USER_STOPPED", "reason": "USER_STOP_BEFORE_LAUNCH"}
        if self.remaining() <= DEADLINE_GRACE_S:
            return {"status": "TIME_BUDGET_EXHAUSTED", "reason": "INSUFFICIENT_TIME_TO_LAUNCH"}
        self.transition("PREFLIGHT", "ACQUIRING_POWER_AND_GPU_LEASE",
                        artifacts=["POWER_GUARD_RECEIPT.json", "RECOVERY_HISTORY.jsonl"])
        lease = _lease_provider(provider)
        with ExitStack() as stack:
            stack.enter_context(_power_guard(self.job))
            stack.enter_context(lease.gpu_lock())
            ownership = _read(Path(lease.LOCK))
            if ownership.get("pid") != os.getpid() or not ownership.get("owner_nonce"):
                raise RuntimeError("GPU_LEASE_OWNERSHIP_NOT_VERIFIED")
            gpu = lease.gpu_inventory()
            self.event("GPU_PREFLIGHT", gpu=gpu, disk_free_bytes=shutil.disk_usage(self.job).free,
                       ram_available_bytes=psutil.virtual_memory().available)
            if gpu["gpu_utilization_percent"] >= 80 or gpu["vram_free_mib"] < GPU_FLOOR_MIB:
                raise RuntimeError("BUSY_OR_INSUFFICIENT_GPU")
            self.transition("READY", "POWER_AND_GPU_LEASE_VERIFIED", artifact="POWER_GUARD_RECEIPT.json")
            return self.train(command, provider, lease, ownership)

    def train(self, command, provider, lease, ownership):
        retries = 0
        base_update = self.initial_update
        resume = False
        details = {}
        while True:
            if (self.job / "STOP").exists():
                return dict(details, status="USER_STOPPED", reason="USER_STOP_BEFORE_ATTEMPT")
            if self.remaining() <= DEADLINE_GRACE_S:
                return dict(details, status="TIME_BUDGET_EXHAUSTED", reason="INSUFFICIENT_TIME_TO_LAUNCH")
            if self.attempt and not resume and not _cold_start_safe(self.job, self.attempt, heartbeat, worker):
                return dict(details, status="UNRECOVERABLE_FAILURE", reason="COLD_RETRY_STATE_CHANGED")
            status, reason, rc, heartbeat, worker = self.attempt_worker(
                command, provider, lease, ownership, resume=resume,
            )
            recovering = status == "RETRYABLE_FAILURE"
            checkpoint = _checkpoint(self.job, verify=True)
            details = {"exit_code": rc, "update": heartbeat.get("update"),
                       "durable": checkpoint["update"] if checkpoint else None,
                       "checkpoint": checkpoint, "worker_result": worker}
            if status in SUCCESS:
                if checkpoint is None or checkpoint["previous"]:
                    return dict(details, status="UNRECOVERABLE_FAILURE",
                                reason="SUCCESS_WITHOUT_VERIFIED_CURRENT_CHECKPOINT")
                if not all(type(worker.get(key)) is int and worker[key] == checkpoint["update"]
                           for key in ("update", "durable")):
                    return dict(details, status="UNRECOVERABLE_FAILURE",
                                reason="SUCCESS_CHECKPOINT_COUNTER_MISMATCH")
                details["update"] = worker["update"]
            if not recovering:
                return dict(details, status=status, reason=reason)
            if (self.job / "STOP").exists():
                return dict(details, status="USER_STOPPED", reason="USER_STOP_AFTER_WORKER_EXIT")
            if self.remaining() <= DEADLINE_GRACE_S:
                return dict(details, status="TIME_BUDGET_EXHAUSTED", reason="INSUFFICIENT_TIME_TO_RECOVER")
            if checkpoint is None and (resume or not _cold_start_safe(
                    self.job, self.attempt, heartbeat, worker)):
                return dict(details, status="UNRECOVERABLE_FAILURE", reason="NO_VERIFIED_RECOVERY_CHECKPOINT",
                            worker_failure_reason=reason)
            if (checkpoint is not None and not checkpoint["previous"]
                    and checkpoint["update"] >= base_update + STABLE_UPDATES):
                retries = 0
            if retries >= MAX_RETRIES:
                return dict(details, status="UNRECOVERABLE_FAILURE", reason="TECHNICAL_RETRY_LIMIT",
                            worker_failure_reason=reason)
            resume = checkpoint is not None
            if resume:
                base_update = checkpoint["update"]
            retries += 1
            self.transition("RECOVERING", reason, checkpoint=checkpoint, retry=retries,
                            recovery="VERIFIED_CHECKPOINT" if resume else "VERIFIED_INITIAL_SETUP",
                            artifact="CHECKPOINT_MANIFEST.json" if resume else "RECOVERY_HISTORY.jsonl")
            until = time.monotonic() + min(2 ** (retries - 1), self.remaining())
            while time.monotonic() < until and not (self.job / "STOP").exists():
                time.sleep(min(POLL_S, max(0, until - time.monotonic())))


def supervise(job: Path, provider: dict, command: list[str], deadline: float, *, initial_update=0) -> dict:
    """Run one authorized job; return its terminal receipt after releasing resources.

    The caller authenticates the immutable campaign inputs. The worker validates
    them on resume, recovers its checkpoint and owns all training/evaluation state.
    Only that worker writes HEARTBEAT.json, CHECKPOINT_MANIFEST.json and
    WORKER_RESULT.json. On abrupt supervisor death Windows releases its process
    job and power request. An existing incomplete supervisor state requires
    diagnosis before another supervisor may enter the same job directory.
    """
    if type(deadline) not in (int, float) or not math.isfinite(deadline) or not command:
        raise ValueError("Invalid training command or deadline")
    job = job.resolve(strict=True)
    if not job.is_dir():
        raise ValueError("Campaign directory required")
    with _campaign_lock(job):
        terminal = _read(job / "TERMINAL.json")
        if terminal.get("status") in TERMINAL:
            return terminal
        if any((job / name).exists() for name in ("TERMINAL.json", "SUPERVISOR_STATE.json",
                                                  "RECOVERY_HISTORY.jsonl", "WORKER_RESULT.json",
                                                  "HEARTBEAT.json", "CHECKPOINT_MANIFEST.json")):
            raise RuntimeError("SUPERVISOR_REENTRY_REQUIRES_DIAGNOSIS")
        campaign = _Campaign(job, deadline, initial_update)
        try:
            terminal = campaign.run(provider, command)
        except KeyboardInterrupt:
            terminal = {"status": "USER_STOPPED", "reason": "SUPERVISOR_INTERRUPTED"}
        except Exception as error:
            terminal = {"status": "UNRECOVERABLE_FAILURE", "reason": str(error),
                        "error_type": type(error).__name__}
        terminal.update(timestamp=time.time(), deadline=deadline, attempts=campaign.attempt)
        campaign.transition(terminal["status"], terminal["reason"], artifact="TERMINAL.json",
                            update=terminal.get("update"), durable=terminal.get("durable"),
                            checkpoint=terminal.get("checkpoint"))
        _write(job / "TERMINAL.json", terminal)
        return terminal
