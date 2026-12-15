"""Exercise the real Windows process job and power guard with test workers."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
import sys
import time

import psutil
import pytest

from scripts.amhf_p12 import hp_full_supervisor as supervisor


pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows supervisor contract")


LEASE = """
from contextlib import contextmanager
import json
import os
from pathlib import Path

LOCK = Path(__file__).resolve().parents[2] / "gpu.lock"

@contextmanager
def gpu_lock():
    with LOCK.open("x", encoding="utf-8") as lock:
        json.dump({"pid": os.getpid(), "owner_nonce": "test-lease"}, lock)
    try:
        yield
    finally:
        LOCK.unlink()

def gpu_inventory():
    return {"gpu_utilization_percent": 0, "vram_free_mib": 10000}
"""

WORKER = """
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time

job = Path(sys.argv[1])
case = sys.argv[2]
attempt_id = os.environ["AMHF_FULL_ATTEMPT_ID"]
pid = os.getpid()
attempt = int(os.environ["AMHF_FULL_ATTEMPT"])


def write(name, data):
    temporary = job / ("." + name)
    temporary.write_text(json.dumps(data), encoding="utf-8")
    os.replace(temporary, job / name)


def heartbeat(phase="RUNNING", update=4, durable=4):
    write("HEARTBEAT.json", {"phase": phase, "timestamp": time.time(),
                             "update": update, "durable": durable, "pid": pid,
                             "attempt_id": attempt_id, "timeout_s": 0.4 if case == "watchdog" else 60})


def finish(status="COMPLETED", reason="TEST_FINISHED", code=0, update=4, durable=4):
    power = json.loads((job / "POWER_GUARD_RECEIPT.json").read_bytes())
    write("WORKER_RESULT.json", {"status": status, "reason": reason, "pid": pid,
                                "attempt_id": attempt_id, "attempt": attempt,
                                "update": update, "durable": durable,
                                "power_active": power["active"],
                                "lease_active": Path(os.environ["AMHF_R3_LEASE_PATH"]).is_file()})
    raise SystemExit(code)


def checkpoint(name, update, content):
    (job / name).write_bytes(content)
    return {"file": name, "update": update, "sha256": sha256(content).hexdigest()}


if case.startswith("cold-") and attempt == 1:
    assert os.environ["AMHF_FULL_RESUME"] == "0"
    update = 4 if case == "cold-lost-progress" else 0
    heartbeat("EVALUATING" if case == "cold-valid" else "STARTUP", update, 0)
    if case == "cold-ready":
        write("TRAINING_READY.json", {})
    if case == "cold-manifest":
        write("CHECKPOINT_MANIFEST.json", {})
    if case == "cold-tensor":
        (job / "anything.pt").write_bytes(b"partial")
    if case == "cold-metrics":
        (job / "TRAINING_METRICS.jsonl").write_text('{"update": 1}')
    if case == "cold-transitions":
        (job / "TRANSITIONS.jsonl").write_text('{"phase":"RUNNING","update":1,"durable":0}')
    finish("RETRYABLE_FAILURE", "TEMPORARY_IO", 2, update=update, durable=0)

if attempt == 1 or case == "cold-valid":
    assert os.environ["AMHF_FULL_RESUME"] == "0"
    if case != "success-no-checkpoint":
        current = checkpoint("last.g001.pt", 4, b"durable")
        if case in {"previous", "success-previous-only"}:
            current["previous"] = checkpoint("last.g000.pt", 3, b"previous")
            (job / current["file"]).write_bytes(b"corrupted")
        write("CHECKPOINT_MANIFEST.json", current)
else:
    assert os.environ["AMHF_FULL_RESUME"] == "1"
    if case == "previous":
        manifest = json.loads((job / "CHECKPOINT_MANIFEST.json").read_bytes())
        recovered = (job / manifest["previous"]["file"]).read_bytes()
        assert sha256(recovered).hexdigest() == manifest["previous"]["sha256"]
        write("CHECKPOINT_MANIFEST.json", checkpoint("last.g002.pt", 3, recovered))
        heartbeat(update=3, durable=3)
        finish(update=3, durable=3)
    assert (job / "last.g001.pt").read_bytes() == b"durable"

heartbeat()
if case == "success-update-mismatch":
    finish(update=5)
if case == "success-durable-mismatch":
    finish("EARLY_STOPPED", durable=3)
if case in {"external-kill", "watchdog", "deadline", "manual"} and attempt == 1:
    while True:
        stop = job / "WORKER_STOP.json"
        if stop.exists() and case in {"manual", "deadline"}:
            intent = json.loads(stop.read_bytes())
            if intent["attempt_id"] == attempt_id:
                terminal = "USER_STOPPED" if intent["reason"] == "USER_STOP" else intent["reason"]
                finish(terminal, intent["reason"])
        time.sleep(0.03)
if case == "numerical":
    finish("NUMERICAL_FAILURE", "CLOSURE_REJECTED", 2)
if case == "retry-limit" or (case == "previous" and attempt == 1):
    finish("RETRYABLE_FAILURE", "TEMPORARY_IO", 2)
finish()
"""


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    job = tmp_path / "job"
    job.mkdir()
    provider_path = tmp_path / "lease" / "nested" / "provider.py"
    provider_path.parent.mkdir(parents=True)
    provider_path.write_text(LEASE, encoding="utf-8")
    provider = {"path": str(provider_path), "sha256": sha256(provider_path.read_bytes()).hexdigest()}
    worker = tmp_path / "worker.py"
    worker.write_text(WORKER, encoding="utf-8")
    monkeypatch.setattr(supervisor, "_gpu_metrics", lambda: {"utilization.gpu": "0"})
    monkeypatch.setattr(supervisor, "_powercfg", lambda *args: {"test": list(args)})
    monkeypatch.setattr(supervisor, "POLL_S", 0.05)
    monkeypatch.setattr(supervisor, "SAMPLE_S", 0.1)
    monkeypatch.setattr(supervisor, "STOP_GRACE_S", 0.5)
    monkeypatch.setattr(supervisor, "DEADLINE_GRACE_S", 0.5)

    def launch(case, budget=20):
        return supervisor.supervise(job, provider, [sys.executable, "-u", str(worker), str(job), case],
                                   time.time() + budget)

    return job, launch


def read(path):
    return json.loads(path.read_bytes())


def wait_for_heartbeat(job, *, observed=False):
    limit = time.monotonic() + 8
    while time.monotonic() < limit:
        heartbeat = supervisor._read(job / "HEARTBEAT.json")
        history = job / "RECOVERY_HISTORY.jsonl"
        if "pid" in heartbeat and (not observed or 'WORKER_IDENTIFIED' in history.read_text()):
            return heartbeat
        time.sleep(0.04)
    pytest.fail("No heartbeat: " + repr(supervisor._read(job / "TERMINAL.json")))


def test_native_power_receipt(tmp_path):
    with supervisor._power_guard(tmp_path):
        receipt = read(tmp_path / "POWER_GUARD_RECEIPT.json")
        assert receipt["active"]
        assert receipt["previous_flags_readback"] & receipt["flags"] == receipt["flags"]
        assert receipt["flags"] & 2 == 0
    receipt = read(tmp_path / "POWER_GUARD_RECEIPT.json")
    assert receipt["released"] and not receipt["active"]
    assert receipt["released_from_flags"] & 1


def test_external_kill_restores_durable_and_refuses_double_launch(fixture):
    job, launch = fixture
    with ThreadPoolExecutor() as pool:
        running = pool.submit(launch, "external-kill")
        heartbeat = wait_for_heartbeat(job, observed=True)
        assert read(job / "POWER_GUARD_RECEIPT.json")["active"]
        with pytest.raises(RuntimeError, match="CAMPAIGN_ALREADY_SUPERVISED"):
            launch("normal")
        lease = read(job.parent / "gpu.lock")
        psutil.Process(heartbeat["pid"]).kill()
        result = running.result(timeout=12)
    assert result["status"] == "COMPLETED", result
    assert result["attempts"] == 2 and result["durable"] == 4
    assert result["worker_result"]["power_active"] and result["worker_result"]["lease_active"]
    assert lease["pid"] == os.getpid()
    assert not (job.parent / "gpu.lock").exists()
    assert read(job / "POWER_GUARD_RECEIPT.json")["released"]
    assert launch("normal") == result
    history = [json.loads(line) for line in (job / "RECOVERY_HISTORY.jsonl").read_text().splitlines()]
    died = next(event for event in history if event["event"] == "WORKER_EXITED")
    assert died["reason"] == "WORKER_DISAPPEARED"
    assert died["observed_worker_pid"] == heartbeat["pid"]


@pytest.mark.parametrize(("scenario", "expected_status", "attempts"), [
    ("normal", "COMPLETED", 1),
    ("watchdog", "COMPLETED", 2),
    ("previous", "COMPLETED", 2),
    ("numerical", "NUMERICAL_FAILURE", 1),
    ("retry-limit", "UNRECOVERABLE_FAILURE", 4),
    ("deadline", "TIME_BUDGET_EXHAUSTED", 1),
])
def test_supervisor_policy(fixture, scenario, expected_status, attempts):
    job, launch = fixture
    result = launch(scenario, budget=2.0 if scenario == "deadline" else 20)
    assert result["status"] == expected_status, result
    assert result["attempts"] == attempts, result
    assert not (job.parent / "gpu.lock").exists()
    assert read(job / "POWER_GUARD_RECEIPT.json")["released"]
    if scenario == "deadline":
        assert result["timestamp"] - result["deadline"] < 1
    if scenario == "retry-limit":
        assert result["reason"] == "TECHNICAL_RETRY_LIMIT"
    if scenario == "previous":
        assert not result["checkpoint"]["previous"] and result["durable"] == 3
        assert result["checkpoint"]["file"] == "last.g002.pt"
        history = (job / "RECOVERY_HISTORY.jsonl").read_text()
        assert '"previous": true' in history
    if scenario == "watchdog":
        history = (job / "RECOVERY_HISTORY.jsonl").read_text()
        assert "WATCHDOG_CONFIRMED" in history and "WORKER_FORCE_STOP" in history


def test_manual_stop(fixture):
    job, launch = fixture
    with ThreadPoolExecutor() as pool:
        running = pool.submit(launch, "manual")
        wait_for_heartbeat(job)
        (job / "STOP").touch()
        result = running.result(timeout=5)
    assert result["status"] == "USER_STOPPED", result
    assert result["attempts"] == 1
    assert read(job / "WORKER_STOP.json")["reason"] == "USER_STOP"
    assert read(job / "POWER_GUARD_RECEIPT.json")["released"]


def test_foreign_lease_never_removed(fixture):
    job, launch = fixture
    foreign = job.parent / "gpu.lock"
    foreign.write_bytes(b"foreign lease")
    result = launch("normal")
    assert result["status"] == "UNRECOVERABLE_FAILURE", result
    assert result["attempts"] == 0
    assert foreign.read_bytes() == b"foreign lease"
    assert read(job / "POWER_GUARD_RECEIPT.json")["released"]


@pytest.mark.parametrize(("scenario", "reason"), [
    ("success-no-checkpoint", "SUCCESS_WITHOUT_VERIFIED_CURRENT_CHECKPOINT"),
    ("success-previous-only", "SUCCESS_WITHOUT_VERIFIED_CURRENT_CHECKPOINT"),
    ("success-update-mismatch", "SUCCESS_CHECKPOINT_COUNTER_MISMATCH"),
    ("success-durable-mismatch", "SUCCESS_CHECKPOINT_COUNTER_MISMATCH"),
])
def test_success_requires_current_matching_checkpoint(fixture, scenario, reason):
    _, launch = fixture
    result = launch(scenario)
    assert result["status"] == "UNRECOVERABLE_FAILURE", result
    assert result["reason"] == reason
    assert result["attempts"] == 1


@pytest.mark.parametrize("scenario", [
    "cold-ready", "cold-manifest", "cold-tensor", "cold-metrics", "cold-transitions",
    "cold-lost-progress",
])
def test_cold_restart_refuses_training_evidence(fixture, scenario):
    _, launch = fixture
    result = launch(scenario)
    assert result["status"] == "UNRECOVERABLE_FAILURE", result
    assert result["reason"] == "NO_VERIFIED_RECOVERY_CHECKPOINT"
    assert result["attempts"] == 1


def test_cold_retry_before_first_checkpoint(fixture):
    job, launch = fixture
    result = launch("cold-valid")
    assert result["status"] == "COMPLETED", result
    assert result["attempts"] == 2
    assert result["durable"] == result["update"] == 4
    history = [json.loads(line) for line in (job / "RECOVERY_HISTORY.jsonl").read_text().splitlines()]
    assert any(event.get("recovery") == "VERIFIED_INITIAL_SETUP" for event in history)
    assert [event["resume"] for event in history if event["event"] == "WORKER_STARTED"] == [False, False]
