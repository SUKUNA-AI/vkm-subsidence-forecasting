"""CPU qualification of the readiness binding and GPU child ownership."""

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.amhf_p12 import gpu_session as session


def make_ready(tmp_path):
    weights = tmp_path / "approved.pt"
    weights.write_bytes(b"approved weights")
    incumbent = tmp_path / "approved.json"
    record = dict(status="FROZEN_P12_INCUMBENT", policy="p12-full-dev", checkpoint_sha256=session.sha(weights),
                  source_optimizer_step=6656, plan_sha256="plan", bank_sha256="bank", development={"task_count": 32})
    incumbent.write_text(json.dumps(record), encoding="utf-8")
    return dict(launch={"selection_policy": "p12-full-dev"},
                plan={"path": str(tmp_path / "plan.json"), "sha256": "plan"},
                bank={"path": str(tmp_path / "BANK.json"), "sha256": "bank"},
                warm_initialization={"path": str(weights), "sha256": session.sha(weights)},
                incumbent_receipt={"path": str(incumbent), "sha256": session.sha(incumbent)},
                source_optimizer_step=6656)


def test_long_resume_reads_exact_incumbent_lineage(tmp_path):
    torch = pytest.importorskip("torch")
    ready = make_ready(tmp_path)
    model = tmp_path / "model"
    model.mkdir()
    last = model / "last.pt"
    approved = ready["warm_initialization"]["sha256"]
    command = ["train", str(tmp_path / "plan.json"), str(model), "--selection-policy", "p12-full-dev",
               "--bank", ready["bank"]["path"], "--bank-sha256", "bank", "--device", "cuda", "--resume", str(last)]
    with pytest.raises(FileNotFoundError):
        session.check_long_training(command, ready)
    incumbent = model / "incumbent.pt"
    incumbent.write_bytes(Path(ready["warm_initialization"]["path"]).read_bytes())

    def checkpoint(key, step):
        torch.save({"report": {"initial_checkpoint_sha256": key,
                               "incumbent": {"checkpoint_sha256": key, "source_optimizer_step": step}}}, last)

    checkpoint(approved, 6656)
    session.check_long_training(command, ready)
    ready["resume_config"] = {"teacher_admission_sha256": "bound", "optimizer_revision": "adamw-reference"}
    with pytest.raises(ValueError, match="resume configuration"):
        session.check_long_training(command, ready)
    del ready["resume_config"]
    checkpoint(approved, 192)
    with pytest.raises(ValueError, match="different P12 incumbent"):
        session.check_long_training(command, ready)
    incumbent.write_bytes(b"a different exact lineage")
    checkpoint(session.sha(incumbent), 6656)
    with pytest.raises(ValueError, match="different P12 incumbent"):
        session.check_long_training(command, ready)
    checkpoint(approved, 6656)
    with pytest.raises(ValueError, match="different P12 incumbent"):
        session.check_long_training(command, ready)


def test_ten_hour_alternate_lock_provider_never_creates_grant(tmp_path, monkeypatch):
    approved = tmp_path / "lock.py"
    alternate = tmp_path / "different_lock.py"
    approved.write_bytes(b"approved lock")
    alternate.write_bytes(b"different lock")
    harness = tmp_path / "harness.json"
    harness_tool = tmp_path / "harness.py"
    harness_tool.write_bytes(b"harness tool")
    accepted = {"status": "accepted", "source_current": True, "evidence_current": True, "accepted": "candidate"}
    harness.write_text(json.dumps(accepted), encoding="utf-8")
    ready_path = tmp_path / "ready.json"
    command = []
    ready = dict(status="TRAINING_READY", public_sha256="head", harness_status_sha256=session.sha(harness),
                 harness_status={"tool": str(harness_tool), "tool_sha256": session.sha(harness_tool),
                                 "run_dir": str(tmp_path)},
                 lease_provider={"path": str(approved), "sha256": session.sha(approved)})
    for key in ("bank", "plan"):
        pin = tmp_path / f"{key}.json"
        pin.write_bytes(b"{}")
        command.append(str(pin))
        ready[key] = {"path": str(pin), "sha256": session.sha(pin)}
    ready_path.write_text(json.dumps(ready), encoding="utf-8")
    monkeypatch.setattr(session.subprocess, "check_output",
                        lambda args, **kw: "head\n" if args[0] == "git" else json.dumps(accepted).encode())
    monkeypatch.setattr(session, "check_long_training", lambda command, *_: command)
    args = SimpleNamespace(ready=ready_path, harness_status=harness, authorize_ten_hour=True, job="train",
                           smoke=alternate, smoke_sha256=session.sha(alternate), command=command,
                           grant=tmp_path / "grant.json")
    with pytest.raises(ValueError, match="lease provider differs"):
        session.authorize(args)
    assert not args.grant.exists()
    args.smoke = approved
    with pytest.raises(ValueError, match="lease provider differs"):
        session.authorize(args)
    assert not args.grant.exists()
    args.smoke_sha256 = session.sha(approved)
    session.authorize(args)
    assert session.read(args.grant)["scope"] == "TEN_HOUR"
    original = args.grant.read_bytes()
    with pytest.raises(FileExistsError):
        session.authorize(args)
    assert args.grant.read_bytes() == original


def test_long_training_normalizes_paths_before_changing_cwd(tmp_path, monkeypatch):
    ready = make_ready(tmp_path)
    monkeypatch.chdir(tmp_path)
    command = ["train", "plan.json", "model", "--selection-policy", "p12-full-dev",
               "--bank", "BANK.json", "--bank-sha256", "bank", "--device", "cuda",
               "--initial-checkpoint", "approved.pt",
               "--initial-checkpoint-sha256", ready["warm_initialization"]["sha256"]]
    normalized = session.check_long_training(command, ready)
    assert normalized[1:3] == [str(tmp_path / "plan.json"), str(tmp_path / "model")]
    assert normalized[normalized.index("--bank") + 1] == ready["bank"]["path"]
    assert normalized[normalized.index("--initial-checkpoint") + 1] == ready["warm_initialization"]["path"]
    command[1] = "different.json"
    with pytest.raises(ValueError, match="positional training plan"):
        session.check_long_training(command, ready)


@pytest.mark.parametrize("stop_writable", [False, True])
def test_post_spawn_receipt_failure_reaps_child_before_unlock(tmp_path, monkeypatch, stop_writable):
    grants = dict(wall_s=120, scope="PILOT", deadline=(datetime.now(timezone.utc) + timedelta(seconds=120)).isoformat(),
                  max_reservation_mib=15360, reserve_mib=1024)
    args = SimpleNamespace(grant=tmp_path / "grant.json", attempt=tmp_path / "attempt", smoke=tmp_path / "smoke.py",
                           wall_s=120, smoke_sha256="smoke hash", job="train", command=["train"], extra_site=None)
    args.grant.write_bytes(b"{}")
    lock_path = tmp_path / "lock.json"
    lock_path.write_bytes(b'{"owner_nonce": 42}')
    order = []
    with_child = SimpleNamespace(pid=221)
    stop = args.attempt / "STOP"

    @contextmanager
    def lock():
        order.append("lock")
        try:
            yield
        finally:
            order.append("unlock")

    def fake_spawn(*args, **kwargs):
        order.append("spawn")
        if not stop_writable:
            stop.mkdir()
            monkeypatch.setattr(Path, "touch", fail_stop_touch)
        return with_child

    def fail_stop_touch(path, **kwargs):
        raise OSError("STOP file unavailable")

    def fake_reap(process, grace):
        assert process is with_child
        assert (grace > 0) == stop_writable
        assert not stop_writable or stop.is_file()
        order.append("reap")

    original_write = session.write

    def failing_write(path, data):
        if path.name == "GPU_LEASE_RECEIPT.json" and "owned_process_pid" in data:
            raise OSError("lease receipt write failed")
        original_write(path, data)

    monkeypatch.setattr(session, "authorize", lambda _: grants)
    monkeypatch.setattr(session, "load_smoke", lambda *_: SimpleNamespace(LOCK=lock_path, gpu_lock=lock,
                                                                        gpu_inventory=lambda: {}))
    monkeypatch.setattr(session.subprocess, "Popen", fake_spawn)
    monkeypatch.setattr(session, "stop_owned", fake_reap)
    monkeypatch.setattr(session, "write", failing_write)
    with pytest.raises(OSError, match="lease receipt write failed") as failure:
        session.launch(args)
    assert order == ["lock", "spawn", "reap", "unlock"]
    assert any("final GPU lease receipt" in note for note in failure.value.__notes__)
    if not stop_writable:
        assert any("graceful stop" in note for note in failure.value.__notes__)
