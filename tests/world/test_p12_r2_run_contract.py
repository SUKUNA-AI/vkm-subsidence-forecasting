from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from scripts.amhf_p12 import gpu_session
from scripts.amhf_p12 import hp_r2_contract as contract
from scripts.amhf_p12 import hp_r2_initialization as initialization


def _pin(path, document):
    raw = json.dumps(document, allow_nan=False).encode()
    path.write_bytes(raw)
    return {"path": str(path), "sha256": sha256(raw).hexdigest()}


@pytest.fixture
def cold_fixture(tmp_path, monkeypatch):
    class TinyCanonical(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.decode = torch.nn.Linear(2, 1)
            self.signature = {"architecture": "v4"}
            self.schema = SimpleNamespace(manifest=lambda: {})

    monkeypatch.setattr(initialization, "UnifiedPhysicsPSE", lambda **_: TinyCanonical())
    monkeypatch.setattr(initialization, "version", lambda _: "synthetic")
    plan = {"architecture": "v4", "model": initialization.V4_MODEL}
    plan_ref = _pin(tmp_path / "plan.json", plan)
    output = tmp_path / "INITIALIZATION.pt"
    seeds = dict(model_seed=261211, sampler_seed=261212)
    checksum, _ = initialization.materialize_initialization(plan_ref["path"], plan_ref["sha256"], output, **seeds)
    return output, checksum, plan, plan_ref["sha256"], seeds


def test_fresh_initialization_rejects_resealed_weights_and_rng(cold_fixture):
    path, checksum, plan, plan_sha, seeds = cold_fixture
    original = path.read_bytes()
    good = initialization.load_initialization(path, checksum, plan, plan_sha, **seeds)
    assert good["optimizer_updates"] == 0
    assert good["checkpoint_role"] == "training_initialization"

    for update in ("weights", "rng_dtype", "rng_python"):
        modified = torch.load(path, weights_only=True)
        if update == "weights":
            modified["model"]["decode.weight"] += 1.
            modified["tensor_sha256"] = initialization.tensor_digest(modified["model"])
        elif update == "rng_dtype":
            modified["rng_torch_cpu"] = modified["rng_torch_cpu"].to(torch.int64)
        else:
            state = modified["rng_python"]
            modified["rng_python"] = (state[0], tuple(float(value) for value in state[1]), state[2])
        false_path = path.with_name(f"{update}.pt")
        torch.save(modified, false_path)
        with pytest.raises(ValueError, match="seeded constructor"):
            initialization.load_initialization(false_path, sha256(false_path.read_bytes()).hexdigest(),
                                                plan, plan_sha, **seeds)
    assert path.read_bytes() == original


def test_r2_contract_requires_qualified_calibration_and_one_wall_clock(tmp_path, monkeypatch):
    incumbent = _pin(tmp_path / "historical.json", {"historic": True})
    init = _pin(tmp_path / "unlearned.json", {"historic": False})
    prepared = _pin(tmp_path / "fit.json", {})
    monitor = _pin(tmp_path / "monitor.json", {})
    monkeypatch.setattr(contract, "matches_selected_checkpoint", lambda value: value == incumbent["sha256"])
    from scripts.amhf_p12.hp_gradient_route import route_identity

    route = route_identity()
    calibration_document = dict(status="PASS_R2_GRADIENT_CALIBRATION",
        optimizer_updates=0, diagnostic_groups_completed=64, optimizer_state_empty=True,
        clip_candidate={"q90": 2.5}, training_initialization_sha256=init["sha256"],
        prepared_training_plan_sha256=prepared["sha256"], qualification_status="PASS_FULL_PARAMETER_VJP",
        full_calibration=True, route_identity=route)
    calibration = _pin(tmp_path / "calibration.json", calibration_document)
    monitor_repeat = _pin(tmp_path / "monitor_repeat.json", dict(status="R2_MONITOR_REPEAT_PASS",
        optimizer_updates=0, device="cuda", initialization_sha256=init["sha256"],
        prepared_training_plan_sha256=prepared["sha256"], numerical_monitor_sha256=monitor["sha256"],
        gradient_route=route))
    model_path = tmp_path / "model"
    candidate = dict(schema=contract.SCHEMA, run_kind=contract.RUN_KIND, status="DATA_ONLY_CANDIDATE",
        bank_producer_checkpoint_sha256=incumbent["sha256"], evaluation_incumbent=incumbent,
        training_initialization=init, numerical_monitor=monitor, prepared_training_plan=prepared,
        model_seed=261211, sampler_seed=261212, monitor_every_presentations=2048, b08_every_presentations=4096,
        max_optimizer_updates=1536, max_wall_time_s=3600, run_directory=str(model_path), gradient_calibration=calibration,
        evaluation_sparse_action="FP64_FIXED_ROW_PAIRWISE_TREE", numerical_monitor_qualification=monitor_repeat,
        gradient_route=route)
    ref = _pin(tmp_path / "run.json", candidate)
    assert contract.load_run_contract(ref["path"], ref["sha256"], data_only=True)["status"] == "DATA_ONLY_CANDIDATE"
    with pytest.raises(ValueError, match="separate qualification"):
        contract.load_run_contract(ref["path"], ref["sha256"], data_only=False)
    ref = _pin(tmp_path / "run.json", {**candidate, "status": contract.QUALIFIED})
    assert contract.load_run_contract(ref["path"], ref["sha256"], data_only=False)["clip_norm"] == 2.5
    _reject_inconsistent_route(tmp_path, candidate, calibration_document, route)
    ready = {"launch": {"r2_contract": ref["path"], "r2_contract_sha256": ref["sha256"]}}
    args = SimpleNamespace(command=["train", "plan.json", str(model_path)], ready=Path(ref["path"]),
                           grant=tmp_path / "grant-1.json")
    start = datetime(2026, 12, 9, 20, tzinfo=timezone.utc)
    assert gpu_session.authorize_r2_wall_time(args, ready, start, "public")["wall_s"] == 3600
    with pytest.raises(FileExistsError):
        gpu_session.authorize_r2_wall_time(args, ready, start, "public")
    args.command += ["--resume", str(model_path / "last.pt")]
    args.grant = tmp_path / "grant-2.json"
    assert gpu_session.authorize_r2_wall_time(args, ready, start + timedelta(seconds=900), "public")["wall_s"] == 2700
    with pytest.raises(ValueError, match="exhausted"):
        gpu_session.authorize_r2_wall_time(args, ready, start + timedelta(hours=1), "public")


def _reject_inconsistent_route(tmp_path, candidate, calibration_document, route):
    qualified = {**candidate, "status": contract.QUALIFIED}

    def load(document, calibration=None):
        if calibration is not None:
            document = {**document, "gradient_calibration": _pin(tmp_path / "calibration-negative.json", calibration)}
        ref = _pin(tmp_path / "run-negative.json", document)
        return contract.load_run_contract(ref["path"], ref["sha256"], data_only=False)

    other_revision = dict(route, route_revision="0" * 64)
    other_sources = dict(route, sources_sha256=dict(route["sources_sha256"],
                                                    **{"scripts/amhf_p12/hp_parameter_vjp.py": "f" * 64}))
    for pin in (None, other_revision, other_sources, dict(route, route="linear-layernorm")):
        with pytest.raises(ValueError, match="R2 contract gradient route"):
            load({**qualified, "gradient_route": pin})
    with pytest.raises(ValueError, match="gradient calibration"):
        load(qualified, {**calibration_document, "route_identity": other_sources})
    with pytest.raises(ValueError, match="full-route parameter VJP"):
        load(qualified, {**calibration_document, "qualification_status": "HOLD_FULL_PARAMETER_VJP"})
    with pytest.raises(ValueError, match="full-route parameter VJP"):
        load(qualified, {key: value for key, value in calibration_document.items() if key != "full_calibration"})
    with pytest.raises(ValueError, match="clipping threshold differs"):
        load({**qualified, "clip_norm": 1.0})
    with pytest.raises(ValueError, match="fixed, input-bound numerical evaluation action"):
        load({**qualified, "evaluation_sparse_action": "FP32_CANONICAL_ROW_PAIRWISE"})
    monitor = json.loads(Path(qualified["numerical_monitor_qualification"]["path"]).read_bytes())
    for value in (None, other_sources):
        stale = {**monitor, "gradient_route": value} if value else {k: v for k, v in monitor.items() if k != "gradient_route"}
        with pytest.raises(ValueError, match="numerical monitor qualification"):
            load({**qualified, "numerical_monitor_qualification": _pin(tmp_path / "monitor-negative.json", stale)})
