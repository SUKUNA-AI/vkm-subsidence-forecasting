from dataclasses import replace
from hashlib import sha256
import json
from types import SimpleNamespace

import pytest
import torch

from scripts.amhf_p12.hp_gradient_preflight import calibrate_r2_q90
from scripts.amhf_p12.hp_objective import C1_REVISION, c1_objective, relative_norm
from scripts.amhf_p12.hp_r2_gradient_calibration import run_r2_gradient_calibration
from scripts.amhf_p12.hp_r2_monitor import BoundMonitor, MonitorDocument, RECIPE_KEYS, _stage_order
from scripts.amhf_p12.hp_residuals import _digest_model
from scripts.amhf_p12.hp_storage import _id
from scripts.amhf_p12.optimizer import build_cold_adamw


PLAN_SHA = "1" * 64
INDICES = tuple(range(1, 128, 2))
OPERATORS = ("a" * 64, "b" * 64)


class FixtureFamily:
    def __init__(self, slot):
        self.record = dict(operator_id=OPERATORS[slot], family=("B16", "B05")[slot], split="train",
                           group=slot, dt_s=1., matrix={"matrix_digest": str(slot) * 64})

    def supervised_indices(self):
        return range(384)

    def sample_metadata(self, index):
        parent = sha256(f"{self.record['operator_id']}/{index}".encode()).hexdigest()
        stage_id = _id(parent, 4)
        return dict(split="train", carrier=self.record["family"], eligible_for_training=True, stage=4,
                    dt_s=self.record["dt_s"], operator_sha256=self.record["matrix"]["matrix_digest"],
                    stage_id=stage_id, recipe_id=_id(parent, stage_id), parent_id=parent,
                    stage_certificate=dict(resolved=True, original_closure_stage_relative=1e-13),
                    origin="accepted_predictor" if index % 7 == 0 else "spectral")


def objective_for(model, slot, indices):
    features = torch.tensor([.1 + ((index + 3 * slot) % 29) / 59 for index in indices],
                            dtype=torch.float32).reshape(-1, 1)
    action = model(features).double()
    stage = torch.ones_like(action)
    raw = stage - action
    guarded = stage - .75 * action
    motion = relative_norm(guarded, stage)
    return c1_objective(raw, guarded, stage, 2. * stage, weighted_raw=relative_norm(raw, stage),
                        weighted_guarded=motion, guarded_energy=motion, guarded_motion=motion,
                        guarded_goal=None)


class FixtureBatch:
    def __init__(self, slot, calls):
        self.slot = slot
        self.family = FixtureFamily(slot)
        self.calls = calls
        self.mutate = None

    def loss(self, model, indices, *, epoch, reuse_actions, hp_config, hp_observer):
        assert epoch == 1 and reuse_actions and hp_config == C1_REVISION
        assert not model.training
        self.calls.append((self.slot, indices))
        objective = objective_for(model, self.slot, indices)
        if self.mutate is not None:
            objective = self.mutate(objective)
        hp_observer(0, objective)
        return objective.loss


@pytest.fixture
def bound_calibration(monkeypatch):
    model = torch.nn.Sequential(torch.nn.Linear(1, 1, bias=False, dtype=torch.float32))
    with torch.no_grad():
        model[0].weight.fill_(.25)
    model.train()
    model[0].eval()
    optimizer, _ = build_cold_adamw(model, lr=1e-5)
    calls = []
    batches = tuple(FixtureBatch(slot, calls) for slot in range(2))
    order = tuple((((i // 2) % 2, (3 * i, 3 * i + 1)), ((i // 2) % 2, (3 * i + 2,)))
                  for i in range(128))
    plan = SimpleNamespace(plan_sha256=PLAN_SHA, schedule_sha256="2" * 64, order=order)
    heldout = batches[0].family.sample_metadata(0)
    anchor = {key: heldout[key] for key in RECIPE_KEYS}
    anchor.update(operator_id=OPERATORS[0], recipe_index=0, parent_index=0, operator_group=0,
                  stage_order_sha256=_stage_order(42, anchor, OPERATORS[0]))
    document = MonitorDocument(bank_sha256="5" * 64, monitor_sha256="3" * 64, recipes=(anchor,),
                               excluded_parents=frozenset({(OPERATORS[0], anchor["parent_id"])}),
                               fit_bindings=dict.fromkeys(OPERATORS), monitor_seed=42,
                               bank_records={batch.family.record["operator_id"]: batch.family.record
                                             for batch in batches})
    monitor = BoundMonitor(document=document, plan_sha256=PLAN_SHA, batches=((batches[0], (anchor,)),))

    def forbidden(*args, **kwargs):
        raise AssertionError("Calibration called the real optimizer step")

    monkeypatch.setattr(optimizer, "step", forbidden)

    def run(*, bound_monitor=monitor, **overrides):
        kwargs = dict(group_indices=INDICES, expected_plan_sha256=PLAN_SHA, group_index_sha256="4" * 64,
                      initialization_tensor_sha256=_digest_model(model))
        return run_r2_gradient_calibration(model, batches, plan, bound_monitor, optimizer, **(kwargs | overrides))

    return SimpleNamespace(run=run, calls=calls, model=model, optimizer=optimizer, batches=batches,
                           plan=plan, monitor=monitor)


def test_pinned_mixed_microbatch_calibration_is_read_only(bound_calibration):
    fixture = bound_calibration
    callbacks = []
    digest = _digest_model(fixture.model)
    report = fixture.run(on_group=callbacks.append)
    assert report["status"] == "PARTIAL_TERM_DIAGNOSTICS"
    assert report["group_indices"] == list(INDICES)
    assert report["fit_operators"] == list(OPERATORS)
    assert report["diagnostic_groups_completed"] == 64
    assert report["evaluated_presentations"] == report["complete_group_presentations"] == 192
    assert len(fixture.calls) == 128
    assert len(callbacks) == 64
    assert report["predictor_presentations"] > 0
    assert report["optimizer_updates"] == 0 and not fixture.optimizer.state
    assert _digest_model(fixture.model) == report["model_before_sha256"] == report["model_after_sha256"] == digest
    assert fixture.model.training and not fixture.model[0].training
    parameter, = fixture.model.parameters()
    assert parameter.grad is None

    first = report["groups"][0]
    reference = objective_for(fixture.model, 0, (3, 4, 5))
    direct, = torch.autograd.grad(reference.loss, parameter)
    assert first["loss"] == pytest.approx(reference.loss.item(), rel=1e-14)
    assert first["unclipped_gradient_norm_fp64"] == pytest.approx(direct.abs().item(), rel=2e-7)
    assert first["measurements"][0]["raw_parent"] == pytest.approx(first["measurements"][0]["raw_stage"] / 2)
    assert first["term_diagnostics"]["status"] == "PASS"
    assert first["term_diagnostics"]["weighted_term_gradient_norms"]["goal"] == 0.
    assert report["groups"][1]["term_diagnostics"]["status"] == "NOT_RUN"
    assert report["clip_candidate"] == calibrate_r2_q90(row["unclipped_gradient_norm_fp64"] for row in report["groups"])
    assert all(row["predicted_first_update"]["clip_norm"] == report["clip_candidate"]["q90"]
               for row in report["groups"])
    assert sum(row["predicted_first_update"]["clip_multiplier"] < 1. for row in report["groups"]) in range(5, 8)
    json.dumps(report, allow_nan=False)


def test_full_term_scope_can_pass_or_find_wrong_loss_recomposition(bound_calibration):
    fixture = bound_calibration
    report = fixture.run(term_probe_groups=range(64))
    assert report["status"] == "PASS_R2_GRADIENT_CALIBRATION"
    assert all(row["term_diagnostics"]["status"] == "PASS" for row in report["groups"])
    fixture.batches[0].mutate = lambda obj: replace(obj, terms=obj.terms | {"raw": 2. * obj.terms["raw"]})
    report = fixture.run(term_probe_groups=(0,))
    assert report["status"] == "PARTIAL_GRADIENT_CLOSURE"
    assert report["groups"][0]["term_diagnostics"]["status"] == "FAIL"


def test_pin_and_fit_scope_fail_before_forward(bound_calibration):
    fixture = bound_calibration
    with pytest.raises(ValueError, match="SHA-256 differ"):
        fixture.run(expected_plan_sha256="0" * 64)
    with pytest.raises(ValueError, match="distinct increasing"):
        fixture.run(group_indices=(INDICES[0],) * 64)
    parent = fixture.batches[0].family.sample_metadata(3)["parent_id"]
    original = fixture.monitor.document
    withheld = replace(original, excluded_parents=original.excluded_parents | {(OPERATORS[0], parent)})
    with pytest.raises(ValueError, match="non-FIT"):
        fixture.run(bound_monitor=replace(fixture.monitor, document=withheld))
    duplicate = fixture.batches[0].family.sample_metadata(3)
    anchor = original.recipes[0] | {key: duplicate[key] for key in RECIPE_KEYS}
    with pytest.raises(ValueError, match="non-FIT"):
        fixture.run(bound_monitor=replace(fixture.monitor, document=replace(original, recipes=(anchor,))))
    fixture.batches[0].family.record["family"] = "B08"
    with pytest.raises(ValueError, match="pinned monitor bank"):
        fixture.run()
    assert not fixture.calls


def test_interrupted_and_nonfinite_runs_never_publish_clip_candidate(bound_calibration):
    fixture = bound_calibration
    report = fixture.run(should_stop=lambda: bool(fixture.calls))
    assert report["status"] == "PARTIAL_INTERRUPTED"
    assert report["evaluated_presentations"] == 2 and report["diagnostic_groups_completed"] == 0
    assert report["clip_candidate"] is None

    fixture.batches[0].mutate = lambda obj: replace(obj, loss=obj.loss * float("nan"))
    report = fixture.run()
    assert report["status"] == "FAIL_NONFINITE"
    assert report["evaluated_presentations"] == 2 and report["diagnostic_groups_completed"] == 0
    assert report["clip_candidate"] is None
    assert all(p.grad is None for p in fixture.model.parameters())


def _full_vjp_invocation(fixture, monkeypatch, tmp_path, *, proof_status="BOUNDED_ROUTE_PASS", identity=None):
    from contextlib import contextmanager
    from scripts.amhf_p12 import hp_fixed_graph_action, hp_r2_full_vjp as full
    from scripts.amhf_p12.hp_gradient_route import route_identity

    hashes = {"hp_parameter_vjp": "route-hash"}
    monkeypatch.setenv("P12_CUDA_LEASE", "ACTIVE")
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    @contextmanager
    def candidate():
        yield SimpleNamespace(DEFAULT_BLOCK_ROWS=8192, _route=route), hashes

    @contextmanager
    def route(model, scope, block_rows):
        assert scope == full.ROUTE == "linear-layernorm-fp64signed" and block_rows == 8192
        yield {"0": model[0]}, {"0": {"count": 128, "eligible": 128}}

    @contextmanager
    def graph():
        yield SimpleNamespace(maximum_plans=8, summary=lambda: ("bounded-plan",))

    monkeypatch.setattr(full, "_candidate_code", candidate)
    monkeypatch.setattr(hp_fixed_graph_action, "fixed_graph_evaluation", graph)
    tensor_sha = _digest_model(fixture.model)
    proof = dict(schema="amhf.cold-r2.fixed-graph-four-vjp-probe/1", status=proof_status,
                 route_revision=full.ROUTE_REV, route_sources_sha256=hashes,
                 plan_sha256=PLAN_SHA, group_index_sha256="4" * 64,
                 monitor_sha256=fixture.monitor.document.monitor_sha256,
                 model_before_sha256=tensor_sha, model_after_sha256=tensor_sha,
                 optimizer_updates=0, native_repeat_stable=True,
                 passed_bounded_routes=[full.ROUTE],
                 route_identity=route_identity() if identity is None else identity)
    path = tmp_path / "four.json"
    path.write_text(json.dumps(proof), encoding="utf-8")

    def invoke():
        return full.run_full_vjp(
            fixture.model, fixture.batches, fixture.plan, fixture.monitor, fixture.optimizer,
            four_proof_path=path, four_proof_sha256=sha256(path.read_bytes()).hexdigest(),
            group_indices=INDICES, expected_plan_sha256=PLAN_SHA, group_index_sha256="4" * 64,
            initialization_tensor_sha256=tensor_sha, term_probe_groups=tuple(range(64)),
        )
    return invoke


def test_full_vjp_calibration_is_gated_and_read_only(bound_calibration, monkeypatch, tmp_path):
    from scripts.amhf_p12.hp_gradient_route import route_identity

    fixture = bound_calibration
    report = _full_vjp_invocation(fixture, monkeypatch, tmp_path)()
    assert report["status"] == "PASS_R2_GRADIENT_CALIBRATION"
    assert report["qualification_status"] == "PASS_FULL_PARAMETER_VJP"
    assert report["schema"] == "amhf.cold-r2.full-fp64-parameter-vjp-calibration/1"
    assert report["diagnostic_groups_completed"] == 64
    assert report["clip_candidate"]["sample_count"] == 64
    assert report["fixed_graph_cache_final"] == ("bounded-plan",)
    assert report["route"] == "linear-layernorm-fp64signed"
    assert report["route_identity"]["route_revision"] == route_identity()["route_revision"]
    assert report["optimizer_updates"] == 0 and not fixture.optimizer.state
    assert _digest_model(fixture.model) == report["model_after_sha256"]
    assert len(fixture.calls) == 128


def test_full_vjp_rejects_four_proof_of_another_route(bound_calibration, monkeypatch, tmp_path):
    from scripts.amhf_p12.hp_gradient_route import route_identity

    fixture = bound_calibration
    other = route_identity()
    other["sources_sha256"] = dict(other["sources_sha256"], **{"src/vkm_world/representations/world0/structured_pse.py": "0" * 64})
    invoke = _full_vjp_invocation(fixture, monkeypatch, tmp_path, identity=other)
    with pytest.raises(ValueError, match="live R2 gradient route"):
        invoke()
    assert not fixture.calls and not fixture.optimizer.state


def test_full_vjp_rejects_unpassed_four_proof_before_forward(bound_calibration, monkeypatch, tmp_path):
    fixture = bound_calibration
    invoke = _full_vjp_invocation(fixture, monkeypatch, tmp_path, proof_status="FAIL_BOUNDED_ROUTES")
    with pytest.raises(ValueError, match="exact route and cold inputs"):
        invoke()
    assert not fixture.calls and not fixture.optimizer.state
