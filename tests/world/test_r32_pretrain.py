"""Synthetic interlock regression tests. No model or GPU required."""
from contextlib import nullcontext
from datetime import datetime, timezone
from types import SimpleNamespace as NS

import pytest
import torch

from scripts.amhf_p12 import hp_r32_launch as launch, hp_r3_update as update
from scripts.amhf_p12.hp_r3_steps import PreparedStage


def _stage():
    t = torch.tensor([[2., 4.]], dtype=torch.double)
    seed = NS(displacement=t / 4, image=t / 4, remaining=t * .75)
    return PreparedStage(None, None, t, t, 0. * t, t, NS(operator=lambda x: x),
                         None, None, None, seed=seed, r32=True)


@pytest.mark.parametrize("field", ["image", "remaining", "displacement"])
def test_verify_seed_from_operator_not_from_own_cache(field):
    stage = _stage()
    assert torch.equal(stage.closure(), torch.zeros(1, 2, dtype=torch.double))
    getattr(stage.seed, field).zero_()
    with pytest.raises(ArithmeticError, match="rounded anchor"):
        stage.closure()


def test_seed_cannot_disappear_in_start_rounding():
    stage = _stage()
    stage.start.fill_(2.**55)
    with pytest.raises(ArithmeticError, match="rounded anchor"):
        stage.closure()


@pytest.mark.parametrize("schema,flag", [(None, False), ("old", True), ("amhf.r32.solver/1", False)])
def test_bad_identity_cannot_reach_backward_or_step(monkeypatch, schema, flag):
    batch = NS(r32_enabled=flag)
    opt = NS(zero_grad=lambda **kw: None, step=lambda: pytest.fail("update"))
    session = NS(identity=dict(schema=schema), batches=[batch], model=torch.nn.Linear(1, 1),
                 optimizer=opt, bound=NS(order=[[(0, [0, 1])]]), device="cpu")
    projection = NS(observe_microbatch=lambda *a: {})
    batch.family = object()
    monkeypatch.setattr(update, "ordered_inputs",
                        lambda *a: nullcontext([(0, 0, batch, 0, [0, 1], None)]))
    monkeypatch.setattr(update, "prepare_stage", lambda *a: _stage())
    monkeypatch.setattr(update, "screen_stage", lambda _: pytest.fail("too late"))
    with pytest.raises(PermissionError):
        next(update.groups(session, [0], clip_norm=2., projection=projection))


def _documents():
    ready = dict(status="READY_FOR_OWNER_AUTHORIZATION", request_sha256="q",
                 independent_acceptance="PASS", blockers=[], training_authorized=False)
    decision = dict(action=launch.ACTION, request_sha256="q", ready_sha256="b",
                    valid_from="1999-01-01T00:00:00+00:00", expires="2001-01-01T00:00:00+00:00")
    return ready, decision


@pytest.mark.parametrize("target,field,value", [
    (0, "blockers", ["P0"]), (0, "status", "HOLD"), (0, "training_authorized", True),
    (0, "independent_acceptance", "NOT_RUN"), (0, "request_sha256", "stale"),
    (1, "ready_sha256", "wrong"), (1, "request_sha256", "wrong"), (1, "action", "main"),
    (1, "action", "resume"), (1, "action", "PILOT_HOLD"), (1, "allow_resume", False),
    (1, "expires", "2000-01-01T00:00:00+00:00"), (1, "valid_from", "2001-01-01T00:00:00+00:00"),
])
def test_decision_is_scoped_temporal_and_separate(target, field, value):
    pair = _documents()
    now = datetime(2000, 1, 1, tzinfo=timezone.utc)
    launch._guard(*pair, "q", "b", now)
    pair[target][field] = value
    with pytest.raises(PermissionError):
        launch._guard(*pair, "q", "b", now)


def test_one_shot_after_crash_or_copied_grant(tmp_path):
    launch._fresh(tmp_path / "run", {"decision": "first"})
    with pytest.raises(FileExistsError):
        launch._fresh(tmp_path / "run", {"decision": "second"})
    with pytest.raises(ValueError):
        launch._pinned(tmp_path / "run/CONSUMED.json", "bad")


def test_no_implicit_authority(monkeypatch):
    monkeypatch.delenv("AMHF_R3_LEASE_PATH", raising=False)
    with pytest.raises(KeyError):
        launch.c.validate_lease({})
    for fake in (None, True, NS(begin=lambda *a: None), object.__new__(launch._Permit)):
        with pytest.raises(PermissionError):
            launch.require_permit(fake, NS())


def test_wrong_sequence_and_mixed_route():
    expected = dict(loader=2, indices=[5, 6], recipes=["a", "b"])
    batch = NS(r3_enabled=True, r31_enabled=True, r32_enabled=True,
               family=NS(sample_metadata=lambda i: dict(recipe_id={5: "a", 6: "b"}[i])))
    launch._micro(batch, 2, (5, 6), expected)
    for group, order in ((2, (6, 5)), (2, (5, 5)), (2, (5,)), (3, (5, 6))):
        with pytest.raises(ValueError):
            launch._micro(batch, group, order, expected)
    batch.r32_enabled = False
    with pytest.raises(ValueError):
        launch._micro(batch, 2, (5, 6), expected)


def test_check_rows_preserves_all_math_and_raw_metrics():
    reference = [dict(ray_reason="INACTIVE_RAY", q_raw=1., alpha=0.) for _ in range(120)]
    rows = [dict(row, ray_reason="NONPOSITIVE_RESIDUAL_SLOPE") for row in reference]
    launch.check_rows(rows, reference)
    rows[-1]["q_raw"] += 1e-12
    with pytest.raises(ValueError):
        launch.check_rows(rows, reference)


def test_partial_group_wrong_batch_lease_loss_and_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(launch.c, "validate_lease", lambda *_: None)
    session = NS(identity=dict(schema=launch.c.R32_SCHEMA, pins={"shared_gpu_lock_provider": {}}))
    checked = NS(original=[], rows=[], order=[[]], identity=session.identity,
                 request={"optimizer": {"clip_norm": 1.}})
    permit = launch._Permit(session, checked, tmp_path, "digest")
    monkeypatch.setattr(launch, "_ACTIVE", permit)
    permit.position = 0, 3
    permit.deadline = float("inf")
    with pytest.raises(PermissionError):
        permit.check_step(session, 0, [])
    permit.position = 0, 4
    permit.deadline = 0.
    with pytest.raises(PermissionError):
        permit.check_step(session, 0, [])
    permit.deadline = float("inf")
    (tmp_path / "STOP").touch()
    with pytest.raises(PermissionError):
        permit.check_step(session, 0, [])


def test_consistent_wrong_residual_and_teacher_cannot_pass():
    stage = _stage()
    stage.residual = stage.target = stage.load * 2
    stage.seed.remaining = stage.residual - stage.seed.image
    with pytest.raises(ArithmeticError):
        stage.closure()


def test_refusal_cannot_be_relabelled_as_another_physical_defect():
    rows = [dict(ray_reason="INACTIVE_RAY") for _ in range(120)]
    with pytest.raises(ValueError):
        launch.check_rows([dict(ray_reason="FREE_ENERGY_REJECTED")] * 120, rows)


def test_trace_requires_exact_finite_teacher_and_full_order(tmp_path):
    import json
    from scripts.amhf_p12.hp_r32_evidence import trace
    order = [[dict(loader=2, recipes=["a", "b"])]]
    check = [dict(index=i, compensated=[0., 0.]) for i in range(2)]
    row = [0, 0, 2, ["a", "b"], [[0., 0.], [0., 0.]], check]
    path = tmp_path / "trace"
    path.write_text(json.dumps(row))
    trace(path, order, 0.)
    for raw in ("", json.dumps(row) + "\n" + json.dumps(row), json.dumps(row).replace('"a"', '"b"'),
                json.dumps(row).replace("0.0", "1.0")):
        path.write_text(raw)
        with pytest.raises(ValueError):
            trace(path, order, 0.)


def test_profile_cannot_hide_gradient_mismatch():
    from scripts.amhf_p12.hp_r32_evidence import compare
    with pytest.raises(ValueError):
        compare(dict(gradient_sha256="b"), dict(gradient_sha256="a"))


def test_native_empty_pass_is_not_qualification():
    from scripts.amhf_p12.hp_r32_evidence import native_interval
    with pytest.raises(ValueError):
        native_interval(lambda name: dict(tests=[], status=0), "h")


@pytest.mark.parametrize("bad", [False, 1., float("nan")])
def test_bad_proof_cannot_pass_even_with_matching_hashes(bad):
    from scripts.amhf_p12.hp_r32_evidence import _checked_witness
    row = dict(modal_error=0., mechanical_error=0., vjp_error=bad, grad_norm=1.,
               live_blocks=["network"], alpha_positive=1,
               components=dict(orientation_norm=1., certified_norm=1., cosine=1.))
    with pytest.raises((ValueError, FloatingPointError)):
        _checked_witness(row, cold=False)
    row.update(vjp_error=0., grad_norm=4.)
    with pytest.raises(ValueError, match="component norms"):
        _checked_witness(row, cold=False)


def test_empty_program_is_not_a_qualification(tmp_path):
    from scripts.amhf_p12.hp_r32_evidence import jobs
    with pytest.raises(ValueError, match="Unqualified"):
        jobs(tmp_path, lambda _: {}, "head", {})


@pytest.mark.parametrize("bad", [False, True, 0., None, "0"])
def test_receipt_requires_numeric_integer_zero(bad):
    from scripts.amhf_p12.hp_r32_evidence import zero_count
    assert zero_count(0) and not zero_count(bad)
