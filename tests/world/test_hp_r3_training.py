"""Synthetic CPU handoffs. The group double advances counters, never fits a model."""
from hashlib import sha256
import json
import sys
from types import SimpleNamespace

import pytest
import torch

from scripts.amhf_p12 import hp_coverage, hp_r3_training as training
from scripts.amhf_p12.hp_plan_binding import BoundHPPlan


def _write(path, obj):
    data = json.dumps(obj).encode()
    path.write_bytes(data)
    return sha256(data).hexdigest()


def _rows(value):
    return [dict(operator_id=str(i % 20), parent_id=str(i), stage_id="s",
                 q_raw=value, q_guarded=value / 2, raw_residual=value, guarded_residual=value / 2,
                 raw_energy=value, guarded_energy=value / 2, scale=1., physical_ok=True,
                 resolved_gain=True) for i in range(120)]


@pytest.fixture(scope="module")
def bound(tmp_path_factory):
    # Keep the actual 512 x 8 pilot. Only the continuation is shortened.
    directory = tmp_path_factory.mktemp("bound")
    window, order = [], []
    for step in range(768):
        group = step % 20
        indices = list(range(8 * step, 8 * step + 8))
        recipes = [dict(recipe_id=str(i), parent_id=str(i), operator_id=str(group), origin="toy",
                        stage=1, stage_id="s", carrier="B16") for i in indices]
        window.append([dict(loader_group=group, indices=indices[j:j+2], recipes=recipes[j:j+2])
                       for j in range(0, 8, 2)])
        order.append(tuple((group, tuple(batch["indices"])) for batch in window[-1]))
    cursor = dict(revision="test", schedule_sha256="b"*64, update_offset=len(order))
    plan = dict(schema="vkm.amhf.hp-representative-window/1", window=window, sampler_revision="test",
                scheduled_updates=len(order), scheduled_presentations=8*len(order), optimizer_updates=0,
                bank=dict(sha256="a"*64), coverage=dict(revision="test", schedule_sha256="b"*64,
                                                      offset=0, next_cursor=cursor))
    path, seed = directory / "plan.json", directory / "seed.json"
    digest = _write(path, plan)
    seed_sha = _write(seed, hp_coverage.new_ledger(plan))
    return BoundHPPlan(tuple(order), digest, "c"*64, "d"*64, "b"*64, 6144, 6144,
                       tuple((n*8, n*8) for n in range(769)), path, (seed, seed_sha))


@pytest.fixture
def case(tmp_path, bound, monkeypatch):
    monkeypatch.setattr(training, "END", len(bound.order))
    spec = dict(peak_lr=2e-4, main_seconds=1800)
    identity = dict(schema="synthetic", plan=bound.plan_sha256)
    baseline = _rows(1.)
    control = SimpleNamespace(stop=None, error=None, hold=set(), unsafe=set(), calls=[], measured=[])

    def fresh(name, action="pilot"):
        job = tmp_path / name
        job.mkdir()
        _write(job / "IDENTITY.json", identity)
        model = torch.nn.Linear(1, 1, bias=False)
        model.weight.detach().zero_()
        optimizer = torch.optim.AdamW(model.parameters(), lr=spec["peak_lr"] * .5)
        session = SimpleNamespace(model=model, optimizer=optimizer, bound=bound, monitor=object(),
                                  device=torch.device("cpu"), identity=identity,
                                  optimizer_config=dict(groups=[dict(lr_multiplier=.5)]))
        return session, SimpleNamespace(action=action, job=job, digest="e"*64)

    def groups(session, offsets, *, clip_norm, projection):
        assert clip_norm == .75
        param = session.model.weight
        for i in offsets:
            assert param.item() == i
            state = session.optimizer.state[param]
            if i:
                assert state["step"].item() == i and state["exp_avg"].item() == i
            if control.error == i:
                raise ArithmeticError("group failure")
            control.calls.append((i, session.optimizer.param_groups[0]["lr"]))
            state.update(step=torch.tensor(float(i+1)), exp_avg=torch.full_like(param, i+1.),
                         exp_avg_sq=torch.ones_like(param))
            param.detach().fill_(i+1)
            projection.completed(i+1, projection.plan["window"][i])
            if i+1 == control.stop:
                (projection.path.parent / "STOP").touch()
            yield i, dict(grad_norm=.25, clipped=False, loss=.5, raw_q2=.75, guard_q2=.25, elapsed_s=.01)

    def observe(monitor, model):
        step = int(model.weight.item())
        control.measured.append(step)
        rows = _rows(1. if step in control.hold else .5)
        rows[0]["physical_ok"] = step not in control.unsafe
        return rows

    monkeypatch.setitem(sys.modules, "scripts.amhf_p12.hp_r3_update", SimpleNamespace(groups=groups))
    monkeypatch.setattr(training, "monitor_rows", observe)

    def execute(session, args, prefix=None):
        result = training.train(session, args, spec, baseline=baseline, clip_norm=.75, prefix=prefix)
        _write(args.job / "RESULT.json", dict(result, action=args.action, spec_sha256=args.digest,
                                              identity_sha256=training.runtime._digest(args.job / "IDENTITY.json")))
        return result

    return SimpleNamespace(**locals())


def test_initial_qualification_without_updates(case):
    session, args = case.fresh("qualify", "qualify")
    result = training.initial_checkpoint(session, args, case.spec, baseline=case.baseline, clip_norm=.75)
    assert result["status"] == "INITIAL_CHECKPOINT_OK" and result["completed_steps"] == 0
    assert not case.control.calls and not session.optimizer.state
    assert session.optimizer.param_groups[0]["lr"] == 1e-4
    assert result["last_sha256"] == training.runtime._digest(args.job / "last.pt")
    assert not hp_coverage.load(args.job / training.LEDGER)["commits"]
    with pytest.raises(FileExistsError):
        training.initial_checkpoint(session, args, case.spec, baseline=case.baseline, clip_norm=.75)


def test_pilot_to_new_directory_preserves_adamw_schedule_and_actual_coverage(case):
    session, args = case.fresh("pilot")
    pilot = case.execute(session, args)
    assert pilot["status"] == "PILOT_PASSED" and pilot["pilot_passed"]
    assert pilot["completed_steps"] == 512 and pilot["selected_optimizer_step"] == 64
    assert pilot["coverage"] == dict(optimizer_updates=512, presentations=4096, unique_parents=4096,
                                     operator_links=20)
    assert case.control.measured == [64, 128, 256, 512]
    assert case.control.calls[0] == (0, 5e-6) and case.control.calls[63] == (63, 1e-4)
    commits = hp_coverage.load(args.job / training.LEDGER)["commits"]
    assert [r["update_end"] for r in commits] == list(range(16, 513, 16))
    frozen = {f.name: training.runtime._digest(f) for f in args.job.iterdir()}
    new, main = case.fresh("main", "continue")
    result = case.execute(new, main, args.job)
    assert result["status"] == "TRAINED" and result["completed_steps"] == 768
    assert case.control.measured[-1] == 768 and case.control.calls[512] == (512, 1e-4)
    assert result["selected_sha256"] == pilot["selected_sha256"]
    assert {f.name: training.runtime._digest(f) for f in args.job.iterdir()} == frozen
    ledger = hp_coverage.load(main.job / training.LEDGER)
    assert ledger["commits"][:32] == commits and ledger["committed"]["presentations"] == 6144
    assert len((main.job / "updates.jsonl").read_text().splitlines()) == 256
    assert [i for i, _ in case.control.calls] == list(range(768))
    (args.job / training.LEDGER).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Changed R3 prefix"):
        case.execute(*case.fresh("bad", "continue"), prefix=args.job)


def test_single_final_pass_cannot_unlock_continuation(case, monkeypatch):
    monkeypatch.setattr(training, "SAVE_EVERY", 256)
    case.control.hold.add(256)
    session, args = case.fresh("pilot")
    result = case.execute(session, args)
    assert not result["pilot_passed"] and result["status"] == "PILOT_HOLD"
    with pytest.raises(ValueError, match="successful"):
        case.execute(*case.fresh("denied", "continue"), prefix=args.job)


def test_interrupted_stop_then_resume_without_duplicate_or_extra_schedule_event(case):
    case.control.stop = 17
    session, args = case.fresh("pilot")
    result = case.execute(session, args)
    assert result["completed_steps"] == 17 and result["status"] == "STOP_REQUESTED"
    assert not result["pilot_passed"] and result["selected_sha256"] is None
    assert case.control.measured == [17]
    again, second = case.fresh("resume")
    second.resume = args.job
    case.control.stop = 64
    result = case.execute(again, second)
    assert result["selected_optimizer_step"] == 64 and result["coverage"]["presentations"] == 512
    assert case.control.measured == [17, 64]
    assert [i for i, _ in case.control.calls] == list(range(64))


def test_group_failure_propagates_with_preceding_commit_intact(case):
    session, args = case.fresh("failure")
    case.control.error = 18
    with pytest.raises(ArithmeticError, match="group failure"):
        case.execute(session, args)
    assert hp_coverage.load(args.job / training.LEDGER)["progress"]["update_offset"] == 16
    assert not (args.job / "RESULT.json").exists()


def test_physical_veto_stops_without_selection(case):
    case.control.unsafe.add(64)
    result = case.execute(*case.fresh("unsafe"))
    assert result["status"] == "STOP_PHYSICAL" and not result["pilot_passed"]
    assert result["selected_sha256"] is None and result["completed_steps"] == 64


def test_timebox_stops_before_next_group(case, monkeypatch):
    monkeypatch.setattr(training, "monotonic", lambda: 5400. if case.control.calls else 0.)
    session, args = case.fresh("timebox")
    result = case.execute(session, args)
    assert result["status"] == "PARTIAL_TIMEBOX" and result["completed_steps"] == 1
    assert not result["pilot_passed"] and result["training_seconds"] == 5400.
    again, second = case.fresh("expired")
    second.resume = args.job
    result = case.execute(again, second)
    assert result["status"] == "PARTIAL_TIMEBOX" and len(case.control.calls) == 1


def test_restart_refuses_different_clip_or_baseline_before_group(case):
    session, args = case.fresh("original")
    case.control.stop = 3
    case.execute(session, args)
    for name in ("clip", "baseline"):
        again, other = case.fresh(name)
        other.resume = args.job
        with pytest.raises(ValueError, match="identity, plan, baseline or clipping"):
            training.train(again, other, case.spec, baseline=_rows(.8) if name == "baseline" else case.baseline,
                           clip_norm=.7 if name == "clip" else .75)
    assert len(case.control.calls) == 3
