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
    for step in range(781):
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
    count = len(order) * 8
    return BoundHPPlan(tuple(order), digest, "c"*64, "d"*64, "b"*64, count, count,
                       tuple((n*8, n*8) for n in range(len(order)+1)), path, (seed, seed_sha))


@pytest.fixture
def case(tmp_path, bound, monkeypatch):
    spec = dict(peak_lr=2e-4, main_seconds=1800)
    identity = dict(schema="synthetic", plan=bound.plan_sha256)
    baseline = _rows(1.)
    control = SimpleNamespace(stop=None, error=None, hold=set(), unsafe=set(), calls=[], measured=[])

    def fresh(name, action="pilot"):
        job = tmp_path / name
        job.mkdir()
        _write(job / "IDENTITY.json", identity)
        model = torch.nn.Linear(1, 1)
        model.signature = dict(addition="toy")
        model.schema = SimpleNamespace(manifest=lambda: dict(version=3))
        model.weight.detach().zero_()
        configs = [dict(role=name, parameters=[name], lr_multiplier=scale)
                   for name, scale in (("weight", .5), ("bias", 1.))]
        optimizer = torch.optim.AdamW([
            dict(params=[getattr(model, c["role"])], param_names=c["parameters"],
                 lr=spec["peak_lr"] * c["lr_multiplier"]) for c in configs])
        session = SimpleNamespace(model=model, optimizer=optimizer, bound=bound, monitor=object(),
                                  device=torch.device("cpu"), identity=identity,
                                  optimizer_config=dict(groups=configs))
        return session, SimpleNamespace(action=action, job=job, digest="e"*64)

    def groups(session, offsets, *, clip_norm, projection):
        assert clip_norm == .75
        param = session.model.weight
        for i in offsets:
            assert param.item() == i
            if control.error == i:
                raise ArithmeticError("group failure")
            control.calls.append((i, session.optimizer.param_groups[0]["lr"]))
            for j, p in enumerate(session.model.parameters(), 1):
                state = session.optimizer.state[p]
                if i:
                    assert state["step"].item() == i and state["exp_avg"].item() == i*j
                state.update(step=torch.tensor(float(i+1)), exp_avg=torch.full_like(p, (i+1.)*j),
                             exp_avg_sq=torch.full_like(p, j))
            param.detach().fill_(i+1)
            if i+1 == control.stop:
                (projection.path.parent / "STOP").touch()
            yield i, dict(grad_norm=.25, clipped=False, loss=.5, raw_q2=.75, guard_q2=.25, elapsed_s=.01,
                          observed_microbatches=projection.plan["window"][i])

    def observe(monitor, model):
        step = int(model.weight.item())
        control.measured.append(step)
        rows = _rows(1. if step in control.hold else .25 if step == len(bound.order) else .5)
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
    assert result["status"] == "TRAINED" and result["completed_steps"] == 781
    assert case.control.measured[-2:] == [768, 781] and case.control.calls[512] == (512, 1e-4)
    assert result["selected_sha256"] != pilot["selected_sha256"]
    assert result["selected_sha256"] == training.runtime._digest(main.job / "selected.pt")
    assert result["selected_optimizer_step"] == 781
    for filename in ("selected.pt", "last.pt"):
        saved = training.runtime._load(main.job / filename)
        assert saved["report"]["selected_optimizer_step"] == saved["cursor"]["completed_steps"] == 781
        assert saved["signature"] == new.model.signature and saved["schema"] == new.model.schema.manifest()
        assert saved["scheduler"]["terminal_coverage"]["optimizer_updates"] == 781
        assert [row["exp_avg_l2"] for row in saved["adamw_groups"]] == [781., 1562.]
        assert [row["exp_avg_sq_l2"] for row in saved["adamw_groups"]] == [1., 2.]
    assert saved["report"]["selected_checkpoint_sha256"] == result["selected_sha256"]
    log = [json.loads(line) for line in (main.job / "checkpoints.jsonl").read_text().splitlines()]
    assert [row["step"] for row in log] == [*range(528, 769, 16), 781]
    for entry in log:
        assert [g["lr"] for g in entry["adamw_groups"]] == [1e-4, 2e-4]
        assert all(g["step"] == entry["step"] for g in entry["adamw_groups"])
    assert {f.name: training.runtime._digest(f) for f in args.job.iterdir()} == frozen
    ledger = hp_coverage.load(main.job / training.LEDGER)
    assert ledger["commits"][:32] == commits and ledger["committed"]["presentations"] == 781*8
    updates = (main.job / "updates.jsonl").read_text()
    assert len(updates.splitlines()) == 269 and "observed_microbatches" not in updates
    assert [i for i, _ in case.control.calls] == list(range(781))
    case.control.unsafe.add(768)
    failed = case.execute(*case.fresh("physical", "continue"), prefix=args.job)
    assert failed["status"] == "STOP_PHYSICAL" and failed["physical_failure_step"] == 768
    assert not failed["pilot_passed"] and failed["selected_sha256"] == pilot["selected_sha256"]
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


def test_dynamic_checks_and_full_pilot_quorum(bound):
    from dataclasses import replace

    def sized(n):
        return replace(bound, order=(bound.order * 11)[:n])

    assert training._checks(sized(512)) == (64, 128, 256, 512)
    assert training._checks(sized(513))[-2:] == (512, 513)
    assert training._checks(sized(768))[-2:] == (512, 768)
    assert training._checks(sized(8192))[-2:] == (7936, 8192)
    for n in (511, 8193):
        with pytest.raises(ValueError):
            training._checks(sized(n))
    for order in ((bound.order[0],) * 512, (bound.order[0][:-1], *bound.order[1:])):
        with pytest.raises(ValueError, match="20 operator links"):
            training._checks(replace(bound, order=order))


def test_scheduler_failure_does_not_mark_an_observation_completed(case, monkeypatch):
    def fail(schedule):
        raise ArithmeticError("scheduler failure")

    def unexpected(*args):
        pytest.fail("Coverage committed before scheduler step")

    monkeypatch.setattr(training.CoverageGatedAdaptivePlateau, "step", fail)
    monkeypatch.setattr(training.HPCheckpointCoverage, "completed", unexpected)
    with pytest.raises(ArithmeticError, match="scheduler failure"):
        case.execute(*case.fresh("failure"))


@pytest.mark.parametrize("bad", ["exp_avg", "exp_avg_sq", "step", "lr"])
def test_invalid_adamw_state_cannot_replace_the_last_commit(case, bad):
    session, args = case.fresh("bad")
    run = training._Run(session, args, case.spec, case.baseline, .75)
    run.initial()
    before = training.runtime._digest(args.job / "last.pt")
    _, stats = next(case.groups(session, [0], clip_norm=.75, projection=run.projection))
    run.scheduler.step()
    run.projection.completed(run.step, stats.pop("observed_microbatches"))
    if bad == "lr":
        session.optimizer.param_groups[1]["lr"] *= 2
    else:
        session.optimizer.state[session.model.bias][bad].fill_(float("nan") if bad == "exp_avg" else -1)
    with pytest.raises((ValueError, FloatingPointError), match="AdamW"):
        run.save()
    assert training.runtime._digest(args.job / "last.pt") == before


def test_readback_refuses_inconsistent_signature_schema_or_moment_diagnostics(case):
    session, args = case.fresh("readback")
    case.control.stop = 16
    case.execute(session, args)
    fresh, other = case.fresh("verifier")
    verifier = training._Run(fresh, other, case.spec, case.baseline, .75)
    saved = training.runtime._load(args.job / "last.pt")
    verifier.verify(saved)
    for key in ("signature", "schema"):
        with pytest.raises(ValueError, match="signature or schema"):
            verifier.verify(dict(saved, **{key: {"wrong": True}}))
    saved["optimizer"]["state"][0]["exp_avg"].zero_()
    with pytest.raises(ValueError, match="diagnostic mismatch"):
        verifier.verify(saved)
