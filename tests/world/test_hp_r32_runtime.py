"""Synthetic CPU counters only. No optimizer steps or real model inputs."""
from copy import deepcopy
from dataclasses import replace
import json
import sys
from types import SimpleNamespace

import pytest

from scripts.amhf_p12 import hp_r32_gates as gates, hp_r3_runtime as runtime, hp_r3_training as training
from test_hp_r3_training import bound, case, _rows


def _monitor(value, *, historical=False):
    rows = _rows(value)
    for i, row in enumerate(rows):
        for key in gates._LABELS:
            row.setdefault(key, "fixture")
        for key in gates._ERRORS:
            row.setdefault(key, value)
        row.update(recipe_id=f"held-{i}", parent_id=f"monitor-{i}", stage=0, carrier="B16",
                   recipe_index=i, parent_index=i, dt_s=5, b_norm=2., r_norm=1.,
                   anchor_energy_ok=True, anchor_weights=[0., 1.], alpha=1., learned_used=True,
                   force_cosine=.25)
        if not historical:
            row.update(q_standalone=value, work=1., curvature=2., alpha_r=1.,
                       ray_reason="IMPROVED", ray_policy="free")
    return rows


def _diagnostics():
    return dict(orientation=.75, certified=.25, alpha_mean=.25, alpha_positive=4,
                ray_reasons={"IMPROVED": 4, "INACTIVE_RAY": 4}, ray_policies={"free": 4, "fallback": 4},
                ray_microbatches=[dict(micro=i, reasons={"IMPROVED": 1, "INACTIVE_RAY": 1},
                                       policies={"free": 1, "fallback": 1}) for i in range(4)])


@pytest.fixture
def pilot(case, monkeypatch):
    state = case.control
    session, args = case.fresh("warm")
    session.identity.update(schema=gates.SCHEMA)
    spec = dict(schema=gates.SCHEMA, peak_lr=2e-4, pilot_updates=512, main_seconds=0)
    warm, original = _monitor(1.), _monitor(2., historical=True)
    state.observations = {0: deepcopy(warm), **{step: _monitor(.5) for step in gates.CHECKS}}
    state.begin = 0

    def begin(s, a, cfg, base, clip_norm):
        assert s is session and a is args and cfg is spec and base is warm and clip_norm == .75
        state.begin += 1
        if state.begin != 1:
            raise PermissionError("consumed")
        assert not (args.job / "last.pt").exists()

    permit = SimpleNamespace(original_baseline=original, begin=begin)

    def require_permit(token, owner):
        if token is not permit or owner is not session:
            raise PermissionError("unbound")

    def groups(s, offsets, *, clip_norm, projection, permit):
        require_permit(permit, s)
        assert state.begin == 1
        for offset, stats in case.groups(s, offsets, clip_norm=clip_norm, projection=projection):
            stats.update(_diagnostics())
            yield offset, stats

    def observe(monitor, model):
        step = int(model.weight.item())
        state.measured.append(step)
        return state.observations[step]

    monkeypatch.setitem(sys.modules, "scripts.amhf_p12.hp_r32_launch", SimpleNamespace(require_permit=require_permit))
    monkeypatch.setitem(sys.modules, "scripts.amhf_p12.hp_r3_update", SimpleNamespace(groups=groups))
    monkeypatch.setattr(training, "monitor_rows", observe)

    def execute(**options):
        return training.train(session, args, spec, baseline=warm, clip_norm=.75,
                              **dict({"permit": permit}, **options))

    return SimpleNamespace(**locals())


def test_initial_diagnostic_and_verified_readback_only(pilot):
    p = pilot
    p.spec.update(pilot_updates=0)
    run = training._Run(p.session, p.args, p.spec, p.warm, .75)
    run.initial()
    assert run.result("INITIAL_CHECKPOINT_OK")["completed_steps"] == 0
    assert not p.state.calls and not p.state.begin
    with pytest.raises(PermissionError):
        run.resume(p.args.job, pilot=True)
    fresh = training.HPCheckpointCoverage(p.session.bound, p.args.job)
    with pytest.raises(ValueError, match="verified live"):
        runtime.recover_boundary(p.args.job, fresh)
    saved = runtime._load(p.args.job / "last.pt")
    saved["model"]["weight"].fill_(2.)
    runtime._write(p.args.job / "last.pt", saved)
    with pytest.raises(ValueError, match="verified live"):
        run.restore()
    assert p.session.model.weight.item() == 0


@pytest.mark.parametrize("fault", ["main", "resume", "prefix", "missing", "foreign", "session", "spec", "budget"])
def test_scope_fails_before_updates(pilot, fault):
    p = pilot
    options = {}
    if fault == "main":
        p.args.action = "continue"
    if fault == "resume":
        p.args.resume = p.args.job
    if fault == "prefix":
        options["prefix"] = p.args.job
    if fault in ("missing", "foreign"):
        options["permit"] = None if fault == "missing" else object()
    if fault == "session":
        p.session.identity["schema"] = "old"
    if fault == "spec":
        p.spec["schema"] = "old"
    if fault == "budget":
        p.spec["main_seconds"] = 1
    with pytest.raises((ValueError, PermissionError)):
        p.execute(**options)
    assert not p.state.calls and not p.state.begin


def test_paired_warm_selection_and_step_zero(pilot):
    p = pilot
    result = p.execute()
    assert result["status"] == "PILOT_PASSED" and result["pilot_passed"]
    assert result["selected_optimizer_step"] == 512 and result["coverage"]["unique_parents"] == 4096
    assert not result["main_allowed"] and not result["resume_allowed"]
    assert p.state.measured == [0, 64, 128, 256, 512]
    assert len(p.state.calls) == 512 and p.state.begin == 1
    selected = runtime._load(p.args.job / "selected.pt")
    assert selected["model"]["weight"].item() == 512
    assert selected["scheduler"]["run_best_rank"] == (.0625, .25, .5, -.5)
    assert selected["scheduler"]["run_best_update"] == 512
    assert selected["report"]["slices_passed"] and not selected["report"]["pilot_passed"]
    changed = deepcopy(selected)
    changed["optimizer"]["state"][0]["exp_avg"].neg_()
    with pytest.raises(ValueError, match="exp_avg"):
        runtime.verify_state(changed, selected)


@pytest.mark.parametrize(("slice_step", "veto"), [(256, "original"), (512, "warm"), (256, "standalone")])
def test_one_veto_prevents_any_selection(pilot, slice_step, veto):
    p = pilot
    if veto == "original":
        p.original[:] = _monitor(.45, historical=True)
        p.state.observations[512] = _monitor(.4)
    elif veto == "warm":
        p.state.observations[slice_step] = deepcopy(p.warm)
    else:
        p.state.observations[slice_step][0]["q_standalone"] = 1.01
    result = p.execute()
    assert result["status"] == "PILOT_HOLD" and not result["pilot_passed"]
    assert result["selected_sha256"] is None and not (p.args.job / "selected.pt").exists()
    log = [json.loads(line) for line in (p.args.job / "monitor.jsonl").read_bytes().splitlines()]
    assert next(row for row in log if row["step"] == slice_step)["paired_vetoes"][veto]


@pytest.mark.parametrize("key", ["alpha", "q_anchor", "q_standalone", "raw_energy", "local_motion", "work",
                                  "alpha_r", "curvature", "physical_ok", "learned_used", "anchor_energy_ok"])
@pytest.mark.parametrize("value", [None, float("nan")])
def test_missing_or_unresolved_diagnostic(key, value):
    rows = _monitor(.5)
    if value is None:
        del rows[-1][key]
    else:
        rows[-1][key] = value
    with pytest.raises(ValueError):
        gates.check_slice(rows, _monitor(1.), _monitor(2., historical=True))


@pytest.mark.parametrize("key", ["learned_used", "resolved_gain", "alpha"])
def test_contradictory_flags(key):
    rows = _monitor(.5)
    rows[0][key] = 0. if key == "alpha" else False
    with pytest.raises(ValueError, match="learned"):
        gates.validate_rows(rows)


def test_wrong_warm_reference_or_coverage_cannot_advance(pilot):
    p = pilot
    p.state.observations[0][0]["q_anchor"] = 2.
    with pytest.raises(ValueError, match="Step-zero"):
        p.execute()
    assert not p.state.calls and p.state.begin == 1
    with pytest.raises(PermissionError, match="consumed"):
        p.execute()


def test_bad_parent_prefix(pilot):
    p = pilot
    seq = list(p.session.bound._prefix)
    seq[256] = (2048, 2047)
    p.session.bound = replace(p.session.bound, _prefix=tuple(seq))
    with pytest.raises(ValueError, match="coverage"):
        p.execute()
    assert not p.state.calls


def test_bad_update_and_midgroup_expiry(pilot, monkeypatch):
    p = pilot
    with pytest.raises(FloatingPointError):
        gates.check_update(dict(loss=.5, grad_norm=.1, raw_q2=.75, guard_q2=.25,
                                clipped=False, elapsed_s=.01), .75)

    def expire(session, offsets, **options):
        for offset in offsets:
            if offset == 0:
                raise TimeoutError("before step")
            yield offset, {}

    monkeypatch.setattr(sys.modules["scripts.amhf_p12.hp_r3_update"], "groups", expire)
    with pytest.raises(TimeoutError, match="before step"):
        p.execute()
    assert not p.state.calls and runtime._load(p.args.job / "last.pt")["cursor"]["completed_steps"] == 0


@pytest.mark.parametrize("fault", ["physical", "stop", "late_budget"])
def test_stop_cannot_pass(pilot, monkeypatch, fault):
    p = pilot
    if fault == "physical":
        p.state.observations[64][0]["physical_ok"] = False
        expected, step = "STOP_PHYSICAL", 64
    elif fault == "stop":
        p.state.stop = 512
        expected, step = "STOP_REQUESTED", 512
    else:
        monkeypatch.setattr(training, "monotonic",
                            lambda: 5400. if (p.args.job / "selected.pt").exists() else 0.)
        expected, step = "PARTIAL_TIMEBOX", 512
    result = p.execute()
    assert result["status"] == expected and not result["pilot_passed"] and result["completed_steps"] == step
    assert not runtime._load(p.args.job / "last.pt")["report"]["pilot_passed"]
    if fault != "late_budget":
        assert result["selected_sha256"] is None


@pytest.mark.parametrize("fault", ["log", "selected", "last", "ledger"])
def test_failed_readback_cannot_report_success(pilot, monkeypatch, fault):
    p = pilot
    original = training._Run.result

    def before_result(run, status):
        assert status == "PILOT_PASSED"
        if fault == "log":
            path = run.job / "monitor.jsonl"
            lines = path.read_text(encoding="utf-8").splitlines()
            observation = json.loads(lines[2])
            del observation["rows"][0]["q_anchor"]
            lines[2] = json.dumps(observation)
            path.write_text(chr(10).join(lines), encoding="utf-8")
        elif fault == "ledger":
            ledger = run.projection._read_projection()
            ledger["committed"]["unique_recipes"][0] = "unknown"
            run.projection.path.write_text(json.dumps(ledger), encoding="utf-8")
        else:
            path = run.job / (fault + ".pt")
            saved = runtime._load(path)
            saved["model"]["weight"].neg_()
            runtime._write(path, saved)
        return original(run, status)

    monkeypatch.setattr(training._Run, "result", before_result)
    with pytest.raises(ValueError):
        p.execute()


def test_selection_compared_even_if_its_digest_is_recomputed(pilot, monkeypatch):
    writer = runtime._write

    def corrupt(path, payload):
        if path.name == ".selection_pending.pt":
            payload = deepcopy(payload)
            payload["model"]["weight"].neg_()
        writer(path, payload)

    monkeypatch.setattr(runtime, "_write", corrupt)
    with pytest.raises(ValueError, match="model.weight"):
        pilot.execute()
    assert not (pilot.args.job / "selected.pt").exists()


def test_standalone_exact_quantile_and_tail():
    rows = _monitor(.5)
    for i, row in enumerate(rows):
        row["q_standalone"] = float(i)
    assert gates.standalone(rows) == dict(macro=59.5, p95=113., tail_mean=113.5, maximum=119.)


@pytest.mark.parametrize("fault", ["unresolved", "policy", "coefficient"])
def test_invalid_ray_is_not_a_valid_fallback(fault):
    rows = _monitor(.5)
    row = rows[-1]
    row.update(alpha=0., learned_used=False, resolved_gain=False, ray_policy="fallback", ray_reason="INACTIVE_RAY")
    gates.validate_rows(rows)
    if fault == "unresolved":
        row["ray_reason"] = "UNRESOLVED_ARITHMETIC"
    elif fault == "policy":
        row["ray_policy"] = "free"
    else:
        rows[0]["alpha_r"] = .9
    with pytest.raises(ValueError, match="ray"):
        gates.validate_rows(rows)

@pytest.mark.parametrize("fault", ["absent", "missing", "order", "counts", "fatal", "active"])
def test_microbatch_receipts(fault):
    stats = dict(loss=.5, grad_norm=.1, raw_q2=.75, guard_q2=.25, clipped=False, elapsed_s=.01,
                 **_diagnostics())
    gates.check_update(stats, .75)
    if fault == "absent":
        del stats["ray_microbatches"]
    elif fault == "missing":
        stats["ray_microbatches"][0]["policies"] = {"free": 1}
    elif fault == "order":
        stats["ray_microbatches"].reverse()
    elif fault == "counts":
        stats["ray_reasons"]["IMPROVED"] = 3
    elif fault == "active":
        stats["alpha_positive"] = 3
    else:
        stats["ray_reasons"] = {"IMPROVED": 4, "INVALID_VECTOR": 4}
        for batch in stats["ray_microbatches"]:
            batch["reasons"] = {"IMPROVED": 1, "INVALID_VECTOR": 1}
    with pytest.raises(ValueError):
        gates.check_update(stats, .75)


def test_contradictory_acceptance_and_refusal():
    rows = _monitor(1.)
    rows[0]["ray_reason"] = "FREE_ENERGY_REJECTED"
    with pytest.raises(ValueError):
        gates.validate_rows(rows)
