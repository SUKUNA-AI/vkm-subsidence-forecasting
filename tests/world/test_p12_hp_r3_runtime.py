"""Synthetic CPU-only paired TRAIN and crash recovery checks; no optimizer runs."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from scripts.amhf_p12 import hp_coverage, hp_r3_runtime as r3
from scripts.amhf_p12.hp_plan_binding import HPCheckpointCoverage
from scripts.amhf_p12.hp_schedule import CommittedCoverage, CoverageGatedAdaptivePlateau, CoveragePlateauConfig
from test_p12_hp_focus_window import inputs
from test_p12_hp_plan_binding import _load, prepared


def _row(operator="a", parent="p", value=.5, **changes):
    return dict(dict(operator_id=operator, parent_id=parent, stage_id="s", recipe_index=1,
                     q_raw=value, q_guarded=value / 2, raw_residual=value, guarded_residual=value / 2,
                     raw_energy=value, guarded_energy=value / 2, scale=1., physical_ok=True,
                     resolved_gain=True), **changes)


def test_paired_operator_rank_and_strict_pilot():
    ref = [_row("a", str(i), 1.) for i in range(19)] + [_row("b", "p", 1.)]
    now = [_row("a", str(i), .1) for i in range(19)] + [_row("b", "p", .8)]
    gate = r3.pilot_gate(now[::-1], ref)
    assert gate["passed"] and gate["decision"] == "GO"
    assert gate["rank"] == pytest.approx((.08125, .225, .8, -.9))
    assert gate["candidate"]["macro"]["q_raw"] == pytest.approx(.45)
    assert gate["candidate"]["tail_count"] == 2
    assert gate == r3.pilot_gate(now, ref[::-1])
    assert not r3.pilot_gate(ref, ref)["passed"]
    now[-1] = _row("b", "p", 1.01)
    result = r3.monitor_summary(now, ref)
    assert not result["admissible"]
    assert "b:guarded_residual.mean" in result["vetoes"]


@pytest.mark.parametrize("change", [
    {"guarded_energy": .55}, {"raw_energy": 1.1}, {"scale": .01}, {"physical_ok": False},
    {"resolved_gain": False}, {"q_guarded": .55}, {"q_raw": 1.}, {"raw_residual": 1.01},
])
def test_one_failed_gate_blocks_pilot(change):
    result = r3.pilot_gate([_row(**change)], [_row(value=1.)])
    assert not result["passed"] and result["vetoes"] and result["decision"] == "HOLD"


@pytest.mark.parametrize("bad", [
    [], [_row(), _row()], [_row(recipe_index=True)], [_row(physical_ok=1)], [_row(q_raw=float("nan"))],
    [_row(q_guarded=-1.)], [_row(scale=float("inf"))], [_row(stage_id="other")], [_row(split="dev")],
    [_row(carrier="B08")], [_row(operator="other")],
])
def test_reject_incomplete_or_changed_population(bad):
    with pytest.raises(ValueError):
        r3.monitor_summary(bad, [_row()])


def test_score_squares_tasks_then_averages_with_equal_operator_weights():
    ref = [_row("a", "1", 2.), _row("a", "2", 2.), _row("b", "3", 2.)]
    now = [_row("a", "1", .4), _row("a", "2", .8), _row("b", "3", .2)]
    result = r3.monitor_summary(now, ref)
    assert result["admissible"]
    assert result["candidate"]["operators"]["a"]["q_guarded_squared"]["mean"] == pytest.approx(.10)
    assert result["score"] == pytest.approx(((.2**2 + .4**2) / 2 + .1**2) / 2)
    assert result["rank"] == pytest.approx((.055, .4, .3, -.6))
    assert result["score"] != pytest.approx((.3**2 + .1**2) / 2)
    assert result["score"] != pytest.approx((.2**2 + .4**2 + .1**2) / 3)


def test_no_fabricated_zero_denominator():
    ref = [_row(value=0.)]
    result = r3.pilot_gate(ref, ref)
    assert result["score"] == 0. and result["rank"] is None and not result["passed"]
    assert not r3.monitor_summary([_row()], ref)["admissible"]


@pytest.fixture
def run(prepared, tmp_path):
    bound = _load(prepared)
    out = tmp_path / "r3"
    out.mkdir()
    projection = HPCheckpointCoverage(bound, out)
    config = CoveragePlateauConfig(warmup_updates=0, evaluation_interval=1, min_presentations=1,
                                   min_operator_links=1, min_unique_parents=1)
    optimizer = SimpleNamespace(param_groups=[dict(lr=config.peak_lr)])
    schedule = CoverageGatedAdaptivePlateau(optimizer, config)
    report = {}

    def payload():
        n = schedule.updates
        return dict(model={"step": n}, optimizer=dict(param_groups=deepcopy(optimizer.param_groups)),
                    scheduler=schedule.state_dict(), cursor=dict(completed_steps=n),
                    hp_plan_cursor=bound.cursor(n).as_dict(), rng={}, report=report,
                    best=float("inf") if schedule.run_best is None else schedule.run_best,
                    run_config=dict(hp_plan_sha256=bound.plan_sha256, hp_schedule_sha256=bound.schedule_sha256,
                                    bank_sha256=projection.plan["bank"]["sha256"]))

    def advance():
        schedule.step()
        n = schedule.updates
        projection.completed(n, projection.plan["window"][n - 1])
        cursor = bound.cursor(n)
        ops = {g for update in bound.order[:n] for g, _ in update}
        return CommittedCoverage(n, cursor.presentations, cursor.unique_parents, len(ops))

    def select(seen, value=.5):
        result = r3.observe_monitor(schedule, r3.monitor_summary([_row(value=value)], [_row(value=1.)]), seen)
        assert result["run_best_updated"]
        return r3.save_boundary(out, payload(), projection, select=True)

    def restart():
        fresh = HPCheckpointCoverage(bound, out)
        return r3.recover_boundary(out, fresh)

    return SimpleNamespace(**locals())


def test_initial_publish_then_repeated_same_step_lineage_and_later_selection(run):
    out, p = run.out, run.projection
    r3._write(out / "last.pt", run.payload())  # trainer's pristine initial directory
    seen = run.advance()
    r3.save_boundary(out, run.payload(), p)  # pre-monitor coverage barrier
    original = r3._digest(out / "last.pt")
    run.select(seen)
    for i in range(3):
        run.report["note"] = i
        saved = r3.save_boundary(out, run.payload(), p)
        assert saved[p.PARENT_FIELD] == original
        assert run.restart() == saved
    assert len(hp_coverage.load(p.path)["commits"]) == 1
    run.select(run.advance(), value=.3)
    latest = run.restart()
    selected = r3._load(out / "selected.pt")
    assert selected["report"]["selected_optimizer_step"] == selected["scheduler"]["run_best_update"] == 2
    assert "selected_checkpoint_sha256" not in selected["report"]
    assert latest["report"]["selected_checkpoint_sha256"] == r3._digest(out / "selected.pt")
    assert latest["model"] == selected["model"]
    ledger = hp_coverage.load(p.path)
    assert len(ledger["commits"]) == 2 and ledger["commits"][0]["checkpoint_sha256"] == original
    assert ledger["commits"][1]["checkpoint_sha256"] == r3._digest(out / "last.pt")


@pytest.mark.parametrize("fault", ["before_last", "before_coverage", "before_selected"])
def test_crash_replays_only_committed_transaction(run, monkeypatch, fault):
    run.select(run.advance())
    old = r3._digest(run.out / "selected.pt")
    write = r3._write
    replace = r3.Path.replace

    def write_fault(path, payload):
        if path.name == "last.pt":
            raise OSError("crash")
        write(path, payload)

    def coverage_fault(*args, **kwargs):
        raise OSError("crash")

    def selection_fault(path, target):
        if target.name == "selected.pt":
            raise OSError("crash")
        return replace(path, target)

    with monkeypatch.context() as patch:
        if fault == "before_last":
            patch.setattr(r3, "_write", write_fault)
        elif fault == "before_coverage":
            patch.setattr(hp_coverage, "commit_completed_atomic", coverage_fault)
        else:
            patch.setattr(r3.Path, "replace", selection_fault)
        with pytest.raises(OSError, match="crash"):
            run.select(run.advance(), .25)
    assert r3._digest(run.out / "selected.pt") == old
    last = run.restart()
    assert run.restart() == last
    n = 1 if fault == "before_last" else 2
    assert len(hp_coverage.load(run.projection.path)["commits"]) == n
    assert last["report"]["selected_checkpoint_sha256"] == r3._digest(run.out / "selected.pt")
    assert r3._load(run.out / "selected.pt")["report"]["selected_optimizer_step"] == n
    assert last["cursor"]["completed_steps"] == n


def test_reject_corrupt_selection_before_projection(run, monkeypatch):
    def fail(*args):
        raise OSError("crash")

    with monkeypatch.context() as patch:
        patch.setattr(r3, "_finish", fail)
        with pytest.raises(OSError):
            run.select(run.advance())
    (run.out / ".selection_pending.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="selection"):
        run.restart()
    assert not run.projection.path.exists()


@pytest.mark.parametrize("bad", ["lr", "best", "updates", "observation", "rank", "cursor", "plan"])
def test_invalid_checkpoint_never_replaces_last(run, bad):
    run.select(run.advance())
    before = r3._digest(run.out / "last.pt")
    data = run.payload()
    if bad == "lr":
        data["optimizer"]["param_groups"][0]["lr"] *= .5
    elif bad == "best":
        data["best"] += .25
    elif bad == "updates":
        data["scheduler"]["updates"] += 1
    elif bad == "observation":
        data["scheduler"]["last_coverage"]["operator_links"] += 1
    elif bad == "rank":
        data["scheduler"]["run_best_rank"] = (.1, .2, .3, .4)
    elif bad == "cursor":
        data["cursor"]["completed_steps"] = 2
    else:
        data["run_config"]["bank_sha256"] = "0"*64
    with pytest.raises(ValueError):
        r3.save_boundary(run.out, data, run.projection)
    assert r3._digest(run.out / "last.pt") == before


def test_rank_ties_restore_and_earliest_step(run):
    ref = [_row(value=1.), _row("b", value=2., guarded_residual=2.)]
    first = r3.monitor_summary([_row(), _row("b", value=1., guarded_residual=1.)], ref)
    second = r3.monitor_summary([_row(value=1.), _row("b", value=.5, guarded_residual=.5)], ref)
    assert first["score"] == second["score"] and second["rank"] < first["rank"]
    for decision, improved in [(first, True), (second, True), (second, False)]:
        event = r3.observe_monitor(run.schedule, decision, run.advance())
        assert event["run_best_updated"] is improved
        r3.save_boundary(run.out, run.payload(), run.projection, select=improved)
    restored = run.restart()
    assert restored["scheduler"]["run_best_rank"] == second["rank"]
    assert restored["report"]["selected_optimizer_step"] == 2


def test_repeated_save_rejects_rewritten_earlier_receipt(run):
    run.select(run.advance())
    run.advance()
    r3.save_boundary(run.out, run.payload(), run.projection)
    r3.save_boundary(run.out, run.payload(), run.projection)
    ledger = hp_coverage.load(run.projection.path)
    ledger["commits"][0]["checkpoint_sha256"] = "0"*64
    hp_coverage.save_atomic(run.projection.path, ledger)
    with pytest.raises(ValueError, match="lineage"):
        run.restart()
