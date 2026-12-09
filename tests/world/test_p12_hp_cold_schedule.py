from copy import deepcopy
from dataclasses import replace
import json

import pytest
import torch

from scripts.amhf_p12.hp_schedule import (
    COLD_REVISION,
    CommittedCoverage,
    CoverageGatedAdaptivePlateau,
    CoveragePlateauConfig,
    PlateauConfig,
    WarmupPlateau,
)


def create_schedule(config=None):
    config = CoveragePlateauConfig() if config is None else config
    parameters = [torch.nn.Parameter(torch.ones(1, dtype=torch.float64)) for _ in range(2)]
    optimizer = torch.optim.AdamW([
        {"params": parameters[:1], "lr": config.peak_lr},
        {"params": parameters[1:], "lr": config.peak_lr / 4},
    ])
    return parameters, optimizer, CoverageGatedAdaptivePlateau(optimizer, config)


def monitor(schedule, score, *, admissible=True):
    schedule.step()
    coverage = CommittedCoverage(schedule.updates, 4096 + schedule.updates, 1000, 24)
    return schedule.observe(score, coverage, admissible)


def test_cold_warmup_uses_actual_successful_updates_and_preserves_group_multipliers():
    _, _, schedule = create_schedule()
    rates = []
    for _ in range(256):
        rates.append(schedule.get_last_lr())
        schedule.step()
    assert rates[0] == [1e-5, 2.5e-6]
    assert rates[-1] == [2e-4, 5e-5]
    assert all(next_rate[0] > current[0] for current, next_rate in zip(rates, rates[1:]))
    assert rates[55][0] == pytest.approx(1e-5 + (2e-4 - 1e-5) * 55 / 255)
    assert schedule.get_last_lr() == rates[-1]


def test_gate_requires_warmup_and_all_three_coverage_dimensions():
    cfg = CoveragePlateauConfig(warmup_updates=2)
    _, _, schedule = create_schedule(cfg)
    # A finite admissible early checkpoint can still contribute to run_best.
    assert schedule.observe(.9, CommittedCoverage(0, 0, 0, 0), True)["run_best_updated"]
    for row in (
        CommittedCoverage(1, 2000, 700, 20),
        CommittedCoverage(2, 4095, 999, 23),
        CommittedCoverage(3, 4096, 999, 23),
        CommittedCoverage(4, 4096, 1000, 23),
    ):
        schedule.step()
        assert not schedule.observe(1., row, True)["coverage_gate_open"]
        assert schedule.plateau_bad_checks == schedule.reductions == 0
    schedule.step()
    decision = schedule.observe(1., CommittedCoverage(5, 4096, 1000, 24), True)
    assert decision["coverage_gate_open"] and not decision["significant_improvement"]
    assert schedule.run_best == schedule.significant_reference == .9
    assert schedule.significant_update == 0 and schedule.plateau_bad_checks == 0


def test_significant_reference_stays_separate_from_small_run_best_improvements():
    _, _, schedule = create_schedule(CoveragePlateauConfig(warmup_updates=0))
    monitor(schedule, 100.)
    assert monitor(schedule, 99.8)["run_best_updated"]
    assert monitor(schedule, 99.6)["run_best_updated"]
    assert schedule.significant_reference == 100.
    assert schedule.plateau_bad_checks == 2
    exact = monitor(schedule, 99.5)
    assert exact["significant_improvement"]
    assert schedule.significant_reference == schedule.run_best == 99.5
    assert schedule.plateau_bad_checks == 0
    assert not monitor(schedule, 99.4, admissible=False)["run_best_updated"]


def test_second_decay_includes_cooldown_in_six_later_stale_checks():
    _, _, schedule = create_schedule(CoveragePlateauConfig(warmup_updates=0))
    monitor(schedule, 1.)
    for _ in range(3):
        assert not monitor(schedule, 1.)["reduced_lr"]
    assert monitor(schedule, 1.)["reduced_lr"]
    assert schedule.get_last_lr() == [1e-4, 2.5e-5]
    for _ in range(2):
        monitor(schedule, 1.)
        assert schedule.plateau_bad_checks == 0
    assert schedule.cooldown == 0
    for _ in range(3):
        assert not monitor(schedule, 1.)["reduced_lr"]
    assert monitor(schedule, 1.)["reduced_lr"]
    assert schedule.get_last_lr() == [5e-5, 1.25e-5]
    assert schedule.exhausted_bad_checks == 0
    for i in range(6):
        result = monitor(schedule, 1.)
        assert schedule.exhausted_bad_checks == i + 1
        assert result["stop_reason"] == (None if i < 5 else "NO_SIGNIFICANT_PROGRESS")
    assert schedule.reductions == 2
    with pytest.raises(RuntimeError, match="stop"):
        schedule.step()


def test_exhausted_stall_resets_only_on_significant_improvement_and_honors_lr_floor():
    cfg = CoveragePlateauConfig(warmup_updates=0, floor_lr=5e-5, start_lr=5e-5,
                                reduce_factor=.1, patience_checks=1)
    _, _, schedule = create_schedule(cfg)
    monitor(schedule, 1.)
    assert monitor(schedule, 1.)["reduced_lr"]
    assert schedule.get_last_lr() == [5e-5, 1.25e-5]
    for score in (.999, .998, .997):
        monitor(schedule, score)
    assert schedule.reductions == 1 and schedule.exhausted_bad_checks == 3
    assert monitor(schedule, .994)["significant_improvement"]
    assert schedule.reductions == 1 and schedule.exhausted_bad_checks == 0


@pytest.mark.parametrize("event", [{"fatal": True}, {"score": float("nan")}, {"score": float("inf")}])
def test_fatal_numerical_signals_do_not_wait_for_warmup_or_coverage(event):
    _, optimizer, schedule = create_schedule()
    result = schedule.observe(**event)
    assert result["stop_reason"] == "FATAL_NUMERICAL"
    assert schedule.updates == 0 and schedule.last_coverage is None
    _, restored_optimizer, restored = create_schedule()
    restored_optimizer.load_state_dict(deepcopy(optimizer.state_dict()))
    restored.load_state_dict(json.loads(json.dumps(schedule.state_dict())))
    assert restored.state_dict() == schedule.state_dict()


def test_rejects_duplicate_wrong_and_decreasing_coverage_without_mutation():
    _, _, schedule = create_schedule()
    monitor(schedule, 1.)
    before = schedule.state_dict()
    with pytest.raises(ValueError, match="exact committed"):
        schedule.observe(1., CommittedCoverage(1, 4097, 1000, 24), True)
    assert schedule.state_dict() == before
    schedule.step()
    before = schedule.state_dict()
    for coverage in (
        CommittedCoverage(1, 4098, 1000, 24),
        CommittedCoverage(2, 4098, 999, 24),
    ):
        with pytest.raises(ValueError):
            schedule.observe(1., coverage, True)
    assert schedule.state_dict() == before


def test_cold_optimizer_and_schedule_resume_match_uninterrupted_synthetic_state():
    cfg = CoveragePlateauConfig(warmup_updates=0, patience_checks=1)
    params, optimizer, schedule = create_schedule(cfg)

    def advance(parameters, current_optimizer, current_schedule, score):
        current_optimizer.zero_grad(set_to_none=True)
        loss = sum((entry - .3).square().sum() for entry in parameters)
        loss.backward()
        current_optimizer.step()
        return monitor(current_schedule, score)

    for score in (1., 1., 1.):
        advance(params, optimizer, schedule, score)
    saved = json.loads(json.dumps(schedule.state_dict()))
    assert saved["revision"] == COLD_REVISION and saved["cooldown"] == 1
    resumed_params, resumed_optimizer, resumed = create_schedule(cfg)
    with torch.no_grad():
        for dst, src in zip(resumed_params, params, strict=True):
            dst.copy_(src)
    resumed_optimizer.load_state_dict(deepcopy(optimizer.state_dict()))
    resumed.load_state_dict(saved)
    for score in (1., 1., .994, .994, .994):
        assert advance(params, optimizer, schedule, score) == advance(
            resumed_params, resumed_optimizer, resumed, score)
    assert schedule.state_dict() == resumed.state_dict()
    for expected, actual in zip(params, resumed_params, strict=True):
        assert torch.equal(actual, expected)
        for key in ("step", "exp_avg", "exp_avg_sq"):
            assert torch.equal(optimizer.state[expected][key], resumed_optimizer.state[actual][key])


def test_rejects_mixed_version_and_impossible_or_wrong_lr_checkpoint():
    cfg = CoveragePlateauConfig(warmup_updates=0, patience_checks=1)
    parameters, optimizer, schedule = create_schedule(cfg)
    monitor(schedule, 1.)
    monitor(schedule, 1.)
    legacy_optimizer = torch.optim.AdamW(parameters, lr=1e-4)
    legacy = WarmupPlateau(legacy_optimizer, PlateauConfig(warmup_updates=0))
    with pytest.raises(ValueError, match="identity"):
        schedule.load_state_dict(legacy.state_dict())
    with pytest.raises(ValueError, match="identity"):
        schedule.load_state_dict(dict(schedule.state_dict(), config={"missing": True}))
    tampered = replace(schedule.last_coverage, optimizer_updates=schedule.updates-1)
    with pytest.raises(ValueError, match="boundary"):
        schedule.load_state_dict(dict(schedule.state_dict(), last_coverage=vars(tampered)))
    with pytest.raises(ValueError, match="rates disagree"):
        schedule.load_state_dict(dict(schedule.state_dict(), reductions=2))
    optimizer.param_groups[0]["lr"] *= .9
    with pytest.raises(ValueError, match="rates disagree"):
        schedule.load_state_dict(schedule.state_dict())


def test_resume_terminal_plateau_preserves_stop_and_rejects_repeated_decision():
    cfg = CoveragePlateauConfig(warmup_updates=0, max_reductions=0, exhausted_stop_checks=2)
    _, optimizer, schedule = create_schedule(cfg)
    # Zero is an admissible monitor score, but repeating it is no improvement.
    assert monitor(schedule, 0.)["run_best_updated"]
    assert not monitor(schedule, 0.)["significant_improvement"]
    assert monitor(schedule, 0.)["stop_reason"] == "NO_SIGNIFICANT_PROGRESS"
    _, restored_optimizer, restored = create_schedule(cfg)
    restored_optimizer.load_state_dict(deepcopy(optimizer.state_dict()))
    restored.load_state_dict(json.loads(json.dumps(schedule.state_dict())))
    assert restored.state_dict() == schedule.state_dict()
    with pytest.raises(RuntimeError, match="stop"):
        restored.observe(fatal=True)


def test_nonadmissible_cold_monitor_cannot_block_plateau_indefinitely():
    cfg = CoveragePlateauConfig(warmup_updates=0, patience_checks=1, max_reductions=1,
                                exhausted_stop_checks=2)
    _, _, schedule = create_schedule(cfg)
    assert monitor(schedule, None, admissible=False)["reduced_lr"]
    assert schedule.run_best is None and schedule.significant_reference is None
    assert monitor(schedule, None, admissible=False)["stop_reason"] is None
    assert monitor(schedule, None, admissible=False)["stop_reason"] == "NO_SIGNIFICANT_PROGRESS"
