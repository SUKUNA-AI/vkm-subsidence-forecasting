from copy import deepcopy
from io import BytesIO
from math import sqrt

import pytest
import torch

from scripts.amhf_p12.hp_objective import HPObjectiveConfig
from scripts.amhf_p12.hp_schedule import PlateauConfig, WarmupPlateau
from scripts.amhf_p12.sparse_train import SparseObjective


def optimizer_and_schedule(config):
    weights = [torch.nn.Parameter(torch.ones(2)), torch.nn.Parameter(torch.ones(1))]
    groups = [{"params": [weights[0]], "lr": 1e-4}, {"params": [weights[1]], "lr": 5e-5}]
    optimizer = torch.optim.AdamW(groups)
    return optimizer, WarmupPlateau(optimizer, config)


def test_plateau_reduction_and_checkpoint_preserve_group_ratios():
    config = PlateauConfig(warmup_updates=2, plateau_checks=2)
    optimizer, scheduler = optimizer_and_schedule(config)
    assert scheduler.get_last_lr() == pytest.approx([5e-5, 2.5e-5])
    scheduler.step()
    scheduler.observe(improved=False, vetoed=True)
    assert scheduler.bad_checks == 0
    scheduler.step()
    scheduler.observe(improved=False, vetoed=False)
    scheduler.step()
    scheduler.observe(improved=False, vetoed=False)
    assert scheduler.get_last_lr() == pytest.approx([5e-5, 2.5e-5])
    restored_optimizer, restored = optimizer_and_schedule(config)
    restored_optimizer.load_state_dict(deepcopy(optimizer.state_dict()))
    restored.load_state_dict(deepcopy(scheduler.state_dict()))
    for route in (scheduler, restored):
        route.step()
        route.observe(improved=True, vetoed=False)
        assert route.cooldown == route.bad_checks == 0
    assert scheduler.state_dict() == restored.state_dict()
    tampered = {**scheduler.state_dict(), "decay": .25}
    with pytest.raises(ValueError, match="rates disagree"):
        restored.load_state_dict(tampered)


@pytest.mark.parametrize("vetoed,reason", [(True, "CONSECUTIVE_VETOES"), (False, "NO_ACCEPTED_IMPROVEMENT")])
def test_development_stops_even_when_scores_vary(vetoed, reason):
    _, scheduler = optimizer_and_schedule(PlateauConfig(warmup_updates=0, plateau_checks=1,
                                                       stop_checks=3, stop_vetoes=3))
    for _ in range(3):
        scheduler.step()
        scheduler.observe(improved=False, vetoed=vetoed)
    assert scheduler.stop_reason == reason
    with pytest.raises(RuntimeError, match="stop"):
        scheduler.step()


def test_warmup_vetoes_stop_while_ordinary_stale_checks_have_grace():
    config = PlateauConfig(warmup_updates=16, stop_vetoes=2)
    optimizer, scheduler = optimizer_and_schedule(config)
    scheduler.step()
    scheduler.observe(improved=False, vetoed=False)
    assert scheduler.bad_checks == 0 and scheduler.stop_reason is None
    for _ in range(2):
        scheduler.step()
        scheduler.observe(improved=False, vetoed=True)
    assert scheduler.bad_checks == 0 and scheduler.decay == 1.
    assert scheduler.stop_reason == "CONSECUTIVE_VETOES"
    restored_optimizer, restored = optimizer_and_schedule(config)
    restored_optimizer.load_state_dict(deepcopy(optimizer.state_dict()))
    restored.load_state_dict(deepcopy(scheduler.state_dict()))
    assert restored.state_dict() == scheduler.state_dict()
    with pytest.raises(ValueError, match="terminal decision"):
        restored.load_state_dict({**scheduler.state_dict(), "stop_reason": None})
    restored_optimizer.param_groups[0]["lr"] = float("nan")
    with pytest.raises(ValueError, match="rates disagree"):
        restored.load_state_dict(scheduler.state_dict())


def test_sample_weighted_accumulation_and_exact_synthetic_commit_resume():
    config = PlateauConfig(warmup_updates=2, plateau_checks=1, stop_checks=4, stop_vetoes=2)
    inputs = torch.tensor([.125, -.25, .75, .5, -.125, -.75, 1.25], dtype=torch.float64)
    targets = inputs + .25
    groups = (((0, 1), (2,)), ((3, 4), (5, 6)))

    def initialize():
        parameter = torch.nn.Parameter(torch.tensor(1., dtype=torch.float64))
        optimizer = torch.optim.AdamW([parameter], lr=1e-4)
        return parameter, optimizer, WarmupPlateau(optimizer, config)

    def backward(parameter, optimizer, updates, *, full=False, stop=False):
        optimizer.zero_grad(set_to_none=True)
        rows = [list(indices) for indices in updates]
        count = sum(map(len, rows))
        if full:
            rows = [[index for part in rows for index in part]]
        for indices in rows:
            losses = (parameter * inputs[indices] - targets[indices]).square()
            (losses.sum() / count).backward()
            if stop:
                optimizer.zero_grad(set_to_none=True)
                return

    def commit(parameter, optimizer, scheduler, updates):
        backward(parameter, optimizer, updates)
        optimizer.step()
        scheduler.step()
        scheduler.observe(improved=False, vetoed=False)

    parameter, optimizer, scheduler = initialize()
    backward(parameter, optimizer, groups[0], full=True)
    full_grad = parameter.grad.clone()
    backward(parameter, optimizer, groups[0])
    torch.testing.assert_close(parameter.grad, full_grad, rtol=0., atol=1e-15)
    commit(parameter, optimizer, scheduler, groups[0])
    buffer = BytesIO()
    torch.save({"weight": parameter.detach(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "cursor": 1}, buffer)
    backward(parameter, optimizer, groups[1], stop=True)
    assert parameter.grad is None and scheduler.updates == 1
    assert len(optimizer.state) == 1 and optimizer.state[parameter]["step"] == 1.
    commit(parameter, optimizer, scheduler, groups[1])

    resumed, resumed_optimizer, resumed_scheduler = initialize()
    buffer.seek(0)
    saved = torch.load(buffer, weights_only=True)
    with torch.no_grad():
        resumed.copy_(saved["weight"])
    resumed_optimizer.load_state_dict(saved["optimizer"])
    resumed_scheduler.load_state_dict(saved["scheduler"])
    assert resumed_scheduler.updates == saved["cursor"] == 1
    commit(resumed, resumed_optimizer, resumed_scheduler, groups[saved["cursor"]])
    assert torch.equal(parameter, resumed)
    assert scheduler.state_dict() == resumed_scheduler.state_dict()
    for key in ("step", "exp_avg", "exp_avg_sq"):
        assert torch.equal(optimizer.state[parameter][key], resumed_optimizer.state[resumed][key])


def test_p0_reports_raw_energy_gradient_and_leaves_guard_action_intact():
    objective = SparseObjective.__new__(SparseObjective)
    diag = torch.tensor([1., 4.], dtype=torch.float64)
    objective.operator = lambda value: value * diag
    objective.root_invdiag = diag.rsqrt()
    rhs = torch.ones((1, 2), dtype=torch.float64)
    teacher = rhs / diag
    stage_input = torch.tensor(.125, dtype=torch.float64, requires_grad=True)
    fine = torch.stack((torch.ones_like(stage_input), stage_input)).reshape(1, 2)
    coarse = torch.zeros_like(fine)
    result, trial = objective.protected_pair(fine, coarse, rhs, teacher,
        hp_config=HPObjectiveConfig(), parent_rhs=rhs)
    assert trial.detach()[0].tolist() == pytest.approx([1.2, .15])
    energy = result.terms["energy"][0]
    grad, = torch.autograd.grad(energy, stage_input)
    assert energy.item() == pytest.approx(2. * (sqrt(1.05) - 1.))
    assert grad.item() == pytest.approx(-.8 / sqrt(1.05))

def test_p0_detached_unroll_keeps_active_rows_after_exact_convergence():
    from types import SimpleNamespace
    from scripts.amhf_p12.sparse_train import NativeSparseBatch

    tensor = lambda rows: torch.tensor(rows, dtype=torch.float64)
    rhs = tensor([[1., 0.], [1., 1.]])
    base = torch.zeros_like(rhs)
    physics = SparseObjective.__new__(SparseObjective)
    physics.operator = lambda value: value
    physics.root_invdiag = torch.ones(2, dtype=torch.float64)
    carrier = SimpleNamespace(pack_device=lambda frames, residual: residual)
    batch = NativeSparseBatch.__new__(NativeSparseBatch)
    batch.execution_policy = "resident-fp32-hp"
    batch.native_curriculum = True
    batch.prepare = lambda *args, **kwargs: (carrier, rhs, rhs, rhs, base, rhs, physics, (None, None))
    actions = iter((tensor([[1., 0.], [1., 0.]]), tensor([[0., 0.], [0., .5]])))

    def decode(*args):
        fine = next(actions).requires_grad_()
        return fine, torch.zeros_like(fine)

    batch._decoded_modes = decode
    results = []
    loss = batch.loss(None, [0, 1], unroll_steps=1, reuse_actions=True,
                      hp_config=HPObjectiveConfig(), hp_observer=lambda step, output: results.append(output))
    assert len(results) == 2 and torch.isfinite(loss)
    assert results[0].raw_stage.eligible.tolist() == [True, True]
    assert results[1].raw_stage.eligible.tolist() == [False, True]
    assert results[1].guarded_stage.ratio.tolist() == [0., 0.]
    loss.backward()
