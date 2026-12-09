from copy import deepcopy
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
