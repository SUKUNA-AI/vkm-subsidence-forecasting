import math

import pytest
from scipy import sparse

torch = pytest.importorskip("torch")

from scripts.amhf_p12.hp_objective import C1_REVISION, HPObjectiveConfig
from scripts.amhf_p12.sparse_train import CSRAction, NATIVE_CURRICULUM, NativeSparseBatch, SparseObjective


def fp64(values, *, requires_grad=False):
    return torch.tensor(values, dtype=torch.float64, requires_grad=requires_grad)


def phi(squared_ratio):
    return 2. * squared_ratio / (math.sqrt(1. + squared_ratio) + 1.)


def sparse_physics(*, goals=None):
    physics = SparseObjective.__new__(SparseObjective)
    calls = []
    device = torch.device("cpu")
    operator = CSRAction(sparse.diags([1., 4.], format="csr"), device)

    def action(rows):
        calls.append(tuple(rows.shape))
        return operator(rows)

    physics.operator = action
    physics.root_invdiag = fp64([1., .5])
    physics.goals = CSRAction(sparse.csr_matrix(goals), device) if goals is not None else None
    physics.goal_floor_m = 100.
    return physics, calls


def test_c1_sparse_pair_uses_guarded_physics_and_reuses_original_force_actions():
    physics, calls = sparse_physics()
    stage_rhs, parent_rhs = fp64([[1., 1.]]), fp64([[3., 4.]])
    target, coarse = fp64([[1., .25]]), fp64([[0., 0.]])
    fine = fp64([[1., .125]], requires_grad=True)
    result, trial = physics.protected_pair(
        fine, coarse, stage_rhs, target, hp_config=C1_REVISION, parent_rhs=parent_rhs,
    )
    assert calls == [(3, 2), (2, 2)]
    torch.testing.assert_close(trial, fp64([[1.2, .15]]))
    torch.testing.assert_close(result.raw_stage.squared(), fp64([.25 / 2]))
    torch.testing.assert_close(result.guarded_stage.squared(), fp64([.2 / 2]))
    torch.testing.assert_close(result.raw_parent.squared(), fp64([.25 / 25]))
    torch.testing.assert_close(result.guarded_parent.squared(), fp64([.2 / 25]))
    torch.testing.assert_close(result.raw_absolute, fp64([.5]))
    torch.testing.assert_close(result.guarded_absolute, fp64([math.sqrt(.2)]))
    torch.testing.assert_close(result.terms["weighted"], fp64([(phi(.05) + phi(.064)) / 2]))
    torch.testing.assert_close(result.terms["energy"], fp64([phi(.064)]))
    torch.testing.assert_close(result.terms["motion"], fp64([phi(.05 / 1.0625)]))
    torch.testing.assert_close(result.terms["goal"], fp64([0.]))
    result.loss.backward()
    assert bool(torch.isfinite(fine.grad).all()) and float(fine.grad.norm()) > 0.
    warm, warm_trial = physics.protected_pair(
        fine.detach(), coarse, stage_rhs, target, hp_config=HPObjectiveConfig(), parent_rhs=parent_rhs,
    )
    assert torch.equal(trial.detach(), warm_trial)
    torch.testing.assert_close(warm.terms["energy"], fp64([phi(.05)]))
    assert not warm.raw_parent.ratio.requires_grad


def test_c1_observation_requires_an_explicit_mask_and_has_no_implicit_floor():
    fine, coarse = fp64([[1., .125]]), fp64([[0., 0.]])
    stage_rhs, target = fp64([[1., 1.]]), fp64([[1., .25]])
    options = dict(hp_config=C1_REVISION, parent_rhs=stage_rhs)
    could_observe, _ = sparse_physics(goals=[[0., 1.]])
    disabled, _ = could_observe.protected_pair(fine, coarse, stage_rhs, target, **options)
    enabled, _ = could_observe.protected_pair(fine, coarse, stage_rhs, target,
                                             goal_eligible=torch.tensor([True]), **options)
    assert not disabled.enabled["goal"].any() and enabled.enabled["goal"].all()
    torch.testing.assert_close(enabled.terms["goal"], fp64([phi(.16)]))
    torch.testing.assert_close(enabled.loss - disabled.loss, fp64([.05 * phi(.16)]).squeeze())
    with pytest.raises(ValueError, match="bool vector"):
        could_observe.protected_pair(fine, coarse, stage_rhs, target, goal_eligible=fp64([1.]), **options)
    no_observation, _ = sparse_physics()
    with pytest.raises(ValueError, match="qualified observation rows"):
        no_observation.protected_pair(fine, coarse, stage_rhs, target,
                                      goal_eligible=torch.tensor([True]), **options)


def test_c1_sparse_path_keeps_direct_original_force_check_near_the_strict_scale():
    physics, calls = sparse_physics()
    stage = fp64([[1., 0.]])
    fine = fp64([[1., 0.]], requires_grad=True)
    result, trial = physics.protected_pair(
        fine, torch.zeros_like(fine), stage, fine.detach(), hp_config=C1_REVISION, parent_rhs=stage,
    )
    assert calls == [(3, 2), (2, 2), (2, 2)]
    assert torch.equal(trial.detach(), fine.detach())
    assert result.loss.item() == 0.
    result.loss.backward()
    assert torch.equal(fine.grad, torch.zeros_like(fine))


def test_native_c1_loss_takes_exactly_one_action_and_reports_fixed_parent_rhs():
    batch = NativeSparseBatch.__new__(NativeSparseBatch)
    batch.native_curriculum = NATIVE_CURRICULUM
    batch.execution_policy = "resident-fp32-hp"
    physics, _ = sparse_physics()
    stage_rhs, parent_rhs = fp64([[1., 1.]]), fp64([[3., 4.]])
    base = fp64([[2., .75]])
    target = base + fp64([[1., .25]])
    fine, coarse = fp64([[1., .125]], requires_grad=True), fp64([[0., 0.]])
    invocations = []

    def prepare(model, indices, *, retain_staged_frames, **kwargs):
        invocations.append(("prepare", retain_staged_frames))
        return None, None, target, parent_rhs, base, stage_rhs, physics

    def decode(*args):
        invocations.append(("action",))
        return fine, coarse

    batch.prepare = prepare
    batch._decoded_modes = decode
    observed = []
    arguments = dict(reuse_actions=True, hp_config=C1_REVISION, hp_observer=lambda i, r: observed.append((i, r)))
    loss = batch.loss(None, [0], **arguments)
    assert invocations == [("prepare", False), ("action",)]
    (step, result), = observed
    assert step == 0 and result.loss is loss
    torch.testing.assert_close(result.raw_parent.squared(), fp64([.01]))
    with pytest.raises(ValueError, match="defined for one action"):
        batch.loss(None, [0], unroll_steps=1, **arguments)
    with pytest.raises(ValueError, match="Unknown versioned"):
        batch.loss(None, [0], reuse_actions=True, hp_config="UNKNOWN")
    assert invocations == [("prepare", False), ("action",)]
