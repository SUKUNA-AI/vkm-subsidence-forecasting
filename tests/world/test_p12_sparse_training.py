"""Sparse mechanics and step-level restart regression for the P11/P12 trainer."""

from pathlib import Path
import random
import sys

import numpy as np
import pytest
from scipy import sparse


torch = pytest.importorskip("torch")
SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS / "amhf_p12"))
from sparse_train import (CSRAction, NonfiniteTraining, ResidentCache, SparseObjective, capture_rng,
                          clip_fp64_gradients, epoch_schedule, restore_rng)


def test_rectangular_csr_forward_and_exact_adjoint():
    matrix = np.array([[1., 0., -3.], [2., 4., 0.]])
    operator = CSRAction(sparse.csr_matrix(matrix), torch.device("cpu"))
    x = torch.tensor([[2., 3., 4.], [-5., 1., 2.]], dtype=torch.float64, requires_grad=True)
    observed = torch.tensor([[3., -2.], [4., 7.]], dtype=torch.float64)
    y = operator(x)
    (y * observed).sum().backward()
    dense = torch.from_numpy(matrix)
    assert operator.matrix.layout == torch.sparse_csr
    torch.testing.assert_close(y, x @ dense.T, atol=0., rtol=0.)
    torch.testing.assert_close(x.grad, observed @ dense, atol=0., rtol=0.)
    torch.testing.assert_close(operator.transpose(observed), observed @ dense, atol=0., rtol=0.)


def test_sparse_energy_projection_loss_and_gradient_match_dense_reference():
    from scipy.linalg import cholesky
    from types import SimpleNamespace

    A = torch.tensor([[7., -3., 1.], [-3., 6., 0.], [1., 0., 4.]], dtype=torch.float64)
    V = torch.tensor([[1., 0.], [2., 3.], [0., 1.]], dtype=torch.float64)
    Z = torch.tensor([[1.], [1.], [1.]], dtype=torch.float64)
    lower = cholesky(Z.T @ A @ Z, lower=True)
    decoder = SimpleNamespace(matrix=sparse.csr_matrix(A), lift=sparse.csr_matrix(V),
                              protected=sparse.csr_matrix(Z), lower=lower)
    objective = SparseObjective(decoder, device=torch.device("cpu"),
                                weights={"weighted_residual": .4, "energy": .6})
    target = torch.tensor([[4., 1., -3.], [1., -2., 6.]], dtype=torch.float64)
    rhs = target @ A
    coefficients = torch.ones((2, 2), dtype=torch.float64, requires_grad=True)
    cq = coefficients.clone().detach().requires_grad_()
    projected = objective.correction(coefficients)
    base = objective.protected_base(rhs)
    losses = objective.loss(base + projected, rhs, target)
    (losses).backward()
    gram = torch.linalg.inv(Z.T @ A @ Z)
    direct_projected = cq @ (V - Z @ gram @ Z.T @ A @ V).T
    direct_base = rhs @ Z @ gram @ Z.T
    e = direct_base + direct_projected - target
    r = e @ A
    exact = (.4 * ((r.square() / A.diag()).sum(1) / (rhs.square() / A.diag()).sum(1)) +
             .6 * ((e @ A * e).sum(1) / (target @ A * target).sum(1))).mean()
    exact.backward()
    torch.testing.assert_close(projected, direct_projected, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(base, direct_base, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(losses, exact, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(coefficients.grad, cq.grad, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close((base @ A - rhs) @ Z, torch.zeros((2, 1), dtype=torch.float64))

    raw, guarded = (x.detach().clone().requires_grad_() for x in (target * -3., target * .2))
    objective.weights["residual"] = .25
    expected = .5 * (objective.loss(raw, rhs, target, robust_raw_residual=True)
                    + objective.loss(guarded, rhs, target))
    combined = objective.paired_loss(raw, guarded, rhs, target)
    torch.testing.assert_close(combined, expected, atol=1e-12, rtol=1e-12)
    for optimized, reference in zip(torch.autograd.grad(combined, (raw, guarded)),
                                    torch.autograd.grad(expected, (raw, guarded)), strict=True):
        torch.testing.assert_close(optimized, reference, atol=1e-12, rtol=1e-12)


def test_rng_and_ragged_sampler_replay():
    before = capture_rng(torch.device("cpu"))
    try:
        random.seed(41)
        np.random.seed(42)
        torch.manual_seed(43)
        saved = capture_rng(torch.device("cpu"))
        expected = random.random(), np.random.rand(3), torch.rand(3)
        restore_rng(saved, torch.device("cpu"))
        actual = random.random(), np.random.rand(3), torch.rand(3)
        assert expected[0] == actual[0]
        np.testing.assert_array_equal(expected[1], actual[1])
        assert torch.equal(expected[2], actual[2])
    finally:
        restore_rng(before, torch.device("cpu"))
    order, state = epoch_schedule([13, 9], 46, 1, 3, 2)
    assert epoch_schedule([13, 9], 46, 1, 3, 2) == (order, state)
    for group, n in enumerate((13, 9)):
        visited = [i for update in order for g, batch in update if g == group for i in batch]
        assert sorted(visited) == list(range(n))
    assert all(1 <= len(step) <= 2 for step in order)


def test_cache_rejects_workset_above_budget_before_building():
    cache = ResidentCache(120)
    calls = []

    def build():
        calls.append(1)
        return object()

    first = cache.get("exact-a", 50, build)
    assert cache.get("exact-a", 50, build) is first
    cache.get("exact-b", 75, build)
    assert cache.evictions == 1 and cache.reserved_bytes == 75
    with pytest.raises(MemoryError):
        cache.get("unsafe", 121, build)
    assert len(calls) == 2


def test_near_null_goal_is_trained_in_metres_with_unmodified_relative_reporting():
    from types import SimpleNamespace

    identity = sparse.eye(2, format="csr")
    decoder = SimpleNamespace(matrix=identity, lift=identity, protected=identity, lower=np.eye(2))
    objective = SparseObjective(decoder, device=torch.device("cpu"), goals=identity[:1],
                                weights={"surface": 1.}, goal_floor_m=1e-8)
    target = torch.tensor([[2e-28, 1.]], dtype=torch.float64)
    estimate = torch.tensor([[3e-8, 1.]], dtype=torch.float32, requires_grad=True)
    physical = estimate.double()
    metric = objective.errors(physical, target, target)["surface"]
    loss = objective.loss(physical, target, target)
    loss.backward()
    assert metric.item() > 1e40
    assert loss.item() == pytest.approx(9., rel=1e-6)
    assert torch.isfinite(estimate.grad).all()
    assert estimate.grad[0, 0].item() == pytest.approx(6e8, rel=1e-6)


def test_fp64_global_clip_retains_large_finite_gradient_and_names_nonfinite_gradient():
    model = torch.nn.Linear(2, 1, bias=False)
    model.weight.grad = torch.tensor([[2e38, -1e38]])
    expected_norm = model.weight.grad.double().norm().item()
    assert clip_fp64_gradients(model) == pytest.approx(expected_norm, rel=1e-12)
    torch.testing.assert_close(model.weight.grad.double().norm(), torch.ones((), dtype=torch.float64))
    model.weight.grad[0, 0] = float("inf")
    with pytest.raises(NonfiniteTraining, match="weight"):
        clip_fp64_gradients(model)


def test_original_residual_selection_migrates_only_incumbent_metric():
    sys.path.insert(0, str(SCRIPTS / "amhf_p11"))
    from train_residual_pse import migrate_selection_metric

    previous = {"schedule_steps": 4096, "objective_revision": "fixed"}
    requested = dict(previous, selection_metric="residual")
    checkpoint = dict(run_config=previous, best=.81, cursor={"completed_steps": 16}, report={
        "selected_optimizer_step": 16, "selected_checkpoint_sha256": "sha256",
        "development_steps": [{"step": 16, "best": True, "development": {"learned_raw": {
            "weighted_residual": {"p50": .81}, "residual": {"p50": .83}}}}]})
    best, receipt = migrate_selection_metric(checkpoint, requested, "old_sha256")
    assert (best, receipt["step"], receipt["incumbent_sha256"]) == (.83, 16, "sha256")
    assert checkpoint["run_config"] == previous and checkpoint["best"] == .81
    with pytest.raises(ValueError, match="identical"):
        migrate_selection_metric(checkpoint, dict(requested, schedule_steps=8192), "old_sha256")
    checkpoint["report"]["selected_optimizer_step"] = 15
    with pytest.raises(ValueError, match="not uniquely bound"):
        migrate_selection_metric(checkpoint, requested, "old_sha256")


def test_training_mode_safeguard_matches_original_force_solve():
    from sparse_train import _mode_scales
    from vkm_world.representations.world0.forecast_learning import best_residual_modes

    a = sparse.diags([2., 4., 7.], format="csr")
    physics = type("Physics", (), {"operator": CSRAction(a, torch.device("cpu"))})()
    fine = torch.tensor([[2., 3., 1.], [1., 2., 3.], [0., 0., 0.], [1., 0., 0.]], dtype=torch.float64)
    coarse = torch.tensor([[1., -1., 0.], [2., 4., 6.], [0., 1., 3.], [0., 1., 0.]], dtype=torch.float64)
    rhs = torch.tensor([[9., 7., 2.], [4., 2., 5.], [8., 7., 2.], [-1., -1., 4.]], dtype=torch.float64)
    scales = _mode_scales(physics, rhs, fine, coarse)
    actual = fine * scales[:, 0, None] + coarse * scales[:, 1, None]
    for r, f, c, selected in zip(rhs.numpy(), fine.numpy(), coarse.numpy(), actual.numpy(), strict=True):
        expected, _ = best_residual_modes(a, r, np.zeros(len(r)), (f, c))
        np.testing.assert_allclose(selected, expected, atol=1e-13)
        assert np.linalg.norm(r - a @ selected) <= np.linalg.norm(r) + 1e-13


@pytest.mark.parametrize("sensitive", [False, True])
def test_packed_force_reuse_matches_original_objective_and_adjoint(sensitive):
    from scipy.linalg import cholesky
    from types import SimpleNamespace

    from sparse_train import _mode_scales

    matrix = sparse.csr_matrix([[7., -3., 1.], [-3., 6., 0.], [1., 0., 4.]])
    protected = sparse.csr_matrix(np.ones((3, 1)))
    decoder = SimpleNamespace(matrix=matrix, lift=sparse.eye(3, format="csr"), protected=protected,
                              lower=cholesky((protected.T @ matrix @ protected).toarray(), lower=True))
    goal = sparse.csr_matrix([[0., -1., 1.]])
    objective = SparseObjective(decoder, device=torch.device("cpu"), goals=goal, ports=goal,
                                weights={name: 1. for name in ("residual", "weighted_residual", "motion",
                                                               "energy", "surface", "ports", "protected")})
    target = torch.tensor([[2., 1., -3.], [1., 3., 9.]], dtype=torch.float64)
    rhs = objective.operator(target)
    fine = torch.tensor([[1., 5., -4.], [-6., 2., 1.]], dtype=torch.float64, requires_grad=True)
    coarse = (target - fine if sensitive else fine.flip(1) * .75).detach().requires_grad_()
    scales = _mode_scales(objective, rhs, fine, coarse, packed=True)
    guarded = fine * scales[:, 0, None] + coarse * scales[:, 1, None]
    expected = objective.paired_loss(fine + coarse, guarded, rhs, target)
    reference = torch.autograd.grad(expected, (fine, coarse))
    operator, batch_counts = objective.operator, []

    def counted(rows):
        batch_counts.append(len(rows))
        return operator(rows)

    objective.operator = counted
    actual, trial = objective.protected_pair(fine, coarse, rhs, target)
    gradient = torch.autograd.grad(actual, (fine, coarse))
    assert batch_counts == ([6, 4, 4] if sensitive else [6, 4])
    torch.testing.assert_close(trial, guarded, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    for result, wanted in zip(gradient, reference, strict=True):
        torch.testing.assert_close(result, wanted, atol=1e-12, rtol=1e-12)


@pytest.mark.amhf_model_runtime
def test_native_curriculum_anchors_and_samples_actual_pcg_iterates():
    from types import SimpleNamespace

    from sparse_train import NATIVE_CURRICULUM, NativeSparseBatch, partition_global_action
    from vkm_world.representations.world0.forecast_learning import FixedPartitionSeed, best_residual_modes
    from vkm_world.representations.world0.solver_capability import classify
    from vkm_world.representations.world0.structured_pse import UnifiedPhysicsPSE

    sys.path.insert(0, str(SCRIPTS / "amhf_p11"))
    n = 36
    a = sparse.diags([-np.ones(n - 1), np.linspace(2.1, 3.1, n), -np.ones(n - 1)],
                     [-1, 0, 1], format="csr")
    u, q = np.zeros(n), np.zeros(n)
    observed_state = []

    def sample(index):
        reference = np.sin(np.arange(n) + index)
        return a @ reference, reference

    def state(index):
        observed_state.append(index)
        return u, q

    family = SimpleNamespace(matrix=a, capability=classify(a), task_count=4, dt_s=10,
                             raw_addresses=np.arange(n), coordinate_scale=1. / np.sqrt(a.diagonal()),
                             xyz=np.column_stack((np.arange(n), u, q)), protected=np.ones((n, 1)),
                             U=u, Q=q, sample=sample, sample_state=state)
    model = UnifiedPhysicsPSE(width=8, levels=2, processor_size=2, residual_conditioned=True,
                              full_domain=True).eval()
    batch = NativeSparseBatch(family, model, torch.device("cpu"), {"loss": {"residual": 1.}},
                              ResidentCache(1024**2), partition_size=6, goal_floor_m=1e-8,
                              native_curriculum=NATIVE_CURRICULUM)
    indices = torch.arange(4)
    carrier, packed, target, rhs, anchor, _, physics = batch.prepare(model, indices)
    global_action = partition_global_action(carrier.blocks, family.capability)
    seed = FixedPartitionSeed(carrier.blocks, global_action)
    g0, g1 = (global_action(row, operator_sha256=seed.operator_sha256) for row in rhs.numpy()[:2])
    assert np.linalg.norm(g0) > 0.
    np.testing.assert_allclose(rhs.numpy()[0] @ g1, rhs.numpy()[1] @ g0, atol=1e-14)
    expected_anchor = np.stack([seed(row, operator_sha256=family.capability.matrix_sha256)
                                for row in rhs.numpy()])
    np.testing.assert_allclose(anchor.numpy(), expected_anchor)
    for row, solution in zip(rhs.numpy(), expected_anchor, strict=True):
        protected, _ = carrier.blocks.complement_rhs(row)
        assert np.linalg.norm(row - a @ solution) <= np.linalg.norm(row - a @ protected) + 1e-14
    _, _, _, _, iterate, r_k, _ = batch.prepare(model, indices, epoch=0)
    torch.testing.assert_close(iterate[::2], anchor[::2])
    assert torch.all(torch.linalg.vector_norm((iterate - anchor)[1::2], dim=1) > 1e-4)
    torch.testing.assert_close(physics.operator(target - iterate), r_k, atol=2e-15, rtol=2e-13)
    torch.testing.assert_close(physics.protected.transpose(r_k), torch.zeros((4, 1), dtype=torch.float64),
                               atol=2e-15, rtol=0.)
    fine, coarse = (physics.correction(mode).detach().numpy()
                    for mode in model(carrier, packed, separate_overlap=True))
    expected_residual = [best_residual_modes(a, load, base, modes)[1]["original_relative_residual"]
                         for load, base, modes in zip(rhs.numpy(), anchor.numpy(), zip(fine, coarse), strict=True)]
    rows = batch.selection_rows(model, indices)
    np.testing.assert_allclose(rows["guarded_residual"].numpy(), expected_residual, rtol=1e-12)
    assert observed_state == list(range(4)) * 3
    loss = batch.loss(model, indices, epoch=0)
    loss.backward()
    gradients = [module.grad for module in model.parameters() if module.grad is not None]
    assert gradients and all(torch.isfinite(grad).all() for grad in gradients)
    assert any(torch.count_nonzero(grad) for grad in gradients)
