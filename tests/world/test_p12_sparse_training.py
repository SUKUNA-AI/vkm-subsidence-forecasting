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
from sparse_train import CSRAction, ResidentCache, SparseObjective, capture_rng, epoch_schedule, restore_rng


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
