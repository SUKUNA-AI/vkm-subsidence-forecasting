import os

import numpy as np
import pytest
from scipy import sparse
import torch

from scripts.amhf_p12.deterministic_csr import csr_rows
from scripts.amhf_p12.sparse_train import CSRAction


def _irregular(rows, columns, seed=3):
    rng = np.random.default_rng(seed)
    matrix = sparse.random(rows, columns, density=0.01, random_state=seed, format="lil")
    matrix[0, :] = rng.standard_normal(columns)  # one dense row exercises long-row reduction
    matrix = matrix.tocsr()
    matrix.sort_indices()
    return matrix


def test_cpu_rows_match_original_csr_product():
    matrix = _irregular(40, 30)
    action = CSRAction(matrix, torch.device("cpu"))
    rows = torch.as_tensor(np.random.default_rng(1).standard_normal((3, 30)))
    assert torch.allclose(csr_rows(action.matrix, rows), torch.as_tensor((matrix @ rows.numpy().T).T),
                          rtol=0, atol=1e-13)


def test_cpu_backward_applies_explicit_adjoint():
    matrix = _irregular(25, 20)
    action = CSRAction(matrix, torch.device("cpu"))
    rows = torch.tensor(np.random.default_rng(2).standard_normal((2, 20)), requires_grad=True)
    weight = torch.as_tensor(np.random.default_rng(4).standard_normal((2, 25)))
    (action(rows) * weight).sum().backward()
    assert torch.allclose(rows.grad, torch.as_tensor(weight.numpy() @ matrix.toarray()), rtol=0, atol=1e-13)


def test_route_identity_names_mechanical_action_and_rejects_other_runtime(monkeypatch):
    from scripts.amhf_p12 import hp_gradient_route as route

    live = route.route_identity()
    assert "scripts/amhf_p12/deterministic_csr.py" in live["sources_sha256"]
    assert "SpMV CSR_ALG2" in live["precision_policy"]["mechanical_action"]
    other = dict(live, mechanical_runtime={"version": "0.0.0"})
    with pytest.raises(ValueError, match="live R2 gradient route"):
        route.check_route_identity(other)


@pytest.mark.gpu
@pytest.mark.skipif(os.environ.get("AMHF_NATIVE_GPU_TESTS") != "1" or not torch.cuda.is_available(),
                    reason="CUDA tests run only inside the shared GPU lock")
def test_cuda_rows_are_repeatable_width_independent_and_accurate():
    matrix = _irregular(3000, 2500)
    device = torch.device("cuda")
    action = CSRAction(matrix, device)
    rows = torch.as_tensor(np.random.default_rng(5).standard_normal((4, 2500)), device=device)
    first = csr_rows(action.matrix, rows)
    assert all(torch.equal(first, csr_rows(action.matrix, rows)) for _ in range(3))
    assert all(torch.equal(csr_rows(action.matrix, rows[j:j + 1])[0], first[j]) for j in range(4))
    exact = (matrix @ rows.cpu().numpy().T).T
    scale = abs(matrix) @ np.abs(rows.cpu().numpy().T)
    assert (np.abs(first.cpu().numpy() - exact) / scale.T).max() < 1e-14
    grad_rows = rows.clone().requires_grad_(True)
    weight = torch.ones((4, 3000), dtype=torch.float64, device=device)
    (action(grad_rows) * weight).sum().backward()
    assert torch.equal(grad_rows.grad, csr_rows(action.adjoint, weight))
