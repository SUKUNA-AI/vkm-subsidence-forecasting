import numpy as np
import pytest
from scipy import sparse
import torch

from scripts.amhf_p12.hp_sparse_actions import protected_force_error
from scripts.amhf_p12.sparse_train import CSRAction, _scales_from_images


def reference(operator, values, rhs, target, target_force):
    error = values - target
    error_force = operator(error)
    residual = error_force + (target_force - rhs)
    with torch.no_grad():
        rhs_norm = torch.linalg.vector_norm(rhs, dim=1)
        scale = (torch.linalg.vector_norm(error_force, dim=1)
                 + torch.linalg.vector_norm(target_force, dim=1) + rhs_norm)
        sensitive = torch.linalg.vector_norm(residual, dim=1) <= torch.maximum(
            1e-10 * rhs_norm, 256 * torch.finfo(torch.float64).eps * scale)
    if bool(sensitive.any()):
        residual = torch.where(sensitive[:, None], operator(values) - rhs, residual)
    return error, error_force, residual


class CountedAction:
    def __init__(self, matrix):
        self.action = CSRAction(sparse.csr_matrix(matrix), torch.device("cpu"))
        self.forward_count = 0
        self.backward_count = 0

    def __call__(self, values):
        self.forward_count += 1
        result = self.action(values)
        if result.requires_grad:
            result.register_hook(self.count_backward)
        return result

    def count_backward(self, gradient):
        self.backward_count += 1
        return gradient


@pytest.mark.parametrize("sensitive_rows", [(), (0,), (0, 1, 2)])
@pytest.mark.parametrize("scale", [1., 1e8])
def test_shared_adjoint_matches_original_csr(sensitive_rows, scale):
    # The normalized matrix is close to symmetric, but only its exact
    # transpose is an admissible adjoint. Every row may carry a different path.
    matrix = np.array([[8., 1., 0.], [1.01, 7., 2.], [0., 2., 4.]])
    dtype = torch.float64
    target = torch.tensor([[2., -1., .5], [100., 2., -9.], [.3, .7, .8]], dtype=dtype) * scale
    delta = torch.tensor([[.23, .42, -.14], [.2, -.09, .31], [-.23, .26, .8]], dtype=dtype)
    values = target + delta * scale
    target_force = target @ torch.from_numpy(matrix.T).contiguous()
    rhs = target_force.clone()
    exact_rhs = values @ torch.from_numpy(matrix.T).contiguous()
    for row in sensitive_rows:
        rhs[row] = exact_rhs[row]
    w = torch.tensor([[2., 1., -3.], [-1., 4., 2.], [3., 1., .2]], dtype=dtype)

    observed = []
    for path in (reference, protected_force_error):
        action = CountedAction(matrix)
        correction = values.clone().requires_grad_()
        terms = path(action, correction, rhs, target, target_force)
        error, image, residual = terms
        energy = (error * image).sum()
        loss = .3 * energy + (residual * w).sum()
        gradient, = torch.autograd.grad(loss, correction)
        # Match an independent exact-adjoint formula, including the two energy
        # contributions which are distinct for an asymmetric operator.
        a = torch.from_numpy(matrix)
        analytical = .3 * (error.detach() @ a + error.detach() @ a.T) + w @ a
        torch.testing.assert_close(gradient, analytical, rtol=2e-15, atol=1e-13)
        observed.append((terms, gradient, action.forward_count, action.backward_count))

    old, new = observed
    for original, candidate in zip(old[0], new[0], strict=True):
        assert torch.equal(original, candidate)
    torch.testing.assert_close(old[1], new[1], rtol=2e-15, atol=1e-13)
    assert old[2] == new[2] == 1 + bool(sensitive_rows)
    assert old[3] == 1 + bool(sensitive_rows)
    assert new[3] == 1


def test_frozen_rhs_and_teacher_contract():
    rows = torch.ones((2, 3), dtype=torch.float64)
    with pytest.raises(ValueError, match="fixed target"):
        protected_force_error(lambda x: x, rows, rows, rows.clone().requires_grad_(), rows)
    with pytest.raises(ValueError, match="matching FP64"):
        protected_force_error(lambda x: x, rows, rows.float(), rows, rows)


def test_branch_preserves_physical_guard_with_rank_one_and_zero_directions():
    dtype = torch.float64
    # Three rows: rank-one, zero fine, and both zero. Compute the existing
    # guard once, then carry exactly those bounded proposals to both paths.
    fine = torch.tensor([[1., 0.], [0., 0.], [0., 0.]], dtype=dtype)
    coarse = torch.tensor([[2., 0.], [1., 0.], [0., 0.]], dtype=dtype)
    rhs = torch.tensor([[2., .1], [1., 0.], [0., 0.]], dtype=dtype)
    coeff = _scales_from_images(rhs, torch.stack((fine, coarse), dim=1))
    guarded = (coeff[:, 0, None] * fine + coeff[:, 1, None] * coarse).requires_grad_()
    assert torch.all(coeff >= 0)
    torch.testing.assert_close(guarded.detach(),
                               torch.tensor([[2., 0.], [1., 0.], [0., 0.]], dtype=dtype))
    old = reference(lambda x: x, guarded, rhs, rhs, rhs)
    new = protected_force_error(lambda x: x, guarded, rhs, rhs, rhs)
    for original, candidate in zip(old, new, strict=True):
        assert torch.equal(original, candidate)
