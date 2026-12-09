import pytest
import torch

from scripts.amhf_p12.hp_fixed_graph_action import FixedGraphAction


def test_fixed_graph_action_matches_fp64_reference_and_rhs_gradient():
    indices = torch.tensor([[0, 0, 0, 2, 2, 3, 5, 5, 5, 5, 5], [0, 1, 4, 1, 2, 0, 0, 1, 2, 3, 4]])
    weights = torch.tensor([.1, -3., .2, 5., -.25, -5., 1., -2., 3., -4., 5.], dtype=torch.float32)
    matrix = torch.sparse_coo_tensor(indices, weights, (6, 5), check_invariants=True).coalesce()
    rhs = torch.arange(20, dtype=torch.float32).reshape(4, 5).T.requires_grad_()
    action = FixedGraphAction(product_limit=20)
    output = action(matrix, rhs)
    reference = torch.sparse.mm(matrix.double(), rhs.double())
    torch.testing.assert_close(output.double(), reference, rtol=2e-7, atol=1e-6)
    assert output.dtype == torch.float32
    assert torch.equal(output, action(matrix, rhs))
    assert action.summary() == [{"shape": [6, 5], "nnz": 11, "row_degree_groups": 4, "max_row_degree": 5}]
    gradient = torch.autograd.grad(output.square().sum(), rhs)[0]
    reference_gradient = torch.autograd.grad(reference.square().sum(), rhs)[0]
    torch.testing.assert_close(gradient, reference_gradient, rtol=2e-6, atol=1e-4)


def test_adjacent_tree_keeps_odd_tail_in_canonical_order():
    matrix = torch.sparse_coo_tensor([[0, 0, 0], [2, 0, 1]], [1., 1e8, -1e8], (1, 3), check_invariants=True).coalesce()
    output = FixedGraphAction()(matrix, torch.ones((3, 1)))
    assert output.item() == 1.


def test_empty_graph_and_empty_rhs_keep_valid_shape_and_gradient():
    matrix = torch.sparse_coo_tensor(torch.empty((2, 0), dtype=torch.long), [], (2, 3), check_invariants=True)
    rhs = torch.randn((3, 2), requires_grad=True)
    action = FixedGraphAction()
    output = action(matrix, rhs)
    assert torch.equal(output, torch.zeros((2, 2)))
    assert torch.equal(torch.autograd.grad(output.sum(), rhs)[0], torch.zeros_like(rhs))
    assert action(matrix, rhs[:, :0]).shape == (2, 0)


def test_workspace_limit_rejects_an_oversized_row():
    matrix = torch.sparse_coo_tensor([[0, 0], [0, 1]], [1., 2.], (1, 2), check_invariants=True)
    with pytest.raises(ValueError, match="workspace bound"):
        FixedGraphAction(product_limit=3)(matrix, torch.ones((2, 2)))


def test_evicted_graph_plan_recomputes_same_fixed_action():
    first = torch.sparse_coo_tensor([[0, 0, 0], [2, 0, 1]], [1., 1e8, -1e8], (1, 3)).coalesce()
    second = first.clone()
    rhs = torch.ones((3, 1))
    action = FixedGraphAction(maximum_plans=1)
    expected = action(first, rhs)
    action(second, rhs)
    assert tuple(action.plans) == (id(second),)
    assert torch.equal(action(first, rhs), expected)
    assert tuple(action.plans) == (id(first),)
