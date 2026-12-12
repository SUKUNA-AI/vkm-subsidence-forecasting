"""Synthetic CPU parity and dispatcher counts, without changing production routing."""

from collections import Counter

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from scripts.amhf_p12.hp_fixed_graph_action import FixedGraphAction
from scripts.amhf_p12.hp_r3_graph import CachedFixedGraphAction, cached_graph_evaluation
from vkm_world.representations.world0 import structured_pse


@pytest.fixture(autouse=True)
def deterministic():
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        yield
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)


def _bits(t):
    return t.detach().contiguous().view(torch.uint8).numpy().tobytes()


def _same(left, right):
    assert (left.shape, left.dtype, _bits(left)) == (right.shape, right.dtype, _bits(right))


def _matrix():
    # Mixed degrees, empty rows, repeated columns, duplicate COO entries.
    degrees = [0, 3, 5, 1, 4, 7, 3, 2, 4, 1, 0, 6, 5, 7, 1, 3, 5, 3, 4, 3]
    coords = [(i, j) for i, d in enumerate(degrees) for j in reversed(range(d))]
    coords.extend([(1, 0), (3, 0)])
    values = torch.randn(len(coords), generator=torch.Generator().manual_seed(134))
    return torch.sparse_coo_tensor(torch.tensor(coords).T, values, (len(degrees), 9), check_invariants=True)


class _Trace(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops = Counter()
        self.contributions = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops[str(func)] += 1
        if func in (torch.ops.aten.index_add.default, torch.ops.aten.index_add_.default):
            # Record each gather adjoint in execution order, including the
            # actual column sequence and incoming floating-point summands.
            self.contributions.append((args[1], tuple(args[2].tolist()), _bits(args[3])))
        return func(*args, **(kwargs or {}))


def _run(action, matrix, inputs, upstream):
    x = inputs.detach().requires_grad_()
    forward, backward = _Trace(), _Trace()
    with forward:
        y = action(matrix, x)
    with backward:
        gradient, = torch.autograd.grad(y, x, upstream)
    return y, gradient, forward, backward


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("limit", [35, 1024])
def test_bitwise_tree_repeated_column_vjp_and_operation_counts(dtype, limit):
    matrix = _matrix()
    generator = torch.Generator().manual_seed(455)
    rhs = torch.randn(5, 9, dtype=dtype, generator=generator).T
    upstream = torch.randn(5, matrix.shape[0], dtype=dtype, generator=generator).T
    reference = FixedGraphAction(product_limit=limit, maximum_plans=8)
    cached = CachedFixedGraphAction(product_limit=limit)
    with structured_pse.fp64_signed_path(full=True):
        expected = reference(matrix, rhs)
        with torch.inference_mode():
            _same(cached(matrix, rhs), expected)
        assert reference.summary() == cached.summary()
        y, grad, f, b = _run(reference, matrix, -rhs, upstream)
        for _ in range(2):
            actual, vjp, cf, cb = _run(cached, matrix, -rhs, upstream)
            _same(y, actual)
            _same(grad, vjp)
            assert b.contributions == cb.contributions
            assert b.ops == cb.ops
            chunks = f.ops["aten.index_copy_.default"]
            assert len(b.contributions) == chunks >= 7
            assert any(len(set(cols)) < len(cols) for _, cols, _ in b.contributions)
            assert f.ops["aten.index_select.default"] == 3 * chunks
            assert cf.ops["aten.index_select.default"] == chunks
            assert f.ops["aten.add.Tensor"] - cf.ops["aten.add.Tensor"] == chunks
            assert cf.ops["aten.mul.Tensor"] == f.ops["aten.mul.Tensor"] == chunks
            assert sum(cf.ops.values()) < sum(f.ops.values())
        print(dtype, "product_limit", limit, "chunks", chunks, "forward", sum(f.ops.values()),
              "->", sum(cf.ops.values()), "backward", sum(b.ops.values()), "->", sum(cb.ops.values()))


@pytest.mark.parametrize("dtype,power", [(torch.float32, 28), (torch.float64, 57)])
def test_joining_degrees_three_and_four_would_change_backward(dtype, power):
    matrix = torch.tensor([[1., 1., 1., 1.], [1., 1., 1., 0.],
                           [1., 1., 1., 1.], [1., 1., 1., 0.]]).to_sparse()
    rhs = torch.ones(4, 1, dtype=dtype, requires_grad=True)
    big = 2.**power
    upstream = torch.tensor([[big], [1.], [-big], [1.]], dtype=dtype)
    with structured_pse.fp64_signed_path(full=True):
        for action in (FixedGraphAction(), CachedFixedGraphAction()):
            gradient, = torch.autograd.grad(action(matrix, rhs), rhs, upstream)
            assert gradient[0, 0].item() == 2.
    # A single gather with stable degree order would add 1,1,big,-big
    # to column zero in one index_add. Its output on CPU is zero.
    merged = rhs.index_select(0, torch.zeros(4, dtype=torch.long))
    merged_grad, = torch.autograd.grad(merged, rhs, upstream[[1, 3, 0, 2]])
    assert merged_grad[0, 0].item() == 0.


def test_shared_fp64_view_returns_same_fp32_parameter_gradient():
    matrix = _matrix()
    generator = torch.Generator().manual_seed(778)
    parameter = torch.randn(9, 3, generator=generator, requires_grad=True)
    channels = torch.randn(3, 5, generator=generator, dtype=torch.float64)

    def run(action):
        # One exact FP64 view. Both signed branches share the graph and
        # accumulate into this view before the FP32 parameter cast.
        with structured_pse.fp64_signed_path(full=True):
            rhs = parameter.double() @ channels
            plus = action(matrix, rhs)
            minus = action(matrix, -rhs)
            result = (plus - minus) * .5
            gradient, = torch.autograd.grad(result.square().sum(), parameter)
            assert result.dtype == torch.float64 and gradient.dtype == torch.float32
            return result, gradient

    for left, right in zip(run(FixedGraphAction()), run(CachedFixedGraphAction()), strict=True):
        _same(left, right)


def test_width_dtype_eviction_and_outstanding_backward():
    matrix = _matrix().coalesce()
    cached = CachedFixedGraphAction(product_limit=42, maximum_plans=1)
    reference = FixedGraphAction(product_limit=42)
    x = torch.linspace(-1., 1., 54, dtype=torch.float64).reshape(9, 6).requires_grad_()
    y, expected = cached(matrix, x), reference(matrix, x)
    assert y.dtype == torch.float32
    _same(y, expected)
    with structured_pse.fp64_signed_path(full=True):
        for width in (6, 1, 0, 4):
            _same(cached(matrix, x[:, :width]), reference(matrix, x[:, :width]))
        other = matrix.clone()
        cached(other, x)
        assert tuple(cached.plans) == (id(other),)
    _same(torch.autograd.grad(y.square().sum(), x)[0],
          torch.autograd.grad(expected.square().sum(), x)[0])
    _same(cached(matrix, x), expected)
    matrix.values().neg_()
    with pytest.raises(ValueError, match="modified"):
        cached(matrix, x)


def test_empty_graph_and_workspace_guard():
    x = torch.ones(9, 2, requires_grad=True)
    cached = CachedFixedGraphAction(product_limit=13)
    empty = torch.zeros(3, 9).to_sparse()
    _same(torch.autograd.grad(cached(empty, x).sum(), x)[0], torch.zeros_like(x))
    with pytest.raises(ValueError, match="workspace bound"):
        cached(_matrix(), x)


def test_opt_in_scope_restores_original_route_after_exception():
    original = structured_pse._graph_spmm
    torch.use_deterministic_algorithms(False, warn_only=True)
    with pytest.raises(RuntimeError, match="synthetic"):
        with cached_graph_evaluation() as action:
            assert action.maximum_plans == 8
            assert structured_pse._graph_spmm is action
            assert torch.are_deterministic_algorithms_enabled()
            assert not torch.is_deterministic_algorithms_warn_only_enabled()
            raise RuntimeError("synthetic")
    assert structured_pse._graph_spmm is original
    assert not torch.are_deterministic_algorithms_enabled()
    assert torch.is_deterministic_algorithms_warn_only_enabled()
