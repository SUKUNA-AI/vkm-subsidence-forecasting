"""Exact CPU comparisons. CUDA only with an explicitly supplied lease and DLL."""

import os
from collections import Counter

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from scripts.amhf_p12.hp_r3_fused_graph import (
    FusedFixedGraphAction,
    fused_graph_evaluation,
    load_fused_graph,
)
from scripts.amhf_p12.hp_r3_graph import CachedFixedGraphAction
from vkm_world.representations.world0 import structured_pse

pytestmark = pytest.mark.native_source
DEVICES = ["cpu"]
if os.getenv("AMHF_NATIVE_GPU_TESTS") == "1":
    DEVICES.append(pytest.param("cuda", marks=pytest.mark.gpu))


@pytest.fixture(scope="module")
def library():
    path = os.getenv("AMHF_R3_FUSED_GRAPH_LIBRARY")
    if not path:
        pytest.skip("Set AMHF_R3_FUSED_GRAPH_LIBRARY and AMHF_R3_FUSED_GRAPH_SHA256")
    load_fused_graph(path, os.environ["AMHF_R3_FUSED_GRAPH_SHA256"])
    return path


@pytest.fixture(params=DEVICES)
def device(request, library):
    with fused_graph_evaluation(), structured_pse.fp64_signed_path(full=True):
        yield request.param


def _bits(x):
    return x.dtype, tuple(x.shape), x.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()


class _Trace(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.calls = Counter()
        self.sums = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.calls[str(func)] += 1
        if func in (torch.ops.aten.index_add.default, torch.ops.aten.index_add_.default):
            self.sums.append((_bits(args[2]), _bits(args[3])))
        return func(*args, **(kwargs or {}))


def _operator(degrees, device):
    rows = torch.repeat_interleave(torch.arange(len(degrees)), torch.tensor(degrees))
    cols = torch.cat([torch.arange(d) for d in degrees])
    g = torch.Generator().manual_seed(7971)
    weights = torch.randn(len(cols), generator=g)
    return torch.sparse_coo_tensor(torch.stack((rows, cols)), weights, (len(degrees), max(degrees) + 2),
                                   is_coalesced=True, check_invariants=True).to(device)


def _run(action, matrix, inputs, incoming):
    x = inputs.detach().requires_grad_()
    f, b = _Trace(), _Trace()
    with f:
        y = action(matrix, x)
    with b:
        derivative, = torch.autograd.grad(y, x, incoming)
    return _bits(y), _bits(derivative), f.calls, b.sums


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("width", [1, 7, 32])
def test_one_fused_op_per_original_chunk_and_same_adjoint(device, dtype, width):
    degrees = [0, 1, 2, 1, 3, 5, 6, 8, 15, 16, 17, 18, 31, 32, 33, 47, 48, 49, 63, 64, 65, 81, 113]
    matrix = _operator(degrees * 3, device)
    gen = torch.Generator().manual_seed(111)
    x = torch.randn(width, matrix.size(1), generator=gen, dtype=dtype).to(device).T
    g = torch.randn(width, matrix.size(0), generator=gen, dtype=dtype).to(device).T
    g[::4] = -0.
    baseline = CachedFixedGraphAction(product_limit=width * 130)
    fused = FusedFixedGraphAction(product_limit=width * 130)
    with torch.inference_mode():
        assert _bits(baseline(matrix, x)) == _bits(fused(matrix, x))
    y, grad, before, adjoint = _run(baseline, matrix, -x, g)
    for _ in range(2):
        result, derivative, after, actual = _run(fused, matrix, -x, g)
        assert y == result and grad == derivative
        assert adjoint == actual
        chunks = before["aten.index_copy_.default"]
        assert chunks > len(set(degrees))
        assert after["amhf_r3_graph.chunk_.default"] == chunks
        assert after["aten.mul.Tensor"] == after["aten.index_select.default"] == 0
        if device == "cpu":
            assert len(adjoint) == chunks
    print(dtype, width, "chunks", chunks, "forward dispatch", sum(before.values()), sum(after.values()))


@pytest.mark.parametrize("dtype,power", [(torch.float32, 28), (torch.float64, 57)])
def test_shared_column_cancellation(device, dtype, power):
    matrix = torch.tensor([[1., 1., 1., 1.], [1., 1., 1., 0.],
                           [1., 1., 1., 1.], [1., 1., 1., 0.]]).to_sparse().to(device)
    x = torch.ones(4, 1, device=device, dtype=dtype, requires_grad=True)
    incoming = torch.tensor([[2.**power], [1.], [-2.**power], [1.]], device=device, dtype=dtype)
    for action in (CachedFixedGraphAction(), FusedFixedGraphAction()):
        derivative, = torch.autograd.grad(action(matrix, x), x, incoming)
        assert derivative[0].item() == 2.


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_gradual_underflow_no_zero_padding_and_odd_fringe(device, dtype):
    tiny = torch.finfo(dtype).tiny * torch.finfo(dtype).eps
    for degree in (1, 3, 16, 17, 69, 257, 4097, 65537):
        matrix = torch.ones(1, degree).to_sparse().to(device)
        x = torch.full((degree, 3), -0., dtype=dtype, device=device)
        x[-1, 1] = -tiny
        x[0, 2] = 1.
        if degree > 1:
            x[1, 2] = -1.
            x[-1, 2] = tiny
        expected = CachedFixedGraphAction()(matrix, x)
        actual = FusedFixedGraphAction()(matrix, x)
        assert _bits(actual) == _bits(expected)
        assert torch.signbit(actual[0, 0]) and actual[0, 1].item() == -tiny


@pytest.mark.parametrize("dtype,shift", [(torch.float32, 23), (torch.float64, 31)])
def test_separate_rounding_before_add_and_noncontiguous_rhs(device, dtype, shift):
    # The low product bit 2^(-23-shift) disappears at multiplication.
    # Contracting the multiply with its cancelling add would retain it.
    a, b = 2.**-23, 2.**-shift
    matrix = torch.tensor([[1. + a, 1.], [1., 1. + a]], dtype=torch.float32).to_sparse().to(device)
    entries = torch.tensor([1. - b, -(1. + a - b)], dtype=dtype, device=device)
    inputs = entries[:, None].expand(-1, 7)
    action = FusedFixedGraphAction()
    for rhs in (inputs, inputs.flip(0)):
        reference = CachedFixedGraphAction()(matrix, rhs)
        assert not reference.count_nonzero(dim=1).all()
        assert _bits(action(matrix, rhs)) == _bits(reference)


def test_cast_policy_and_repeated_vjp(device):
    graph = _operator([1, 3, 5, 6, 8, 3, 3, 3], device)
    x = torch.linspace(-1., 1., 60, dtype=torch.float64, device=device).reshape(10, 6).requires_grad_()

    def run(action):
        with structured_pse.fp64_signed_path(enabled=False):
            y = action(graph, x)
        assert y.dtype == torch.float32
        z = action(graph, x)
        assert z.dtype == torch.float64
        first, = torch.autograd.grad(y.sum() + z.sum(), x, retain_graph=True)
        second, = torch.autograd.grad(y.square().sum() - z.square().sum(), x)
        return tuple(_bits(t) for t in (y, z, first, second))

    assert run(CachedFixedGraphAction()) == run(FusedFixedGraphAction())


def test_shared_parameter_cast_live_graph_and_eviction(device):
    graph = _operator([1, 3, 4, 0, 3, 17, 19, 20], device)
    weight = torch.linspace(-1., 1., graph.size(1) * 5).reshape(-1, 5).to(device).requires_grad_()

    def evaluate(action):
        view = weight.double()
        y = action(graph, view)
        z = action(graph, -view[:, :2])
        action(graph.clone(), view.detach())
        loss = y.square().sum() + (y[:, :2] * z).sum()
        grad, = torch.autograd.grad(loss, weight)
        assert grad.dtype == torch.float32
        return _bits(y), _bits(z), _bits(grad)

    assert evaluate(FusedFixedGraphAction(maximum_plans=1)) == evaluate(CachedFixedGraphAction(maximum_plans=1))


def test_guards_empty_graph_and_route(device):
    assert isinstance(structured_pse._graph_spmm, FusedFixedGraphAction)
    empty = torch.zeros(3, 4).to_sparse().to(device)
    x = torch.ones(4, 2, device=device, requires_grad=True)
    action = FusedFixedGraphAction(product_limit=3)
    assert not torch.autograd.grad(action(empty, x).sum(), x)[0].count_nonzero()
    graph = torch.ones(1, 4).to_sparse().to(device)
    assert action(graph, x[:, :0]).shape == (1, 0)
    with pytest.raises(ValueError, match="workspace bound"):
        action(graph, x)
    with pytest.raises(ValueError, match="SHA256"):
        load_fused_graph(os.environ["AMHF_R3_FUSED_GRAPH_LIBRARY"], "0" * 64)


@pytest.mark.gpu
@pytest.mark.skipif(os.getenv("AMHF_NATIVE_GPU_TESTS") != "1", reason="Requires parent GPU lease")
def test_cuda_stream_capture_and_backward(library):
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), fused_graph_evaluation() as action, structured_pse.fp64_signed_path(full=True):
        matrix = _operator([0, 1, 3, 4, 17, 31, 35, 83] * 16, "cuda")
        x = torch.randn(8, matrix.size(1), dtype=torch.float64, device="cuda").T.requires_grad_()
        g = torch.randn(matrix.size(0), 8, dtype=x.dtype, device="cuda")

        def step(op):
            out = op(matrix, x)
            return out, torch.autograd.grad(out, x, g)[0]

        step(action)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = step(action)
        with torch.no_grad():
            x.neg_()
            g.neg_()
        graph.replay()
        reference = step(CachedFixedGraphAction())
        for a, b in zip(captured, reference, strict=True):
            assert _bits(a) == _bits(b)
