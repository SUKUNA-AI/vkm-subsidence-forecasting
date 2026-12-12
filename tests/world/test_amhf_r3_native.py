"""Opt-in tests of the separately pinned AMHF R3 extension."""
import os
from decimal import Decimal, localcontext

import numpy as np
import pytest

from vkm_world.representations.world0 import p12_cuda_native as native
from vkm_world.representations.world0 import scale_robust_residual as ref

pytestmark = pytest.mark.native_source
DEVICES = ["cpu"] + (["cuda"] if os.getenv("AMHF_NATIVE_GPU_TESTS") == "1" else [])


@pytest.fixture(scope="module", params=DEVICES)
def runtime(request):
    torch = pytest.importorskip("torch")
    path = os.getenv("AMHF_R3_NORMALIZATION_LIBRARY")
    if not path:
        pytest.skip("Set AMHF_R3_NORMALIZATION_LIBRARY and AMHF_R3_NORMALIZATION_SHA256")
    before = native.available(request.param)
    native.load_r3_library(path, os.environ["AMHF_R3_NORMALIZATION_SHA256"])
    assert native.available(request.param) == before
    assert native.r3_available(request.param)
    return torch, request.param


def parity(runtime, rows, order, lift, weights):
    torch, device = runtime
    args = [torch.tensor(t, device=device) for t in (rows, order, lift, weights)]
    expected = ref.normalize_numpy(rows, weights, order=order, lift=lift)
    got = native.normalize_r3(*args)
    assert all(t.device == args[0].device for t in got)
    d, a, ok, b = [t.cpu().numpy() for t in got]
    np.testing.assert_array_equal(ok, expected[2])
    for result, oracle in zip((d, a), expected[:2], strict=True):
        np.testing.assert_array_equal(result[ok].view(np.uint64), oracle[ok].view(np.uint64))
        assert np.isnan(result[~ok]).all()
    assert np.all(b >= expected[3])
    assert np.all(b[ok] <= ref.RELATIVE_TOLERANCE)
    assert np.all(b[~ok] > ref.RELATIVE_TOLERANCE)
    for result, diagnostic in zip(native.prepare_residual_r3(*args), got[:3], strict=True):
        torch.testing.assert_close(result, diagnostic, rtol=0., atol=0., equal_nan=True)
    return d, a, ok, b


@pytest.mark.parametrize("width", [1, 60, 61, 64, 256, 257, 1024, 10082, 143946, 146868, 262145])
def test_full_size(runtime, width):
    rng = np.random.default_rng(width + 6912)
    row = rng.uniform(-5., 5., width)
    row[::19] = -ref.TINY
    row[1::23] = 2.**-555
    order = rng.permutation(width)
    lift = np.ldexp(rng.uniform(-1., 1., width), rng.integers(-20, 21, width))
    weights = np.ldexp(rng.uniform(.5, 1., width), rng.integers(-20, 21, width))
    rows = np.stack((row, -row, np.zeros_like(row), np.ones_like(row)))
    d, a, ok, b = parity(runtime, rows, order, lift, weights)
    assert ok[2] and b[2] == a[2] == 0.
    if width > 1:
        assert ok.all()
        np.testing.assert_array_equal(d[0].view(np.uint64), (-d[1]).view(np.uint64))


def test_compensating_loss_and_overflow(runtime):
    tiny, huge = ref.TINY, np.finfo(float).max
    rows = np.array([[tiny, 1.], [tiny, 1.e-16], [huge, 1.], [np.nan, 0.], [0., -0.]])
    d, _, ok, _ = parity(runtime, rows, np.arange(2), np.array([.5, 1.]), np.array([huge, 1.]))
    assert ok.tolist() == [True, False, False, False, True]
    assert d[0, 0] > 0.


def test_stale_pin_is_rejected(runtime):
    with pytest.raises(ValueError, match="SHA256"):
        native.load_r3_library(os.environ["AMHF_R3_NORMALIZATION_LIBRARY"], "0" * 64)


def test_normal_survivor_with_many_losses(runtime):
    rows = np.zeros((2, 4097))
    rows[:, 0] = ref.SMALLEST_NORMAL
    rows[0, 1:17] = ref.TINY
    rows[1, 1:] = ref.TINY
    weights = np.full(4097, .5)
    weights[0] = 1.
    d, _, ok, b = parity(runtime, rows, np.arange(4097), np.ones(4097), weights)
    assert ok.tolist() == [True, False]
    assert 0. < b[0] <= ref.RELATIVE_TOLERANCE < b[1] < np.inf
    assert (d[0, 1:17] == ref.EPS / 2).all()


def test_power_extremes_root_and_signed_zero(runtime):
    t, huge = ref.TINY, np.finfo(float).max
    rows = np.array([[huge, -t], [huge, huge], [ref.SMALLEST_NORMAL, -t],
                     [1., -t], [2., -t], [-0., 0.], [t, t], [np.inf, 1.]])
    d, _, ok, b = parity(runtime, rows, np.arange(2), np.ones(2), np.ones(2))
    assert ok.tolist() == [True, False, True, True, True, True, False, False]
    assert np.isinf(b[~ok]).all()
    assert d[4, 1] == 0. and np.signbit(d[4, 1])
    _, a, _, _ = parity(runtime, np.array([[1., 1., 1., .25, .25, .25]]),
                         np.arange(6), np.ones(6), np.ones(6))
    assert a[0].hex() == "0x1.c90d29d2d43cep+0"


def test_decimal_oracle_and_subnormal_shift(runtime):
    rng = np.random.default_rng(8143)
    n = 2051
    order = rng.permutation(n)
    lift = np.ldexp(rng.uniform(-1., 1., n), rng.integers(-15, 16, n))
    weights = np.ldexp(rng.uniform(.5, 1., n), rng.integers(-15, 16, n))
    rows = np.ldexp(rng.uniform(-1., 1., (2, n)), rng.integers(-1060, 965, (2, n)))
    rows[1] = rng.uniform(-5., 5., n)
    rows[1, ::17] = ref.TINY
    d, a, ok, b = parity(runtime, rows, order, lift, weights)
    assert ok.all()
    with localcontext() as ctx:
        ctx.prec = 160
        for i in range(len(rows)):
            exact = [Decimal(float(x)) * Decimal(float(y)) * Decimal(float(z))
                     for x, y, z in zip(rows[i, order], lift, weights, strict=True)]
            norm = sum(x*x for x in exact).sqrt()
            direction_error = sum((x / norm - Decimal(float(y)))**2
                                  for x, y in zip(exact, d[i], strict=True)).sqrt()
            amplitude_error = abs(Decimal(float(a[i])) / norm - 1)
            assert max(direction_error, amplitude_error) <= Decimal(float(b[i]))


def test_threshold_and_bad_maps(runtime):
    torch, device = runtime
    x = torch.tensor([[1., 2., ref.TINY], [0., 0., 0.]], device=device, dtype=torch.float64)
    p = torch.arange(3, device=device)
    v = torch.ones_like(x[0])
    normalize = native.normalize_r3
    limit = normalize(x, p, v, v)[3][0].item()
    assert normalize(x, p, v, v, tolerance=limit)[2].all()
    assert normalize(x, p, v, v, tolerance=float(np.nextafter(limit, 0.)))[2].tolist() == [False, True]
    for tol in (np.nan, np.inf, -1., 65 * ref.EPS):
        with pytest.raises(RuntimeError, match="tolerance"):
            normalize(x, p, v, v, tolerance=tol)
    for invalid in ([-1, 1, 2], [0, 1, 3], [0, 1, 1]):
        d, a, ok, b = normalize(x, torch.tensor(invalid, device=device), v, v)
        assert not ok.any() and torch.isinf(b).all()
        assert torch.isnan(d).all() and torch.isnan(a).all()
    for bad in (0., np.nan, np.inf):
        corrupt = v.clone()
        corrupt[0] = bad
        assert not normalize(x, p, corrupt, v)[2].any()
        assert not normalize(x, p, v, corrupt)[2].any()
    assert normalize(x[:0], p, v, v)[0].shape == (0, 3)
    with pytest.raises(RuntimeError, match="mapping"):
        normalize(x, p[:-1], v, v)
    with pytest.raises(RuntimeError, match="detached"):
        normalize(x.requires_grad_(), p, v, v)


@pytest.mark.gpu
def test_current_stream_and_graph_replay(runtime):
    torch, device = runtime
    if device != "cuda":
        pytest.skip("CUDA graph requires the parent GPU lease")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        p = torch.arange(146868, device=device)
        v = torch.ones_like(p, dtype=torch.float64)
        x = torch.stack([v, -v])
        expected = native.normalize_r3(x, p, v, v)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = native.normalize_r3(x, p, v, v)
        x.neg_()
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    assert output[2].all()
    for got, want in zip(output, (-expected[0], *expected[1:]), strict=True):
        torch.testing.assert_close(got, want, rtol=0., atol=0.)
