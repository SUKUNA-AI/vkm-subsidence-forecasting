"""Numerical and stream checks for fixed masked owner aggregation."""

import os

import numpy as np
import pytest

from vkm_world.representations.world0.native_core import load_resident_ops
from vkm_world.representations.world0.p12_cuda_native import OwnerSegments, owner_pool_available


pytestmark = pytest.mark.native_source


@pytest.fixture(scope="module", params=("cpu", "cuda"))
def runtime(request):
    torch = pytest.importorskip("torch")
    library = os.environ.get("AMHF_NATIVE_RESIDENT_LIBRARY")
    if not library:
        pytest.skip("Set AMHF_NATIVE_RESIDENT_LIBRARY to the isolated HP library")
    device = request.param
    if device == "cuda" and os.environ.get("AMHF_NATIVE_GPU_TESTS") != "1":
        pytest.skip("CUDA requires the shared GPU lease")
    load_resident_ops(library)
    assert owner_pool_available(device)
    return torch, device


def _reference(torch, values, active, owners, groups):
    work = torch.where(active[..., None], values.float(), 0.)
    sums = work.new_zeros((work.shape[0], groups, work.shape[-1])).index_add_(1, owners, work)
    weight = active.float()
    counts = weight.new_zeros((weight.shape[0], groups)).index_add_(1, owners, weight)
    return sums / counts[..., None].clamp_min(1.)


@pytest.mark.parametrize("kind", ("float32", "float16", "bfloat16"))
def test_masked_forward_and_adjoint_with_unsorted_non_contiguous_rows(runtime, kind):
    torch, device = runtime
    rng = np.random.default_rng(20261207)
    raw = np.array([4, 0, 4, 2, 0, 2, 4, 2, 0], np.int64)
    pool = OwnerSegments.from_owner(raw, 6, device=device)
    owners = torch.tensor(raw, device=device)
    values = torch.tensor(rng.normal(size=(2, 35, 18)), dtype=getattr(torch, kind), device=device)
    values = values[:, :, ::2].transpose(1, 2).detach().requires_grad_()
    active = torch.tensor([True, False, True, True, False, False, False, True, False], device=device)
    active = active[None, :].expand(2, -1)
    assert not values.is_contiguous() and not active.is_contiguous()
    native = pool.mean(values, active)
    reference = _reference(torch, values, active, owners, 6)
    assert native.dtype == torch.float32 and native.device == values.device
    torch.testing.assert_close(native, reference, rtol=2e-6, atol=1e-6)
    torch.testing.assert_close(native[:, [0, 1, 3, 5]], torch.zeros_like(native[:, [0, 1, 3, 5]]), rtol=0., atol=0.)
    dual = (torch.arange(native.numel(), device=device).reshape(native.shape).float() - 70.) / 77.
    expected_grad, = torch.autograd.grad(reference, values, dual)
    gradient, = torch.autograd.grad(native, values, dual)
    assert gradient.dtype == values.dtype
    torch.testing.assert_close(gradient, expected_grad, rtol=1e-6, atol=0.)
    assert torch.count_nonzero(gradient[~active]) == 0


def test_signed_constant_zero_and_unknown_rows(runtime):
    torch, device = runtime
    owner = np.array([0, 0, 0, 1, 1, 3], np.int32)
    pool = OwnerSegments.from_owner(owner, 5, device=device)
    known = torch.tensor([[True, True, True, False, False, True]], device=device)
    values = torch.tensor([[[2., -4.], [2., -4.], [2., -4.], [np.nan, np.nan],
                            [np.nan, np.nan], [0., 0.]]], device=device, requires_grad=True)
    mean = pool.mean(values, known)
    expected = torch.tensor([[[2., -4.], [0., 0.], [0., 0.], [0., 0.], [0., 0.]]], device=device)
    torch.testing.assert_close(mean, expected, rtol=0., atol=0.)
    gradient, = torch.autograd.grad(mean.sum(), values)
    expected = torch.tensor([1 / 3, 1 / 3, 1 / 3, 0, 0, 1], device=device)[None, :, None]
    torch.testing.assert_close(gradient, expected.expand_as(values), rtol=0., atol=0.)
    known[0, 3] = True
    assert pool.mean(values, known)[0, 1].isnan().all()


def test_native_width_full_domain_equivalence_and_adjoint_work(runtime):
    torch, device = runtime
    rows, width, batch = 143946, 24, 2
    raw = np.arange(rows, dtype=np.int64) // 48
    groups = int(raw[-1]) + 1
    pool = OwnerSegments.from_owner(raw, groups, device=device)
    rng = torch.Generator(device=device).manual_seed(74)
    values = torch.randn((batch, rows, width), device=device, generator=rng).requires_grad_()
    active = torch.rand((batch, rows), device=device, generator=rng) < .55
    owners = torch.tensor(raw, device=device)
    expected = _reference(torch, values, active, owners, groups)
    mean = pool.mean(values, active)
    torch.testing.assert_close(mean, expected, rtol=3e-5, atol=2e-6)
    dual = torch.randn(mean.shape, device=device, generator=rng)
    grad, = torch.autograd.grad(mean, values, dual)
    work = (mean.double() * dual.double()).sum()
    adjoint_work = (values.double() * grad.double()).sum()
    torch.testing.assert_close(work, adjoint_work, rtol=2e-5, atol=2e-5)


def test_empty_and_invalid_metadata(runtime):
    torch, device = runtime
    pool = OwnerSegments.from_owner(np.empty(0, np.int32), 3, device=device)
    values = torch.empty((2, 0, 4), device=device, requires_grad=True)
    active = torch.empty((2, 0), dtype=torch.bool, device=device)
    mean = pool.mean(values, active)
    assert mean.shape == (2, 3, 4)
    assert mean.count_nonzero() == 0
    assert torch.autograd.grad(mean.sum(), values)[0].shape == values.shape
    pool = OwnerSegments.from_owner(np.array([1, 0]), 2, device=device)
    with pytest.raises(ValueError, match="bounded"):
        OwnerSegments.from_owner(np.array([0, 3]), 3, device=device)
    with pytest.raises(RuntimeError, match="Boolean mask"):
        pool.mean(torch.ones((1, 2, 4), device=device), torch.ones((1, 2), device=device))
    with pytest.raises(RuntimeError, match="encodes FP32"):
        pool.mean(torch.ones((1, 2, 4), device=device, dtype=torch.float64),
                  torch.ones((1, 2), device=device, dtype=torch.bool))
    if device == "cpu":
        args = (torch.randn((1, 2, 4), requires_grad=True), torch.tensor([[False, True]]),
                pool._offsets, pool._order, pool._owners)
        torch.library.opcheck(torch.ops.amhf_native.owner_mean.default, args)


def test_current_cuda_stream_for_forward_and_backward(runtime):
    torch, device = runtime
    if device != "cuda":
        pytest.skip("CUDA-only current stream check")
    raw = np.arange(4095, dtype=np.int64) // 48
    pool = OwnerSegments.from_owner(raw, 86, device=device)
    values = torch.ones((2, len(raw), 24), device=device, requires_grad=True)
    active = torch.ones((2, len(raw)), device=device, dtype=torch.bool)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        mean = pool.mean(values * -3., active)
        gradient, = torch.autograd.grad(mean.sum(), values)
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(mean, torch.full_like(mean, -3.), rtol=0., atol=0.)
    counts = torch.bincount(torch.tensor(raw, device=device), minlength=86)
    expected = (-3. / counts[torch.tensor(raw, device=device)]).float()[None, :, None].expand_as(values)
    torch.testing.assert_close(gradient, expected, rtol=3e-7, atol=0.)
