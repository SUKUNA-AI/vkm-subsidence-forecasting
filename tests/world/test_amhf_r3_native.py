"""Opt-in tests of the separately pinned AMHF R3 extension."""
import os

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
