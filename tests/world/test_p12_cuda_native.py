import os

import numpy as np
import pytest

from vkm_world.representations.world0.native_core import load_resident_ops
from vkm_world.representations.world0.p12_cuda_native import available, prepare_residual
from vkm_world.representations.world0.pse_block import normalize_residual


pytestmark = pytest.mark.native_source


@pytest.fixture(scope="module", params=["cpu", "cuda"])
def runtime(request):
    torch = pytest.importorskip("torch")
    library = os.environ.get("AMHF_NATIVE_RESIDENT_LIBRARY")
    if not library:
        pytest.skip("Optional Torch-enabled native library is not configured")
    device = request.param
    if device == "cuda" and os.environ.get("AMHF_NATIVE_GPU_TESTS") != "1":
        pytest.skip("CUDA tests require the shared GPU lease")
    load_resident_ops(library)
    assert available(device)
    return torch, device


@pytest.mark.parametrize("batch,width", [(0, 5), (1, 21), (9, 7135), (3, 143946)])
def test_original_signed_work_dual_and_fp64_norm(runtime, batch, width):
    torch, device = runtime
    rng = np.random.default_rng(42)
    permutation = rng.permutation(width)
    lift = rng.uniform(-5., 5., width)
    scale = np.geomspace(1.e-5, 1.e5, width)
    r = rng.normal(size=(batch, width))
    if batch > 1:
        r[1] = -r[0]
    original = torch.tensor(r, device=device)
    inputs = (original, *(torch.tensor(array, device=device) for array in (permutation, lift, scale)))
    direction, amplitude, accepted = prepare_residual(*inputs)
    expected, expected_scale = normalize_residual(r[:, permutation] * lift, scale)
    assert (direction.device == amplitude.device == accepted.device == original.device
            and direction.dtype == amplitude.dtype == torch.float64 and accepted.dtype == torch.bool)
    assert accepted.all()
    np.testing.assert_allclose(direction.cpu().numpy(), expected, rtol=3e-14)
    np.testing.assert_allclose(amplitude.cpu().numpy(), expected_scale, rtol=3e-14)
    np.testing.assert_array_equal(original.cpu().numpy(), r)
    if batch > 1:
        torch.testing.assert_close(direction[1], -direction[0], rtol=0., atol=0.)


def test_subnormals_zero_numerically_rejected_rows_and_invalid_mapping(runtime):
    torch, device = runtime
    tiny = np.nextafter(0., 1.)
    r = torch.tensor([[0., -0., 0.], [tiny, 0., -tiny], [1.e308, tiny, 0.], [np.nan, 0., 0.]],
                     dtype=torch.float64, device=device)
    order = torch.arange(3, device=device)
    weights = torch.ones(3, dtype=r.dtype, device=device)
    direction, amplitude, accepted = prepare_residual(r, order, weights, weights)
    assert accepted.tolist() == [True, True, False, False]
    assert amplitude[0] == 0. and amplitude[1] == tiny
    assert torch.count_nonzero(direction[0]) == 0
    np.testing.assert_allclose(direction[1].cpu().numpy(), [2. ** -.5, 0., -(2. ** -.5)], rtol=2e-15)
    assert torch.isnan(amplitude[2:]).all() and torch.isnan(direction[2:]).all()

    order[0] = r.shape[1]
    assert not prepare_residual(r, order, weights, weights)[2].any()


def test_resident_precision_rejection_keeps_the_device_usable(runtime):
    from vkm_world.representations.world0.pse_decoder import ResidentPrecisionError
    from vkm_world.representations.world0.structured_pse import _require_resident

    torch, device = runtime
    with pytest.raises(ResidentPrecisionError, match="test rejection"):
        _require_resident(torch.tensor(False, device=device), "test rejection")
    assert torch.sum(torch.arange(1024, device=device)).item() == 523776


def test_dtype_layout_and_immutable_scale_contract(runtime):
    torch, device = runtime
    r = torch.ones((2, 7), dtype=torch.float64, device=device)
    order = torch.arange(7, device=device)
    w = torch.ones(7, dtype=r.dtype, device=device)
    with pytest.raises(RuntimeError, match="FP64"):
        prepare_residual(r.float(), order, w, w)
    with pytest.raises(RuntimeError, match="int64"):
        prepare_residual(r, order.int(), w, w)
    with pytest.raises(RuntimeError, match="contiguous"):
        prepare_residual(r.T, order, w, w)
    with pytest.raises(RuntimeError, match="work-dual"):
        prepare_residual(r, order, w[:-1], w)
    with pytest.raises(RuntimeError, match="immutable"):
        prepare_residual(r, order, w.clone().requires_grad_(), w)
    w[0] = -1.
    assert not prepare_residual(r, order, torch.ones_like(w), w)[2].any()


def test_autograd_dense_reference_gradcheck_and_fake_tensor(runtime):
    torch, device = runtime
    r = torch.tensor([[.3, -1.5, 2.], [2.5, .1, -3.1]], device=device, dtype=torch.float64, requires_grad=True)
    order = torch.tensor([2, 0, 1], device=device)
    lift = torch.tensor([2., -.5, -.8], device=device, dtype=r.dtype)
    scale = torch.tensor([.01, .1, .2], device=device, dtype=r.dtype)
    direction_v = torch.tensor([.7, -2., 1.], device=device, dtype=r.dtype)
    amplitude_v = torch.tensor([-1., 1.], device=device, dtype=r.dtype)

    def native(x):
        direction, amplitude, _ = prepare_residual(x, order, lift, scale)
        return direction, amplitude

    def dual_energy(direction, amplitude):
        return (direction * direction_v).sum() + (amplitude * amplitude_v).sum()

    z = (r[:, order] * lift) * scale
    norms = torch.linalg.vector_norm(z, dim=1)
    reference = dual_energy(z / norms[:, None], norms)
    expected = torch.autograd.grad(reference, r)[0]
    gradient = torch.autograd.grad(dual_energy(*native(r)), r)[0]
    torch.testing.assert_close(gradient, expected, rtol=5.e-13, atol=1.e-14)
    assert torch.autograd.gradcheck(native, (r,))
    zero = torch.zeros_like(r, requires_grad=True)
    assert torch.count_nonzero(torch.autograd.grad(dual_energy(*native(zero)), zero)[0]) == 0
    if device == "cpu":
        torch.library.opcheck(torch.ops.amhf_native.prepare_residual.default, (r, order, lift, scale))


def test_cuda_resident_nondefault_stream_and_capture(runtime):
    torch, device = runtime
    if device != "cuda":
        pytest.skip("Stream test requires CUDA")
    stream = torch.cuda.Stream()
    order = torch.arange(4097, device=device)
    scale = torch.ones(4097, dtype=torch.float64, device=device)
    residual = torch.ones((3, 4097), dtype=torch.float64, device=device)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.no_grad():
        expected = prepare_residual(residual, order, scale, scale)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = prepare_residual(residual, order, scale, scale)
        residual.neg_()
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(output[0], -expected[0], atol=0., rtol=0.)
    torch.testing.assert_close(output[1], expected[1], atol=0., rtol=0.)
    assert output[2].all()
