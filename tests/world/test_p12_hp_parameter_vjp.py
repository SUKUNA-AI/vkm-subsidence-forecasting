import math

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F

from scripts.amhf_p12.hp_parameter_vjp import (
    _NativeValue, contraction_scratch_bytes, fp64_layer_norm, fp64_linear, linear_eligible,
)
from scripts.amhf_p12.hp_parameter_vjp_probe import _native_layer_norm


def bits(tensor):
    return tensor.detach().contiguous().reshape(-1).view(torch.uint8)


def test_native_value_preserves_signed_zero_and_only_tapped_path_receives_vjp():
    native = torch.tensor([-0., 0., -0.])
    tapped = native.clone().requires_grad_(True)
    output = _NativeValue.apply(native, tapped)
    assert torch.equal(bits(output), bits(native))
    assert torch.signbit(output).tolist() == [True, False, True]
    gradient, = torch.autograd.grad(output.sum(), (tapped,))
    assert torch.equal(gradient, torch.ones_like(tapped))


@pytest.mark.parametrize("layout", ["vector", "matrix", "strided_matrix", "volume", "transpose", "expand"])
@pytest.mark.parametrize("has_bias", [True, False])
def test_native_forward_and_input_vjp_preserve_bits(layout, has_bias):
    generator = torch.Generator().manual_seed(797)
    sample = torch.randn((3, 5, 6), generator=generator)
    if layout == "vector":
        sample = sample[0, 0, ::2]
    elif layout == "matrix":
        sample = sample[0]
    elif layout == "strided_matrix":
        sample = sample[0, :, ::2]
    elif layout == "transpose":
        sample = sample.transpose(0, 1)
    elif layout == "expand":
        sample = sample[:1].expand(4, -1, -1)
    weight = torch.randn((2, sample.shape[-1]), generator=generator, requires_grad=True)
    bias = torch.randn(2, generator=generator, requires_grad=True) if has_bias else None
    inputs = sample.detach().requires_grad_(True)
    expected = F.linear(inputs, weight, bias)
    raw_seed = torch.randn((*expected.shape, 2), generator=generator)
    seed = raw_seed[..., 1]
    tensors = (inputs, weight, bias) if has_bias else (inputs, weight)
    baseline = torch.autograd.grad(expected, tensors, grad_outputs=seed)

    active = fp64_linear(inputs, weight, bias, enabled=True, block_rows=4)
    assert torch.equal(bits(active), bits(expected))
    gradients = torch.autograd.grad(active, tensors, grad_outputs=seed)
    assert torch.equal(bits(gradients[0]), bits(baseline[0]))
    if layout in ("transpose", "expand"):
        assert not linear_eligible(inputs, weight, bias)
        assert all(torch.equal(bits(left), bits(right)) for left, right in zip(baseline, gradients, strict=True))
        return
    assert linear_eligible(inputs, weight, bias)
    flat_input = inputs.detach().double().reshape(-1, inputs.shape[-1])
    flat_seed = seed.double().reshape(-1, weight.shape[0])
    torch.testing.assert_close(gradients[1], (flat_seed.T @ flat_input).float(), rtol=2e-7, atol=1e-10)
    if has_bias:
        torch.testing.assert_close(gradients[2], flat_seed.sum(0).float(), rtol=2e-7, atol=1e-10)


def test_large_cancellation_keeps_tail_and_only_rounds_final_weight_and_bias():
    rows = 287_892
    seed = torch.zeros(rows, 1)
    seed[0, 0], seed[1, 0], seed[-1, 0] = 1., 2.**-30, -1.
    inputs = torch.ones_like(seed)
    weight, bias = torch.zeros(1, 1, requires_grad=True), torch.zeros(1, requires_grad=True)
    result = fp64_linear(inputs, weight, bias, enabled=True, block_rows=8192)
    grad_weight, grad_bias = torch.autograd.grad(result, (weight, bias), grad_outputs=seed)
    assert grad_weight.dtype == grad_bias.dtype == torch.float32
    assert grad_weight.item() == grad_bias.item() == 2.**-30
    assert contraction_scratch_bytes(inputs, weight, block_rows=8192) < 400_000


def test_square_weight_uses_the_correct_contraction_and_bias_axes():
    inputs = torch.tensor([[[1., 2.], [3., 4.]], [[5., 6.], [7., 8.]]]).transpose(0, 1)
    weight, bias = torch.ones((2, 2), requires_grad=True), torch.ones(2, requires_grad=True)
    seed = torch.tensor([[[0., 1.], [3., 2.]], [[4., 7.], [2., 11.]]])
    y = fp64_linear(inputs, weight, bias, enabled=True, block_rows=3)
    got_weight, got_bias = torch.autograd.grad(y, (weight, bias), grad_outputs=seed)
    reference = torch.einsum("...o,...i->oi", seed.double(), inputs.double()).float()
    assert not torch.equal(reference, reference.T)
    torch.testing.assert_close(got_weight, reference, rtol=0., atol=0.)
    torch.testing.assert_close(got_bias, seed.sum(dim=(0, 1)), rtol=0., atol=0.)


def test_bias_only_path_does_not_require_a_trainable_weight():
    inputs, weight = torch.randn(5, 2, requires_grad=True), torch.ones(1, 2)
    bias = torch.zeros(1, requires_grad=True)
    seed = torch.tensor([[1.], [2.**-30], [0.], [0.], [-1.]])
    baseline = F.linear(inputs, weight, bias)
    input_ref, = torch.autograd.grad(baseline, (inputs,), grad_outputs=seed)
    result = fp64_linear(inputs, weight, bias, enabled=True, block_rows=2)
    g_input, g_bias = torch.autograd.grad(result, (inputs, bias), grad_outputs=seed)
    assert torch.equal(bits(g_input), bits(input_ref))
    assert g_bias.item() == math.fsum(seed.flatten().tolist())


@pytest.mark.parametrize("dtype, autocast, enabled", [
    (torch.float32, True, True), (torch.float64, False, True), (torch.float32, False, False),
])
def test_amp_and_non_fp32_fall_back_to_the_native_linear(dtype, autocast, enabled):
    inputs = torch.randn(3, 7, dtype=dtype, requires_grad=True)
    weight = torch.randn(2, 7, dtype=dtype, requires_grad=True)
    bias = torch.randn(2, dtype=dtype, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        baseline = F.linear(inputs, weight, bias)
        actual = fp64_linear(inputs, weight, bias, enabled=enabled)
    assert baseline.dtype == actual.dtype and torch.equal(bits(actual), bits(baseline))
    seed = torch.ones_like(baseline)
    variables = (inputs, weight, bias)
    reference = torch.autograd.grad(baseline, variables, grad_outputs=seed)
    gradients = torch.autograd.grad(actual, variables, grad_outputs=seed)
    assert all(torch.equal(bits(left), bits(right)) for left, right in zip(reference, gradients, strict=True))


@pytest.mark.parametrize("noncontiguous", [False, True])
def test_layernorm_preserves_native_forward_and_input_vjp(noncontiguous):
    generator = torch.Generator().manual_seed(593)
    sample = torch.randn((4, 3, 5), generator=generator)
    inputs = (sample.transpose(0, 1) if noncontiguous else sample).requires_grad_(True)
    weight = torch.randn(5, generator=generator, requires_grad=True)
    bias = torch.randn(5, generator=generator, requires_grad=True)
    seed = torch.randn((*inputs.shape, 2), generator=generator)[..., 1]
    reference = F.layer_norm(inputs, (5,), weight, bias)
    input_vjp, = torch.autograd.grad(reference, (inputs,), grad_outputs=seed)
    output = fp64_layer_norm(inputs, (5,), weight, bias, enabled=True, block_rows=7)
    assert torch.equal(bits(output), bits(reference))
    dx, dw, db = torch.autograd.grad(output, (inputs, weight, bias), grad_outputs=seed)
    assert torch.equal(bits(dx), bits(input_vjp))
    _, mean, rstd = torch.native_layer_norm(inputs.detach(), (5,), weight.detach(), bias.detach(), 1e-5)
    standardized = (inputs.detach().double() - mean.double()) * rstd.double()
    torch.testing.assert_close(dw, (seed.double() * standardized).sum(dim=(0, 1)).float(), rtol=2e-7, atol=1e-9)
    torch.testing.assert_close(db, seed.double().sum(dim=(0, 1)).float(), rtol=2e-7, atol=1e-9)


def test_layernorm_preserves_small_signed_affine_gradient_in_final_partial_block():
    inputs = torch.tensor([[2., 1., -1.]]).expand(7, -1)
    weight, bias = torch.ones(3, requires_grad=True), torch.zeros(3, requires_grad=True)
    seed = torch.zeros_like(inputs)
    seed[0, :], seed[2, :], seed[-1, :] = 1., 2.**-30, -1.
    output = fp64_layer_norm(inputs, (3,), weight, bias, enabled=True, block_rows=4)
    dw, db = torch.autograd.grad(output, (weight, bias), grad_outputs=seed)
    _, mean, rstd = torch.native_layer_norm(inputs, (3,), None, None, 1e-5)
    expected = ((inputs[0].double() - mean[0].double()) * rstd[0].double() * 2.**-30).float()
    torch.testing.assert_close(dw, expected, rtol=1e-6, atol=0.)
    torch.testing.assert_close(db, torch.full_like(db, 2.**-30), rtol=0., atol=0.)


def test_native_layernorm_detection_preserves_provider_boundaries():
    class StateHooksOnly(torch.nn.LayerNorm):
        pass

    class DifferentForward(torch.nn.LayerNorm):
        def forward(self, inputs):
            return super().forward(inputs).relu()

    native = StateHooksOnly((3,))
    assert _native_layer_norm(native)
    assert not _native_layer_norm(DifferentForward((3,)))
    assert not _native_layer_norm(StateHooksOnly((3, 5)))
    native.forward = lambda inputs: inputs
    assert not _native_layer_norm(native)
