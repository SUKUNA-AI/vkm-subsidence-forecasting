"""Opt-in FP64 contraction of a linear layer's first-order parameter VJP."""

from math import prod

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable


DEFAULT_BLOCK_ROWS = 8192


def _block_rows(value, start, end):
    if value.ndim == 1:
        return value.unsqueeze(0)
    if value.is_contiguous():
        return value.view(-1, value.shape[-1])[start:end]
    if value.ndim == 2:
        return value[start:end]
    # Index the block's logical coordinates instead of reshaping the entire
    # noncontiguous input, which could materialize all its rows.
    addresses = torch.arange(start, end, device=value.device)
    coordinates = []
    for size in reversed(value.shape[:-1]):
        coordinates.append(addresses.remainder(size))
        addresses = addresses.div(size, rounding_mode="floor")
    return value[tuple(reversed(coordinates))]


def contraction_scratch_bytes(inputs, weight, *, block_rows=DEFAULT_BLOCK_ROWS, bias=True):
    """Conservative explicit tensor scratch estimate, excluding BLAS workspace."""
    rows = min(prod(inputs.shape[:-1]), block_rows)
    output_cols, input_cols = weight.shape
    # Include FP32 noncontiguous gathers, FP64 casts and coordinate indexing.
    staging = rows * (12 * (input_cols + output_cols) + 8 * (inputs.ndim + 1))
    accumulators = 8 * output_cols * (input_cols + int(bias))
    return staging + 3 * accumulators // 2 + 8 * output_cols * int(bias)


class _ParameterTap(torch.autograd.Function):
    @staticmethod
    def forward(ctx, output, inputs, weight, bias, block_rows):
        if weight.requires_grad:
            ctx.save_for_backward(inputs)
        ctx.weight_shape = weight.shape
        ctx.has_bias = bias is not None
        ctx.block_rows = block_rows
        return output.view_as(output)

    @staticmethod
    @once_differentiable
    def backward(ctx, cotangent):
        need_weight = ctx.needs_input_grad[2]
        need_bias = ctx.has_bias and ctx.needs_input_grad[3]
        weight_gradient = cotangent.new_zeros(ctx.weight_shape, dtype=torch.float64) if need_weight else None
        bias_gradient = cotangent.new_zeros(ctx.weight_shape[0], dtype=torch.float64) if need_bias else None
        inputs = ctx.saved_tensors[0] if need_weight else None
        rows = prod(cotangent.shape[:-1])
        block = ctx.block_rows
        for start in range(0, rows, block):
            end = min(start + block, rows)
            seed = _block_rows(cotangent, start, end).double()
            if need_weight:
                activation = _block_rows(inputs, start, end).double()
                weight_gradient.addmm_(seed.T, activation)
            if need_bias:
                bias_gradient.add_(seed.sum(0))
        # A single conversion follows the complete per-invocation reduction.
        # The unchanged cotangent is consumed by the native input backward.
        weight = None if weight_gradient is None else weight_gradient.float()
        bias = None if bias_gradient is None else bias_gradient.float()
        return cotangent, None, weight, bias, None


def linear_eligible(inputs, weight, bias):
    # ATen can select a different matmul when a strided batched input meets a
    # trainable parameter. The detached-weight path must not alter that fold.
    return (torch.is_grad_enabled() and inputs.dtype == weight.dtype == torch.float32
            and bool(inputs.numel() and weight.numel())
            and (inputs.ndim <= 2 or inputs.is_contiguous())
            and (bias is None or bias.dtype == torch.float32)
            and (weight.requires_grad or (bias is not None and bias.requires_grad))
            and not torch.is_autocast_enabled(inputs.device.type))


def fp64_linear(inputs, weight, bias=None, *, enabled=False, block_rows=DEFAULT_BLOCK_ROWS):
    """Keep torch.nn.functional.linear forward and input VJP unchanged.

    This candidate specializes only FP32 without autocast. Noncontiguous
    batched inputs use the native path because ATen folding can depend on
    weight autograd metadata. Independent invocations or microbatches still
    accumulate their gradients in the parameter dtype. First-order only.
    """
    if type(enabled) is not bool or type(block_rows) is not int or block_rows < 1:
        raise ValueError("The opt-in must be Boolean and the block size a positive integer")
    if not enabled or not linear_eligible(inputs, weight, bias):
        return F.linear(inputs, weight, bias)
    output = F.linear(inputs, weight.detach(), None if bias is None else bias.detach())
    return _ParameterTap.apply(output, inputs.detach(), weight, bias, block_rows)


def norm_contraction_scratch_bytes(inputs, *, block_rows=DEFAULT_BLOCK_ROWS):
    """Bound explicit row-block scratch for the one-dimensional LayerNorm tap."""
    rows = min(prod(inputs.shape[:-1]), block_rows)
    return rows * (24 * inputs.shape[-1] + 8 * (inputs.ndim + 8)) + 32 * inputs.shape[-1]


class _LayerNormTap(torch.autograd.Function):
    @staticmethod
    def forward(ctx, output, inputs, mean, rstd, weight, bias, block_rows):
        if weight is not None and weight.requires_grad:
            ctx.save_for_backward(inputs, mean, rstd)
        ctx.has_weight = weight is not None
        ctx.has_bias = bias is not None
        ctx.block_rows = block_rows
        return output.view_as(output)

    @staticmethod
    @once_differentiable
    def backward(ctx, cotangent):
        need_weight = ctx.has_weight and ctx.needs_input_grad[4]
        need_bias = ctx.has_bias and ctx.needs_input_grad[5]
        width = cotangent.shape[-1]
        weight_gradient = cotangent.new_zeros(width, dtype=torch.float64) if need_weight else None
        bias_gradient = cotangent.new_zeros(width, dtype=torch.float64) if need_bias else None
        if need_weight:
            inputs, mean, rstd = ctx.saved_tensors
            mean, rstd = mean.reshape(-1, 1), rstd.reshape(-1, 1)
        rows = prod(cotangent.shape[:-1])
        block = ctx.block_rows
        for start in range(0, rows, block):
            end = min(start + block, rows)
            seed = _block_rows(cotangent, start, end).double()
            if need_bias:
                bias_gradient.add_(seed.sum(0))
            if need_weight:
                centered = _block_rows(inputs, start, end).double()
                centered.sub_(mean[start:end].double()).mul_(rstd[start:end].double())
                weight_gradient.add_(seed.mul_(centered).sum(0))
        weight = None if weight_gradient is None else weight_gradient.float()
        bias = None if bias_gradient is None else bias_gradient.float()
        return cotangent, None, None, None, weight, bias, None


def layer_norm_eligible(inputs, normalized_shape, weight, bias):
    parameters = tuple(parameter for parameter in (weight, bias) if parameter is not None)
    return (torch.is_grad_enabled() and inputs.dtype == torch.float32
            and len(normalized_shape) == 1 and bool(inputs.numel())
            and all(parameter.dtype == torch.float32 for parameter in parameters)
            and any(parameter.requires_grad for parameter in parameters)
            and not torch.is_autocast_enabled(inputs.device.type))


def fp64_layer_norm(inputs, normalized_shape, weight=None, bias=None, eps=1e-5, *,
                    enabled=False, block_rows=DEFAULT_BLOCK_ROWS):
    """Probe FP64 γ/β contraction using native LayerNorm's saved statistics."""
    if type(enabled) is not bool or type(block_rows) is not int or block_rows < 1:
        raise ValueError("The opt-in must be Boolean and the block size a positive integer")
    if not enabled or not layer_norm_eligible(inputs, normalized_shape, weight, bias):
        return F.layer_norm(inputs, normalized_shape, weight, bias, eps)
    output, mean, rstd = torch.native_layer_norm(
        inputs, normalized_shape, None if weight is None else weight.detach(),
        None if bias is None else bias.detach(), eps,
    )
    return _LayerNormTap.apply(output, inputs.detach(), mean.detach(), rstd.detach(), weight, bias, block_rows)
