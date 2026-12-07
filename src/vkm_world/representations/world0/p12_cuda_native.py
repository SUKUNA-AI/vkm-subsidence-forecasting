"""Bindings for the optional native full-domain work-dual residual primitive."""

from threading import RLock


_lock = RLock()
_registered = False


def available(device):
    """Report a registered CPU or CUDA kernel without loading a library."""
    import torch

    kind = torch.device(device).type
    dispatch = {"cpu": "CPU", "cuda": "CUDA"}.get(kind)
    if dispatch is None or not hasattr(torch.ops.amhf_native, "prepare_residual"):
        return False
    return torch._C._dispatch_has_kernel_for_dispatch_key("amhf_native::prepare_residual", dispatch)


def _register():
    import torch

    global _registered
    if _registered:
        return
    with _lock:
        if _registered:
            return

        @torch.library.register_fake("amhf_native::prepare_residual")
        def fake_residual(residual, order, lift, inverse_root):
            batch, width = residual.shape[0], order.shape[0]
            return (residual.new_empty((batch, width)), residual.new_empty((batch,)),
                    residual.new_empty((batch,), dtype=torch.bool))

        def setup_context(ctx, inputs, output):
            residual, order, lift, inverse_root = inputs
            direction, amplitude, valid = output
            ctx.set_materialize_grads(False)
            ctx.mark_non_differentiable(valid)
            ctx.input_width = residual.shape[1]
            ctx.save_for_backward(order, lift, inverse_root, direction, amplitude, valid)

        def backward(ctx, direction_grad, amplitude_grad, valid_grad):
            order, lift, inverse_root, direction, amplitude, valid = ctx.saved_tensors
            active = (valid & (amplitude > 0.))[:, None]
            unit = torch.where(active, direction, 0.)
            wh_gradient = torch.zeros_like(unit)
            if direction_grad is not None:
                tangent = direction_grad - unit * (unit * direction_grad).sum(dim=1, keepdim=True)
                wh_gradient = tangent / torch.where(active, amplitude[:, None], 1.)
            if amplitude_grad is not None:
                wh_gradient = wh_gradient + unit * amplitude_grad[:, None]
            # Mask a rejected row before applying its immutable physical adjoint.
            safe_mapping = order.clamp(0, ctx.input_width - 1)
            safe_lift = torch.where(torch.isfinite(lift), lift, 0.)
            safe_root = torch.where(torch.isfinite(inverse_root), inverse_root, 0.)
            row_gradient = torch.where(active, (wh_gradient * safe_root) * safe_lift, 0.)
            rhs_grad = unit.new_zeros((unit.shape[0], ctx.input_width)).index_add(1, safe_mapping, row_gradient)
            return rhs_grad, None, None, None

        torch.library.register_autograd("amhf_native::prepare_residual", backward, setup_context=setup_context)
        _registered = True


def prepare_residual(residual, row_indices, lift_weights, inverse_root):
    """Prepare a mapped residual in float64 using its work-dual monomial lift.

    Static contiguous same-device vectors give one original row and lift
    coefficient for each canonical row. The dense residual uses contiguous
    [batch, original rows] FP64. For an invalid batch row, output NaNs and
    false validity stay on-device. At an exact zero, backward uses the zero
    derivative convention. The caller owns acceptance and stream ordering.
    """
    import torch

    if not available(residual.device):
        raise RuntimeError("The AMHF preparation kernel is absent on this device")
    _register()
    return torch.ops.amhf_native.prepare_residual.default(residual, row_indices, lift_weights, inverse_root)
