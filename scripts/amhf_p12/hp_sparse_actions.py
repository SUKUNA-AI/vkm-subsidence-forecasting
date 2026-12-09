"""Original-CSR residual actions with a shared first-order adjoint."""

import torch


class _UseDirectResidual(torch.autograd.Function):
    """Use direct-force values and the same frozen CSR derivative on every row."""

    @staticmethod
    def forward(ctx, residual, direct, sensitive):
        return torch.where(sensitive[:, None], direct, residual)

    @staticmethod
    def backward(ctx, grad):
        return grad, None, None


def protected_force_error(operator, values, rhs, target, target_force):
    """Return displacement error, its CSR image, and the original-force residual.

    The caller binds the same immutable FP64 CSR operator to the guard, error
    image and direct fallback, and supplies its detached target image. This
    first-order path supports gradients with respect to the proposal only.
    Forward evaluates the full-width direct batch when needed, just like the
    reference. For fixed teacher and load both variants of the residual have
    derivative A. The adjoint therefore consumes the combined cotangent once.
    """
    if values.ndim != 2 or values.numel() == 0:
        raise ValueError("The sparse objective requires a nonempty row batch")
    tensors = (values, rhs, target, target_force)
    if any(tensor.dtype != torch.float64 or tensor.shape != values.shape
           or tensor.device != values.device for tensor in tensors):
        raise ValueError("The sparse objective requires matching FP64 rows")
    if any(tensor.requires_grad for tensor in (rhs, target, target_force)):
        raise ValueError("The shared adjoint requires fixed target, load and target image")

    error = values - target
    error_force = operator(error)
    residual = error_force + (target_force - rhs)
    with torch.no_grad():
        rhs_norm = torch.linalg.vector_norm(rhs, dim=1)
        force_scale = (torch.linalg.vector_norm(error_force, dim=1)
                       + torch.linalg.vector_norm(target_force, dim=1) + rhs_norm)
        sensitive = torch.linalg.vector_norm(residual, dim=1) <= torch.maximum(
            1e-10 * rhs_norm, 256 * torch.finfo(torch.float64).eps * force_scale)
        if not bool(sensitive.any()):
            return error, error_force, residual
        direct = operator(values) - rhs
    residual = _UseDirectResidual.apply(residual, direct, sensitive)
    return error, error_force, residual
