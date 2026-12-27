"""Bindings for native full-domain residual preparation and physical pooling."""

from threading import RLock


_lock = RLock()
_registered = False
_owner_registered = False
_r3_library = None


def load_r3_library(path, sha256):
    """Bind the separately pinned, forward-only R3 extension once per process."""
    from hashlib import file_digest
    from pathlib import Path

    import torch

    global _r3_library
    path = Path(path).resolve(strict=True)
    with _lock:
        with path.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        if digest != sha256.lower():
            raise ValueError("R3 normalization library SHA256 mismatch")
        if _r3_library is not None:
            if _r3_library != (path, digest):
                raise RuntimeError("R3 normalization is bound to another library")
            return
        if hasattr(torch.ops.amhf_r3, "normalize"):
            raise RuntimeError("Unpinned R3 operator already registered")
        torch.ops.load_library(str(path))

        @torch.library.register_fake("amhf_r3::normalize")
        def fake_normalize(x, order, lift, inverse_root, tolerance):
            batch = x.shape[0]
            return (x.new_empty(x.shape), x.new_empty((batch,)),
                    x.new_empty((batch,), dtype=torch.bool), x.new_empty((batch,)))

        _r3_library = (path, digest)


def r3_available(device):
    """Report pinned R3 availability without initializing a CUDA context."""
    import torch

    key = {"cpu": "CPU", "cuda": "CUDA"}.get(torch.device(device).type)
    return (_r3_library is not None and key is not None
            and torch._C._dispatch_has_kernel_for_dispatch_key("amhf_r3::normalize", key))


def normalize_r3(residual, row_indices, lift_weights, inverse_root, *, tolerance=2.**-46):
    """Return resident direction, amplitude, validity and joint FP64 bound.

    Detached contiguous [B,N] FP64 input, int64 permutation and two static
    FP64 vectors [N]. Bad maps and numerical failures invalidate rows on
    device. No transfers, synchronization, gradient rule or R2 fallback.
    """
    import torch

    if _r3_library is None:
        raise RuntimeError("Load a pinned R3 normalization library before use")
    return torch.ops.amhf_r3.normalize.default(
        residual, row_indices, lift_weights, inverse_root, tolerance)


def prepare_residual_r3(residual, row_indices, lift_weights, inverse_root):
    """Opt-in three-output adapter for the detached resident carrier."""
    return normalize_r3(residual, row_indices, lift_weights, inverse_root)[:3]


def _available(device, operator):
    import torch

    kind = torch.device(device).type
    dispatch = {"cpu": "CPU", "cuda": "CUDA"}.get(kind)
    if dispatch is None or not hasattr(torch.ops.amhf_native, operator):
        return False
    return torch._C._dispatch_has_kernel_for_dispatch_key(f"amhf_native::{operator}", dispatch)


def available(device):
    """Report the registered CPU or CUDA residual kernel without loading a library."""
    return _available(device, "prepare_residual")


def owner_pool_available(device):
    """Report the registered CPU or CUDA owner pooling kernels."""
    return _available(device, "owner_mean") and _available(device, "owner_mean_backward")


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


def _register_owner_pool():
    import torch

    global _owner_registered
    with _lock:
        if _owner_registered:
            return

        @torch.library.register_fake("amhf_native::owner_mean")
        def fake_mean(values, active, offsets, order, owners):
            batch, groups = values.shape[0], offsets.shape[0] - 1
            return (values.new_empty((batch, groups, values.shape[2]), dtype=torch.float32),
                    offsets.new_empty((batch, groups)))

        @torch.library.register_fake("amhf_native::owner_mean_backward")
        def fake_mean_backward(gradient, active, owners, counts, dtype):
            return gradient.new_empty((active.shape[0], active.shape[1], gradient.shape[2]), dtype=dtype)

        def setup_context(ctx, inputs, output):
            values, active, _, _, owners = inputs
            _, counts = output
            ctx.set_materialize_grads(False)
            ctx.mark_non_differentiable(counts)
            ctx.input_dtype = values.dtype
            ctx.save_for_backward(active, owners, counts)

        def backward(ctx, mean_gradient, count_gradient):
            if mean_gradient is None:
                return None, None, None, None, None
            active, owners, counts = ctx.saved_tensors
            gradient = torch.ops.amhf_native.owner_mean_backward.default(
                mean_gradient, active, owners, counts, ctx.input_dtype)
            return gradient, None, None, None, None

        torch.library.register_autograd("amhf_native::owner_mean", backward, setup_context=setup_context)
        _owner_registered = True


class OwnerSegments:
    """Fixed owner map for masked physical-field pooling in FP32.

    The original row order and a stable segmented order are resident. Each
    active row contributes once, inactive rows have zero value and zero
    gradient, and a group with no active rows is zero. Nonfinite active
    entries propagate for the caller's existing numerical guards.
    """

    def __init__(self, offsets, order, owners):
        self._offsets, self._order, self._owners = offsets, order, owners

    @classmethod
    def from_owner(cls, owner, groups, *, device):
        """Validate and upload the immutable CSR offsets once from a host owner vector."""
        import numpy as np
        import torch

        raw = np.asarray(owner)
        limit = np.iinfo(np.int32).max
        if (type(groups) is not int or not 0 <= groups <= limit or raw.ndim != 1
                or raw.dtype.kind not in "iu" or len(raw) > limit
                or np.any(raw < 0) or np.any(raw >= groups)):
            raise ValueError("Owner rows require a bounded integer assignment to the declared groups")
        if not owner_pool_available(device):
            raise RuntimeError("The AMHF owner pooling kernels are absent on this device")
        _register_owner_pool()
        owners = raw.astype(np.int32, copy=False)
        count = np.bincount(owners, minlength=groups)
        offsets = np.r_[0, np.cumsum(count, dtype=np.int64)].astype(np.int32)
        order = np.argsort(owners, kind="stable").astype(np.int32) if np.any(owners[1:] < owners[:-1]) else np.empty(0, np.int32)
        return cls(*(torch.tensor(x, device=device) for x in (offsets, order, owners)))

    def mean(self, values, active):
        """Pool FP32, BF16 or FP16 rows through an on-device Boolean mask."""
        import torch

        output, _ = torch.ops.amhf_native.owner_mean.default(values, active, self._offsets, self._order, self._owners)
        return output
