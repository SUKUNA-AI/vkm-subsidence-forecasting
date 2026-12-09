import numpy as np
import pytest

from vkm_world.representations.world0.solver_capability import classify
from vkm_world.representations.world0.structured_pse import UnifiedPhysicsPSE

from test_p12_carrier import case  # noqa: F401


def _run(case, *, odd_gated=False, fp64_head=False, grad=True):
    import torch
    from vkm_world.representations.world0.structured_pse import fp64_head_gradient

    matrix, _, carrier = case
    torch.manual_seed(23)
    model = UnifiedPhysicsPSE(width=8, residual_conditioned=True, full_domain=True, odd_gated=odd_gated)
    resident = carrier.resident(model, device="cpu", capability=classify(matrix))
    load = np.random.default_rng(29).standard_normal(matrix.shape[0])
    frame = carrier.frame(load * .001, -load * .0003)
    prepared = resident.pack((frame, frame), np.stack((load, .5 * load)))
    with fp64_head_gradient(fp64_head), torch.set_grad_enabled(grad):
        modes = model(resident, prepared, separate_overlap=True, fast_graph=True)
    if not grad:
        return modes, None
    weights = torch.linspace(-1., 2., modes[0].numel(), dtype=torch.float64).reshape(modes[0].shape)
    ((modes[0] * weights).sum() + modes[1].square().sum()).backward()
    return modes, {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}


@pytest.mark.amhf_model_runtime
def test_fp64_head_keeps_forward_bits_and_differentiates_the_same_function(case):  # noqa: F811
    import torch

    native, native_grads = _run(case)
    routed, routed_grads = _run(case, fp64_head=True)
    assert all(mode.dtype == torch.float64 for mode in routed)
    for left, right in zip(native, routed, strict=True):
        assert torch.equal(left, right)
    assert native_grads.keys() == routed_grads.keys()
    assert all(value.dtype == torch.float32 for value in routed_grads.values())
    reference = torch.cat([native_grads[name].double().flatten() for name in native_grads])
    candidate = torch.cat([routed_grads[name].double().flatten() for name in native_grads])
    # Only rounding differs; the derivative of the same function is unchanged.
    assert (candidate - reference).norm() <= 1e-4 * reference.norm()
    assert torch.count_nonzero(routed_grads["decode.2.weight"])


@pytest.mark.amhf_model_runtime
def test_fp64_head_is_inactive_without_gradients_or_for_odd_gating(case):  # noqa: F811
    import torch
    from vkm_world.representations.world0.structured_pse import _FP64_HEAD_GRADIENT, fp64_head_gradient

    frozen, _ = _run(case, grad=False)
    routed_frozen, _ = _run(case, fp64_head=True, grad=False)
    for left, right in zip(frozen, routed_frozen, strict=True):
        assert torch.equal(left, right) and left.grad_fn is None
    odd, odd_grads = _run(case, odd_gated=True)
    odd_routed, odd_routed_grads = _run(case, odd_gated=True, fp64_head=True)
    for left, right in zip(odd, odd_routed, strict=True):
        assert torch.equal(left, right)
    assert all(torch.equal(odd_grads[name], odd_routed_grads[name]) for name in odd_grads)
    assert _FP64_HEAD_GRADIENT.get() is False
    with pytest.raises(ValueError, match="Boolean"):
        with fp64_head_gradient(1):
            pass
