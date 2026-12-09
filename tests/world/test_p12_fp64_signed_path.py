import numpy as np
import pytest

from vkm_world.representations.world0.solver_capability import classify
from vkm_world.representations.world0.structured_pse import UnifiedPhysicsPSE

from test_p12_carrier import case  # noqa: F401


def _run(case, *, path=None, fast_graph=True, fixed_graph=False, grad=True):
    from contextlib import ExitStack

    import torch
    from vkm_world.representations.world0.structured_pse import fp64_signed_path

    matrix, _, carrier = case
    torch.manual_seed(23)
    model = UnifiedPhysicsPSE(width=8, residual_conditioned=True, full_domain=True)
    resident = carrier.resident(model, device="cpu", capability=classify(matrix))
    load = np.random.default_rng(29).standard_normal(matrix.shape[0])
    frame = carrier.frame(load * .001, -load * .0003)
    prepared = resident.pack((frame, frame), np.stack((load, .5 * load)))
    with ExitStack() as stack:
        if fixed_graph:
            from scripts.amhf_p12.hp_fixed_graph_action import fixed_graph_evaluation

            stack.enter_context(fixed_graph_evaluation())
        if path is not None:
            stack.enter_context(fp64_signed_path(full=path == "full"))
        stack.enter_context(torch.set_grad_enabled(grad))
        modes = model(resident, prepared, separate_overlap=True, fast_graph=fast_graph)
    if not grad:
        return modes, None, model
    weights = torch.linspace(-1., 2., modes[0].numel(), dtype=torch.float64).reshape(modes[0].shape)
    ((modes[0] * weights).sum() + modes[1].square().sum()).backward()
    return modes, {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}, model


def _flat(grads, names):
    import torch

    return torch.cat([grads[name].double().flatten() for name in names])


@pytest.mark.amhf_model_runtime
@pytest.mark.parametrize("fast_graph", (True, False))
def test_signed_path_approaches_full_fp64_reference(case, fast_graph):  # noqa: F811
    import torch

    native, native_grads, model = _run(case, fast_graph=fast_graph)
    signed, signed_grads, _ = _run(case, path="signed", fast_graph=fast_graph)
    full, full_grads, _ = _run(case, path="full", fast_graph=fast_graph)
    assert all(p.dtype == torch.float32 for p in model.parameters())
    assert native_grads.keys() == signed_grads.keys() == full_grads.keys()
    assert all(value.dtype == torch.float32 for value in signed_grads.values())
    for n, s, f in zip(native, signed, full, strict=True):
        assert s.dtype == torch.float64
        assert (s - f).norm() <= (n - f).norm() + 1e-300
    names = sorted(native_grads)
    reference = _flat(full_grads, names)
    assert (_flat(signed_grads, names) - reference).norm() <= 1e-4 * reference.norm()
    assert (_flat(native_grads, names) - reference).norm() <= 1e-2 * reference.norm()


@pytest.mark.amhf_model_runtime
def test_signed_path_is_repeatable_and_works_with_the_fixed_graph_tree(case):  # noqa: F811
    import torch
    from vkm_world.representations.world0.structured_pse import _FP64_SIGNED_PATH, fp64_signed_path

    first, _, _ = _run(case, path="signed", grad=False)
    second, _, _ = _run(case, path="signed", grad=False)
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))
    fixed, fixed_grads, _ = _run(case, path="signed", fast_graph=False, fixed_graph=True)
    plain, _, _ = _run(case, path="signed", fast_graph=False)
    assert all(m.dtype == torch.float64 for m in fixed)
    assert all((a - b).norm() <= 1e-12 * max(b.norm(), 1e-300) for a, b in zip(fixed, plain, strict=True))
    assert all(value.dtype == torch.float32 for value in fixed_grads.values())
    assert _FP64_SIGNED_PATH.get() is None
    with pytest.raises(ValueError, match="Boolean"):
        with fp64_signed_path(1):
            pass
