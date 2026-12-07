"""Verify device residual packing against the original physical NumPy route."""

import numpy as np
import pytest
from scipy import sparse

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from vkm_world.representations.world0.pse_full_domain import NativeMaterialContext, build_full_domain
from vkm_world.representations.world0.solver_capability import classify
from vkm_world.representations.world0.structured_pse import ResidentPSECarrier, UnifiedPhysicsPSE


@pytest.fixture(scope="module")
def physical_domain():
    n = 72
    dofs = np.arange(n)
    graph = sparse.diags((-np.ones(n - 1), np.linspace(2.5, 6., n), -np.ones(n - 1)),
                         (-1, 0, 1), format="csr")
    protected = sparse.csr_matrix(np.column_stack((dofs == 5, dofs == 67)), dtype=np.float64)
    active = dofs < 15
    context = NativeMaterialContext(active, dofs < 48, np.full(n, 2e8), np.where(active, 1e-10, np.nan))
    domain = build_full_domain(graph, dofs, protected=protected, coordinate_scale=np.geomspace(.01, 2., n),
                               xyz=np.column_stack((dofs, -dofs, dofs**2)), partition_size=6, material_context=context)
    return domain, classify(graph)


def _carrier(physical_domain):
    domain, capability = physical_domain
    return ResidentPSECarrier(domain.schema, domain.binding, domain.mechanics,
                              device="cpu", capability=capability)


def test_staged_signed_features_temporal_and_fp64_amplitude_match(physical_domain):
    domain, _ = physical_domain
    carrier = _carrier(physical_domain)
    n = len(domain.permuted_rows)
    coords = np.cos(np.arange(n))
    left = domain.frame(.013 * coords, -.007 * coords, dt_s=0)
    right = domain.frame(-.021 * coords, None, dt_s=309960)
    frames = (left, right, right, left, right, left)
    steps = (0, 309960, 309960, np.iinfo(np.int64).max, 309960, 0)
    perturbed = coords.copy()
    perturbed[3:5] = [1e-42, -1e-60]
    r = np.stack((coords * 1e-240, -coords, np.zeros(n), 1e240 * coords, perturbed, coords))
    expected = carrier.pack(frames, r, time_step_s=steps)
    staged = tuple(carrier.stage_frame(frame, time_step_s=step) for frame, step in zip(frames, steps, strict=True))
    actual = carrier.pack_device(staged, torch.from_numpy(r))
    torch.testing.assert_close(actual.effort, expected.effort, atol=0., rtol=2e-7)
    torch.testing.assert_close(actual.residual_amplitude, expected.residual_amplitude, atol=0., rtol=2e-15)
    torch.testing.assert_close(actual.temporal, expected.temporal, atol=0., rtol=2e-7)
    for lhs, rhs in zip(actual.fields, expected.fields, strict=True):
        torch.testing.assert_close(lhs, rhs, atol=0., rtol=0.)
    assert actual.effort.dtype == torch.float32 and actual.residual_amplitude.dtype == torch.float64
    assert torch.count_nonzero(actual.effort[2]) == 0 and actual.residual_amplitude[2] == 0.
    capped = carrier.pack_device((staged[0],) * 2, torch.from_numpy(r[:2]))
    assert capped.fields[0].stride(0) == 0 and capped.temporal.stride(0) == 0


def test_device_packing_rejects_mismatched_and_unrepresentable_frames(physical_domain):
    domain, _ = physical_domain
    carrier = _carrier(physical_domain)
    n = len(domain.permuted_rows)
    raw = domain.frame(np.zeros(n), None)
    stage = carrier.stage_frame(raw)
    value = torch.zeros((1, n), dtype=torch.float64)
    with pytest.raises(ValueError, match="native FP64"):
        carrier.pack_device([stage], value.float())
    with pytest.raises(ValueError, match="bind this carrier"):
        _carrier(physical_domain).pack_device([stage], value)
    with pytest.raises(ValueError, match="bind this carrier"):
        carrier.pack_device([stage], value, time_step_s=2)
    with pytest.raises(ValueError, match="exact nonnegative time step"):
        carrier.pack_device([raw], value, time_step_s=True)
    value[0, :2] = torch.tensor([1e300, 1e-100], dtype=torch.float64)
    with pytest.raises(ValueError, match="physical precision contract"):
        carrier.pack_device([stage], value)
    value[0, 0] = torch.inf
    with pytest.raises(ValueError, match="physical precision contract"):
        carrier.pack_device([stage], value)


def test_device_packing_retains_model_actions_and_autograd(physical_domain):
    pytest.importorskip("physicsnemo")
    domain, capability = physical_domain
    n = len(domain.permuted_rows)
    coordinates = np.arange(n)
    frame = domain.frame(np.sin(coordinates) * .001, None, dt_s=1000)
    next_frame = domain.frame(np.cos(coordinates) * .002, np.sin(coordinates) * .01, dt_s=2000)
    r = np.stack((np.cos(coordinates), np.sin(coordinates)))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(741)
        model = UnifiedPhysicsPSE(width=8, residual_conditioned=True, full_domain=True).eval()
    carrier = domain.resident(model, device="cpu", capability=capability)
    staged = (carrier.stage_frame(frame, time_step_s=1000), carrier.stage_frame(next_frame, time_step_s=2000))
    observed = []
    hook = model.fields[0].register_forward_pre_hook(lambda module, args: observed.append(args[0].shape[0]))
    old = model(carrier, carrier.pack((frame, next_frame), r, time_step_s=(1000, 2000)), separate_overlap=True)
    inputs = torch.from_numpy(r).requires_grad_()
    new = model(carrier, carrier.pack_device(staged, inputs), separate_overlap=True)
    hook.remove()
    assert observed == [4, 2]
    for left, right in zip(old, new, strict=True):
        torch.testing.assert_close(left, right, rtol=1e-5, atol=1e-11)
    weights = (model.overlap_encoder[0].weight, model.decode[-1].weight)
    old_gradient = torch.autograd.grad(sum(mode.square().mean() for mode in old), weights)
    gradients = torch.autograd.grad(sum(mode.square().mean() for mode in new), (*weights, inputs))
    for left, right in zip(old_gradient, gradients[:2], strict=True):
        assert torch.isfinite(right).all() and torch.count_nonzero(right)
        torch.testing.assert_close(left, right, rtol=1e-5, atol=1e-12)
    assert torch.isfinite(gradients[-1]).all() and torch.count_nonzero(gradients[-1])


def test_graph_autocast_keeps_original_precision_boundaries(physical_domain):
    pytest.importorskip("physicsnemo")
    domain, capability = physical_domain
    n = len(domain.permuted_rows)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(124)
        model = UnifiedPhysicsPSE(width=8, residual_conditioned=True, full_domain=True).eval()
    carrier = domain.resident(model, device="cpu", capability=capability)
    frame = carrier.stage_frame(domain.frame(np.zeros(n), None), time_step_s=20)
    direction = torch.sin(torch.arange(n, dtype=torch.float64))
    r = torch.stack((direction, -direction, torch.zeros_like(direction)))
    prepared = carrier.pack_device((frame,) * 3, r)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        fine, coarse = model(carrier, prepared, separate_overlap=True)
    for mode in fine, coarse:
        assert mode.dtype == torch.float64 and torch.isfinite(mode).all() and torch.count_nonzero(mode[0])
        torch.testing.assert_close(mode[0], -mode[1], rtol=2e-6, atol=1e-10)
        assert torch.count_nonzero(mode[2]) == 0
    (fine.square().mean() + coarse.square().mean()).backward()
    for weight in (model.decode[-1].weight, model.overlap_decoder[-1].weight):
        assert weight.dtype == torch.float32 and weight.grad.dtype == torch.float32
        assert torch.isfinite(weight.grad).all() and torch.count_nonzero(weight.grad)


def test_static_only_bf16_excludes_both_signed_paths_from_autocast(physical_domain):
    pytest.importorskip("physicsnemo")
    domain, capability = physical_domain
    n = len(domain.permuted_rows)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(873)
        model = UnifiedPhysicsPSE(width=8, residual_conditioned=True, full_domain=True).eval()
    carrier = domain.resident(model, device="cpu", capability=capability)
    coords = np.arange(n)
    staged = carrier.stage_frame(domain.frame(np.cos(coords) * .001, None), time_step_s=20)
    direction = torch.sin(torch.arange(n, dtype=torch.float64))
    prepared = carrier.pack_device((staged,) * 3, torch.stack((direction, -direction, torch.zeros_like(direction))))
    observations = []

    def observe(name):
        def hook(module, inputs, output):
            observations.append((name, output.dtype, torch.is_autocast_enabled(output.device.type)))
        return hook

    modules = dict(static=model.fields[0], residual=model.residual_encoder, coarse=model.overlap_encoder,
                   edges=model.edge_port, message=model.network, decode=model.decode)
    hooks = [module.register_forward_hook(observe(name)) for name, module in modules.items()]
    try:
        # An ambient wide policy may be active in the trainer. The narrower
        # explicit policy must still keep all residual-dependent paths in FP32.
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            modes = model(carrier, prepared, separate_overlap=True, neural_precision="bf16-static")
    finally:
        for hook in hooks:
            hook.remove()
    assert sorted(observations) == sorted(
        (name, torch.bfloat16 if name == "static" else torch.float32, name == "static") for name in modules)
    for mode in modes:
        assert mode.dtype == torch.float64 and torch.isfinite(mode).all() and torch.count_nonzero(mode[0])
        torch.testing.assert_close(mode[0], -mode[1], rtol=2e-6, atol=1e-10)
        assert torch.count_nonzero(mode[2]) == 0
    sum(mode.square().mean() for mode in modes).backward()
    for weight in (model.fields[0][-1].weight, model.residual_encoder[0].weight, model.decode[-1].weight):
        assert weight.grad.dtype == torch.float32 and torch.isfinite(weight.grad).all()
        assert torch.count_nonzero(weight.grad)


def test_native_proposal_uses_one_staged_parent_and_exact_decoder(physical_domain, monkeypatch):
    pytest.importorskip("physicsnemo")
    domain, capability = physical_domain
    n = len(domain.permuted_rows)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(174)
        model = UnifiedPhysicsPSE(width=8, residual_conditioned=True, full_domain=True).eval()
    carrier = domain.resident(model, device="cpu", capability=capability)
    raw = domain.frame(np.zeros(n), None, dt_s=500)
    load = np.cos(np.arange(n))
    binding = dict(operator_sha256=capability.matrix_sha256, separate_overlap=True)
    expected = model.propose(carrier, raw, load, time_step_s=500, **binding)

    def forbid_reference(*args, **kwargs):
        pytest.fail("Resident proposal reentered host residual packing")

    monkeypatch.setattr(carrier, "pack", forbid_reference)
    stage_frame = carrier.stage_frame
    staged = []

    def note_frame(frame, *, time_step_s):
        staged.append((frame, time_step_s))
        return stage_frame(frame, time_step_s=time_step_s)

    monkeypatch.setattr(carrier, "stage_frame", note_frame)
    options = dict(binding, resident_inference=True)
    proposal = model.propose(carrier, raw, load, time_step_s=500, **options)
    np.testing.assert_allclose(proposal.value, expected.value, atol=1e-10, rtol=2e-6)
    mixed = model.propose(carrier, raw, -load, time_step_s=500, neural_precision="bf16", **options)
    narrow = model.propose(carrier, raw, load, time_step_s=500, neural_precision="bf16-static", **options)
    assert max(proposal.protected_defect, mixed.protected_defect, narrow.protected_defect) < 1e-10
    assert np.isfinite(mixed.value).all() and np.count_nonzero(mixed.learned_complement)
    assert np.isfinite(narrow.value).all() and np.count_nonzero(narrow.learned_complement)
    assert len(staged) == 1
    model.propose(carrier, raw, load, time_step_s=501, **options)
    another_parent = domain.frame(np.ones(n) * .001, None, dt_s=501)
    model.propose(carrier, another_parent, load, time_step_s=501, **options)
    assert [time for _, time in staged] == [500, 501, 501]
    zero = model.propose(carrier, raw, np.zeros(n), time_step_s=500, **options)
    assert not np.count_nonzero(zero.value) and len(staged) == 3
    with pytest.raises(ValueError, match="fp32 or bf16"):
        model.propose(carrier, raw, load, neural_precision="fp16", **options)
