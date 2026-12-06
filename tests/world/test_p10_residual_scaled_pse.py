from dataclasses import replace

import numpy as np
import pytest
from scipy import sparse

from vkm_world.representations.world0.pse_block import PackedBlockMechanics, normalize_residual
from vkm_world.representations.world0.pse_decoder import PhysicalDecoder, canonical_lift
from vkm_world.representations.world0.pse_schema import load_schema_checkpoint, physical_pse_schema
from vkm_world.representations.world0.solver_capability import classify

from test_p08_unified_pse import physical_case


def test_whitened_residual_preserves_sign_scale_and_zero():
    diagonal = np.array([4., 81., 25.])
    inverse_root = 1. / np.sqrt(diagonal)
    covector = np.array([4., -12., 3.])
    ratios = np.array([1e-250, 1., 1e250])
    effort, amplitude = normalize_residual(
        np.vstack((ratios[:, None] * covector, -covector, np.zeros(3))), inverse_root
    )
    np.testing.assert_allclose(np.linalg.norm(effort[:4], axis=1), 1., rtol=2e-15)
    np.testing.assert_allclose(effort[:3], np.tile(effort[1], (3, 1)), rtol=2e-15)
    np.testing.assert_array_equal(effort[3], -effort[1])
    np.testing.assert_array_equal(effort[4], 0.)
    np.testing.assert_allclose(amplitude[:3] / ratios, amplitude[1], rtol=2e-15)
    np.testing.assert_allclose(amplitude[1] * effort[1] / inverse_root, covector, rtol=2e-15)
    assert amplitude[4] == 0.
    with pytest.raises(ValueError, match="outside FP64 precision"):
        normalize_residual(np.array([[np.nextafter(0., 1.)]]), np.array([0.25]))
    with pytest.raises(ValueError, match="outside FP64 precision"):
        normalize_residual(np.array([[1e300, 1e-100]]), np.ones(2))


def _carrier(model, case, frame, capability, binding=None):
    from vkm_world.representations.world0.structured_pse import ResidentPSECarrier

    physical = frame.physical
    fields = {spec.name: physical.rows[spec.name].source for spec in physical.specs if spec.carrier != "port"}
    frame = model.schema.frame(physical.layout, physical.packet, fields, structural_absent=frame.structural_absent)
    binding = case.binding if binding is None else binding
    blocks = case.mechanics if binding is case.binding else PackedBlockMechanics(binding.decoder)
    return ResidentPSECarrier(model.schema, binding, blocks, device="cpu", capability=capability), frame


@pytest.fixture(scope="module")
def residual_model():
    torch = pytest.importorskip("torch")
    pytest.importorskip("physicsnemo")
    from vkm_world.representations.world0.structured_pse import UnifiedPhysicsPSE

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261206)
        return UnifiedPhysicsPSE(residual_scaled=True).eval()


@pytest.mark.gpu
def test_actual_graph_normalized_candidate_and_deterministic_reference(monkeypatch, residual_model):
    import torch
    from scipy.linalg import norm

    from vkm_world.representations.world0.structured_pse import UnifiedPhysicsPSE

    case = physical_case(monkeypatch, source=70)
    original, rhs, exact = case.sample(20261206)
    decoder = case.binding.decoder
    matrix = decoder.matrix
    proof = classify(matrix)
    assert proof.system_class == "SPD"
    resident, frame = _carrier(residual_model, case, original, proof)
    with pytest.raises(ValueError, match="SPD qualification"):
        _carrier(residual_model, case, original, replace(proof, matrix_sha256="0" * 64))
    with pytest.raises(ValueError, match="SPD qualification"):
        _carrier(residual_model, case, original, replace(proof, system_class="UNQUALIFIED"))
    with pytest.raises(ValueError, match="different feature schema"):
        residual_model.propose(resident, original, np.zeros_like(rhs), operator_sha256=decoder.operator_sha256)
    assert physical_pse_schema().digest != residual_model.schema.digest
    with pytest.raises(ValueError, match="schema fields"):
        load_schema_checkpoint(residual_model, {"schema": physical_pse_schema().manifest()})

    base, residual = case.mechanics.complement_rhs(rhs)
    with pytest.raises(ValueError, match="must be real"):
        resident.pack([frame], [residual.astype(complex)])
    scale = np.array([1e-120, 1., 1e100])
    packed = resident.pack([frame] * 4, np.vstack((scale[:, None] * residual, np.zeros_like(rhs))))
    assert packed.effort.dtype == torch.float32 and packed.residual_amplitude.dtype == torch.float64
    np.testing.assert_array_equal(packed.effort[0].numpy(), packed.effort[2].numpy())
    with torch.no_grad():
        w = residual_model(resident, packed).numpy()
        selected = residual_model(resident, packed.select(torch.tensor([2, 0]))).numpy()
    with pytest.raises(ValueError, match="bind the current carrier"):
        residual_model(resident, replace(packed, carrier_token=object()))
    np.testing.assert_array_equal(w[-1], 0.)
    np.testing.assert_allclose(w[:3] / scale[:, None], np.tile(w[1], (3, 1)), rtol=1e-6, atol=1e-20)
    np.testing.assert_allclose(selected, w[[2, 0]], rtol=1e-5, atol=0.)
    np.testing.assert_array_equal(
        residual_model.propose(resident, frame, np.zeros_like(rhs), operator_sha256=decoder.operator_sha256).value, 0.
    )
    candidates = [residual_model.propose(resident, frame, a * rhs, operator_sha256=decoder.operator_sha256)
                  for a in scale]
    np.testing.assert_allclose(candidates[0].learned_complement / scale[0], candidates[1].learned_complement,
                               rtol=1e-5, atol=1e-16)
    np.testing.assert_allclose(candidates[2].learned_complement / scale[2], candidates[1].learned_complement,
                               rtol=1e-5, atol=1e-16)
    assert max(x.protected_defect for x in candidates) < 1e-12
    with torch.random.fork_rng(devices=[]):
        fixed = UnifiedPhysicsPSE().eval()
    fixed.load_state_dict(residual_model.state_dict())
    fixed_carrier, fixed_frame = _carrier(fixed, case, original, proof)
    fixed_candidate = fixed.propose(fixed_carrier, fixed_frame, 1e-12 * rhs, operator_sha256=decoder.operator_sha256)
    small_candidate = residual_model.propose(resident, frame, 1e-12 * rhs, operator_sha256=decoder.operator_sha256)
    relative = lambda value, target=rhs: norm(matrix @ value - target) / norm(target)
    assert relative(fixed_candidate.value, 1e-12 * rhs) > 1e8 * relative(small_candidate.value, 1e-12 * rhs)
    opposite = residual_model.propose(resident, frame, -rhs, operator_sha256=decoder.operator_sha256)
    oddness_defect = norm(opposite.learned_complement + candidates[1].learned_complement) / norm(
        candidates[1].learned_complement
    )
    assert np.isfinite(oddness_defect)
    residual_model.zero_grad(set_to_none=True)
    single = packed.select(torch.tensor([1]))
    loss = lambda: residual_model(resident, single).square().mean()
    loss().backward()
    for parameter in residual_model.decode.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
    bias = residual_model.decode[-1].bias
    analytic = bias.grad.item()
    with torch.no_grad():
        initial = bias.clone()
        bias.copy_(initial + 1e-3)
        plus = loss().item()
        bias.copy_(initial - 1e-3)
        minus = loss().item()
        bias.copy_(initial)
    np.testing.assert_allclose((plus - minus) / 2e-3, analytic, rtol=2e-4, atol=1e-12)
    graph_calls = []
    hook = residual_model.register_forward_pre_hook(lambda module, args: graph_calls.append(True))

    class ExactSeed:
        operator_sha256 = decoder.operator_sha256

        def __call__(self, vector, *, operator_sha256):
            np.testing.assert_array_equal(vector, rhs)
            assert operator_sha256 == self.operator_sha256
            return exact

    try:
        seeded = residual_model.propose(resident, frame, rhs, operator_sha256=decoder.operator_sha256,
                                       global_action=ExactSeed())
    finally:
        hook.remove()
    assert not graph_calls
    np.testing.assert_array_equal(seeded.learned_complement, 0.)
    np.testing.assert_array_equal(seeded.value, exact)

    direct = sparse.linalg.spsolve(matrix, rhs)
    np.testing.assert_allclose(direct, exact, rtol=1e-11, atol=1e-15)
    np.testing.assert_allclose(matrix @ direct, rhs, rtol=1e-11, atol=1e-5)
    assert np.linalg.norm(decoder.protected.T @ (matrix @ base - rhs)) / np.linalg.norm(rhs) < 1e-13
    assert relative(direct) < 1e-13 and np.isfinite(relative(candidates[1].value))
    jacobi = decoder.components(rhs, decoder.restrict_effort(residual) / case.mechanics.diagonal)
    print({"synthetic_dofs": len(rhs), "synthetic_tets": len(case.tetra), "residual_multipliers": scale.tolist(),
           "raw_untrained_relative_residual": relative(candidates[1].value),
           "fixed_scale_small_raw_relative_residual": relative(fixed_candidate.value, 1e-12 * rhs),
           "residual_scaled_small_raw_relative_residual": relative(small_candidate.value, 1e-12 * rhs),
           "protected_only_relative_residual": relative(base), "projected_jacobi_relative_residual": relative(jacobi.value),
           "direct_relative_residual": relative(direct), "negative_amplitude_oddness_defect": oddness_defect,
           "protected_defect": candidates[1].protected_defect})


@pytest.mark.gpu
def test_actual_graph_respects_declared_canonical_basis(monkeypatch, residual_model):
    from vkm_world.representations.world0.structured_pse import PhysicalGraphBinding

    case = physical_case(monkeypatch, source=29)
    original, rhs, _ = case.sample(910)
    old_binding = case.binding
    decoder = old_binding.decoder
    proof = classify(decoder.matrix)
    resident, frame = _carrier(residual_model, case, original, proof)
    rotations = tuple(np.linalg.qr(np.random.default_rng(i).normal(size=(n, n)))[0]
                      for i, n in enumerate(decoder.layout.d_i))
    raw_lift = decoder.lift @ sparse.block_diag([sparse.coo_matrix(x) for x in rotations], format="csr")
    rebuilt_decoder = PhysicalDecoder(decoder.matrix, decoder.operator_sha256, decoder.layout,
                                      canonical_lift(raw_lift, decoder.layout, rotations), decoder.protected)
    rebuilt = PhysicalGraphBinding(old_binding.graph, rebuilt_decoder, old_binding.ports,
                                  effort_scale=old_binding.effort_scale,
                                  coefficient_scale=old_binding.coefficient_scale)
    transformed, transformed_frame = _carrier(residual_model, case, original, proof, rebuilt)
    a = residual_model.propose(resident, frame, rhs, operator_sha256=decoder.operator_sha256)
    b = residual_model.propose(transformed, transformed_frame, rhs, operator_sha256=decoder.operator_sha256)
    np.testing.assert_allclose(a.learned_complement, b.learned_complement, rtol=1e-5, atol=1e-12)
    singular = (np.zeros_like(rotations[0]), *rotations[1:])
    with pytest.raises(ValueError, match="rank-deficient"):
        canonical_lift(raw_lift, decoder.layout, singular)


@pytest.mark.gpu
def test_actual_graph_rejects_mismatched_port_orientation(monkeypatch, residual_model):
    from vkm_world.representations.world0.physical_ports import PackedPhysicalPorts
    from vkm_world.representations.world0.structured_pse import PhysicalGraphBinding

    case = physical_case(monkeypatch, source=5)
    old_binding = case.binding
    ports = old_binding.ports
    left, right, _, _ = old_binding.port_alignment
    assert len(left) and len(right)
    index = np.searchsorted(ports.offsets, right[0], side="right") - 1
    incidence = ports.incidences[index]
    changed = list(ports.incidences)
    changed[index] = replace(incidence, normal=tuple(-np.asarray(incidence.normal)))
    reverse = PackedPhysicalPorts(ports.trace, ports.offsets, changed, carrier_id=ports.carrier_id)
    with pytest.raises(ValueError, match="outward normals must oppose"):
        PhysicalGraphBinding(old_binding.graph, old_binding.decoder, reverse,
                             effort_scale=old_binding.effort_scale,
                             coefficient_scale=old_binding.coefficient_scale)
    direction = np.sin(np.arange(ports.trace.shape[1]))
    integrated = np.cos(np.arange(ports.trace.shape[0]))
    np.testing.assert_allclose(ports.gather(direction) @ integrated, direction @ ports.scatter_dual(integrated),
                               atol=1e-12)
    assert residual_model.schema.residual_scaled


@pytest.mark.gpu
def test_latent_jump_ablation_keeps_original_physical_maps(monkeypatch, residual_model):
    from vkm_world.representations.world0.structured_pse import TRACE_CHANNELS

    case = physical_case(monkeypatch, source=77)
    original, rhs, _ = case.sample(182)
    decoder = case.binding.decoder
    carrier, frame = _carrier(residual_model, case, original, classify(decoder.matrix))
    kwargs = {"operator_sha256": decoder.operator_sha256}
    complete = residual_model.propose(carrier, frame, rhs, **kwargs)
    observed_jump = []

    def remove_latent_jump(module, args):
        pair = args[0].clone()
        jump = slice(6, 7 * len(TRACE_CHANNELS), 7)
        observed_jump.append(pair[..., jump].abs().max().item())
        pair[..., jump] = 0.
        return (pair,)

    hook = residual_model.edge_port.register_forward_pre_hook(remove_latent_jump)
    try:
        ablation = residual_model.propose(carrier, frame, rhs, **kwargs)
    finally:
        hook.remove()
    assert len(observed_jump) == 1 and observed_jump[0] > 0.
    np.testing.assert_array_equal(complete.protected_bypass, ablation.protected_bypass)
    difference = np.linalg.norm(complete.value - ablation.value)
    assert difference > 0.
    print({"latent_jump_ablation_native_correction_difference_l2_m": difference})
