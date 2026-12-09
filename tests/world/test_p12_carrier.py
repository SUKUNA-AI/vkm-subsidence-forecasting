import os

import numpy as np
import pytest
from scipy import sparse

from vkm_world.representations.world0.pse_block import PackedBlockMechanics, normalize_residual
from vkm_world.representations.world0.pse_full_domain import build_full_domain
from vkm_world.representations.world0.pse_schema import load_schema_checkpoint
from vkm_world.representations.world0.solver_capability import classify
from vkm_world.representations.world0.structured_pse import ResidentPSECarrier, UnifiedPhysicsPSE


def _chain(n):
    return sparse.diags((-np.ones(n - 1), np.linspace(3., 4., n), -np.ones(n - 1)), (-1, 0, 1), format="csr")


@pytest.fixture(scope="module")
def case():
    first, second = 144, 48
    matrix = sparse.block_diag((_chain(first), _chain(second)), format="csr")
    n = matrix.shape[0]
    protected = sparse.csr_matrix((np.ones(2), ([0, first], [0, 1])), shape=(n, 2))
    scale = np.geomspace(1e-10, 1e-4, n)
    addresses = 3 * np.arange(n) + np.arange(n) % 2
    xyz = np.column_stack((np.arange(n), np.zeros(n), np.zeros(n)))
    carrier = build_full_domain(matrix, addresses, protected=protected, coordinate_scale=scale,
                                xyz=xyz, partition_size=9)
    return matrix, scale, carrier


def test_full_support_and_exact_metres_energy_dual_and_projection(case):
    matrix, scale, carrier = case
    decoder = carrier.binding.decoder
    lift = decoder.lift
    n = len(scale)
    assert lift.shape == (n, n) and lift.nnz == n
    assert np.all(np.diff(lift.indptr) == 1)
    assert np.all(np.diff(lift.tocsc().indptr) == 1)
    coefficients = np.cos(np.arange(n))
    rhs = np.linspace(-1, 1, n)
    motion = decoder.lift_motion(coefficients)
    np.testing.assert_allclose(motion[carrier.permuted_rows], coefficients / scale[carrier.permuted_rows])
    perm = carrier.permuted_rows
    np.testing.assert_allclose(carrier.binding.ports.trace @ motion, coefficients, rtol=2e-14)
    np.testing.assert_allclose(decoder.restrict_effort(rhs), rhs[perm] / scale[perm])
    assert np.allclose(rhs @ motion, decoder.restrict_effort(rhs) @ coefficients)
    proposal = decoder.components(rhs, coefficients * scale[perm])
    assert proposal.protected_defect < 1e-12
    np.testing.assert_allclose(decoder.protected.T @ (matrix @ proposal.value - rhs), 0., atol=1e-13)
    values = np.linspace(-0.02, 0.02, n)
    frame = carrier.frame(values, None)
    assert not frame.physical.rows["local_Q"].source.valid.any()
    np.testing.assert_allclose(frame.physical.packet.fields["displacement"].values, values[perm], atol=1e-17)
    with pytest.raises(ValueError, match="unique native"):
        build_full_domain(matrix, np.zeros(n, dtype=int), protected=decoder.protected)


def test_work_consistent_sparse_overlap_and_deterministic_local_action(case):
    matrix, _, carrier = case
    blocks = carrier.mechanics
    overlap = blocks.two_level
    weights, basis = overlap.weights, overlap.basis
    np.testing.assert_allclose(np.asarray(weights.sum(axis=1)).ravel(), 1., atol=1e-15)
    assert np.all((np.diff(weights.indptr) >= 1) & (np.diff(weights.indptr) <= 4))
    assert np.all(np.diff(basis.indptr) > 0) and basis.nnz <= basis.shape[0] * 8
    np.testing.assert_allclose(overlap.matrix.diagonal(), np.ones(basis.shape[1]), atol=1e-12)
    mode_ptr = np.r_[0, np.cumsum(overlap.patch_ranks)]
    for lo, hi in zip(mode_ptr[:-1], mode_ptr[1:], strict=True):
        np.testing.assert_allclose(overlap.matrix[lo:hi, lo:hi].toarray(), np.eye(hi-lo), atol=1e-12)
    movement, force = np.arange(basis.shape[1]) / 20, np.sin(np.arange(basis.shape[0]))
    np.testing.assert_allclose(force @ (basis @ movement), (basis.T @ force) @ movement, atol=1e-12)
    np.testing.assert_allclose(basis.T @ (blocks.unit_matrix @ (basis @ movement)), overlap.matrix @ movement,
                               atol=1e-12)
    correction = blocks.local_precondition(force)
    order, ptr = carrier.permuted_rows, blocks.decoder.layout.d_ptr
    for lo, hi in zip(ptr[:-1], ptr[1:], strict=True):
        sl = order[lo:hi]
        np.testing.assert_allclose(matrix[sl][:, sl] @ correction[sl], force[sl], atol=1e-13)
    zones = order < 144
    for col in basis.tocsc().T:
        rows = col.nonzero()[1]
        assert np.all(zones[rows]) or np.all(~zones[rows])


def test_full_domain_preserves_independent_ill_scaled_protected_modes():
    n = 48
    scale = np.geomspace(1e-8, 1e8, n)
    matrix = sparse.diags(scale) @ _chain(n) @ sparse.diags(scale)
    basis = sparse.csr_matrix((np.ones(2), ([0, n-1], [0, 1])), shape=(n, 2))
    carrier = build_full_domain(matrix, np.arange(n), protected=basis, partition_size=6)
    decoder = carrier.binding.decoder
    assert (decoder.protected != 0).astype(int).toarray().tolist() == basis.toarray().tolist()
    np.testing.assert_allclose((decoder.protected.T @ decoder.protected_action).diagonal(), [1., 1.], atol=1e-15)
    rhs = np.r_[1e-7, np.zeros(n-2), 1e7]
    correction = decoder.components(rhs, np.zeros(n))
    np.testing.assert_allclose(basis.T @ (matrix @ correction.value), basis.T @ rhs, atol=1e-13, rtol=1e-15)


def test_full_domain_quantizes_localized_signed_residual_by_norm(case):
    matrix, _, carrier = case
    binding, blocks = carrier.binding, carrier.mechanics
    n = matrix.shape[0]
    r = np.zeros((2, n))
    r[0, :4] = [1., -1e-52, 1e-42, .27371653]
    before = r.copy()
    frame = carrier.frame(np.zeros(n), None)
    capability = classify(matrix)
    full = ResidentPSECarrier(carrier.schema, binding, blocks, device="cpu", capability=capability)
    recorded = full.pack((frame, frame), r)
    direction, amplitude = normalize_residual((binding.decoder.lift.T @ r.T).T, blocks.inverse_stiffness_root)
    exact_tiny_coordinate = int(np.flatnonzero(carrier.permuted_rows == 1)[0])
    assert direction[0, exact_tiny_coordinate] < 0 and recorded.effort[0, exact_tiny_coordinate] == 0.
    fp32 = np.finfo(np.float32)
    quantized = recorded.effort.numpy().astype(np.float64)
    quantized[np.abs(quantized) < fp32.tiny] = 0.
    norm_error = float(np.linalg.norm(direction[0] - quantized[0]))
    assert 0. < norm_error <= 4. * fp32.eps * np.linalg.norm(direction[0])
    np.testing.assert_array_equal(recorded.residual_amplitude.numpy(), amplitude)
    np.testing.assert_array_equal(r, before)
    legacy = ResidentPSECarrier(carrier.schema, binding, PackedBlockMechanics(binding.decoder), device="cpu",
                                capability=capability)
    with pytest.raises(ValueError, match="Normalized Galerkin residual is outside FP32 model precision"):
        legacy.pack((frame, frame), r)


@pytest.mark.amhf_model_runtime
def test_physicsnemo_full_candidate_uses_the_learned_overlap_and_protects_work(case):
    import torch

    device = os.environ.get("AMHF_P12_TEST_DEVICE", "cpu")
    matrix, _, carrier = case
    torch.manual_seed(4)
    model = UnifiedPhysicsPSE(width=8, residual_conditioned=True, full_domain=True).to(device)
    resident = carrier.resident(model, device=device, capability=classify(matrix))
    rng = np.random.default_rng(42)
    rhs = rng.normal(size=matrix.shape[0])
    local_baseline = carrier.mechanics.local_precondition(rhs).copy()
    frame = carrier.frame(rhs * 0.001, -rhs * 0.0003, dt_s=500)
    r = np.vstack((rhs, -rhs, np.zeros_like(rhs)))
    prepared = resident.pack((frame,) * len(r), r, time_step_s=500)
    output = model(resident, prepared)
    assert output.shape == r.shape and torch.count_nonzero(output[2]) == 0
    assert torch.linalg.vector_norm(output[0]+output[1]) <= 1e-5 * torch.linalg.vector_norm(output[0]) + 1e-14
    (output.square().mean()).backward()
    assert torch.count_nonzero(model.overlap_encoder[0].weight.grad)
    assert torch.count_nonzero(model.overlap_decoder[-1].weight.grad)
    keyword = dict(operator_sha256=carrier.binding.decoder.operator_sha256, time_step_s=500)
    active = model.propose(resident, frame, rhs, **keyword)
    ablated = model.propose(resident, frame, rhs, ablate_overlap=True, **keyword)
    assert np.linalg.norm(active.learned_complement - ablated.learned_complement) > 1e-10
    assert active.protected_defect < 1e-10 and ablated.protected_defect < 1e-10
    np.testing.assert_array_equal(local_baseline, carrier.mechanics.local_precondition(rhs))
    prior = UnifiedPhysicsPSE(width=8, residual_conditioned=True)
    with pytest.raises(ValueError, match="architecture"):
        load_schema_checkpoint(prior, dict(schema=model.schema.manifest(), signature=model.signature,
                                           model=model.state_dict()))


def test_protected_decoder_split_matches_same_combined_coefficients(case):
    matrix, scale, carrier = case
    decoder = carrier.binding.decoder
    rhs = np.random.default_rng(42).standard_normal(matrix.shape[0])
    coordinate_scale = scale[carrier.permuted_rows]
    phase = np.arange(len(scale))
    fine = 1e-5 * coordinate_scale * np.sin(phase)
    coarse = 1e-5 * coordinate_scale * np.cos(phase)
    split = decoder.components(rhs, (fine, coarse), separate_overlap=True)
    combined = decoder.components(rhs, fine + coarse)
    tolerance = 64 * np.finfo(np.float64).eps * sum(np.linalg.norm(mode) for mode in split.learned_modes)
    assert np.linalg.norm(combined.learned_complement - split.learned_complement) < tolerance
    for mode in split.learned_modes:
        np.testing.assert_allclose(decoder.protected.T @ (matrix @ mode), 0., atol=1e-12)


@pytest.fixture
def deterministic_cuda_neural_graph():
    import torch

    device = torch.device(os.environ.get("AMHF_P12_TEST_DEVICE", "cpu"))
    if device.type == "cuda" and torch.are_deterministic_algorithms_enabled():
        from scripts.amhf_p12.hp_fixed_graph_action import fixed_graph_evaluation

        # The protected decoder comparison uses two graph forwards. Strict
        # PyTorch mode alone leaves sparse CUDA action order uncontrolled.
        with fixed_graph_evaluation():
            yield
    else:
        yield


@pytest.mark.amhf_model_runtime
def test_full_domain_decodes_two_odd_protected_modes_in_one_bistride_pass(case, deterministic_cuda_neural_graph):
    import torch

    device = os.environ.get("AMHF_P12_TEST_DEVICE", "cpu")
    matrix, _, carrier = case
    torch.manual_seed(24)
    model = UnifiedPhysicsPSE(width=8, residual_conditioned=True, full_domain=True).to(device)
    resident = carrier.resident(model, device=device, capability=classify(matrix))
    decoder = carrier.binding.decoder
    rhs = np.random.default_rng(42).standard_normal(matrix.shape[0])
    frame = carrier.frame(rhs * 0.001, -rhs * 0.0003)
    args = dict(operator_sha256=decoder.operator_sha256)
    network_calls = []
    handle = model.network.register_forward_hook(lambda *_: network_calls.append(True))
    try:
        split = model.propose(resident, frame, rhs, separate_overlap=True, **args)
    finally:
        handle.remove()
    assert network_calls == [True]
    fine, coarse = split.learned_modes
    assert fine.shape == coarse.shape == rhs.shape
    assert np.linalg.norm(fine) > 0. and np.linalg.norm(coarse) > 0.
    np.testing.assert_array_equal(fine + coarse, split.learned_complement)
    for mode in split.learned_modes:
        assert not mode.flags.writeable
        np.testing.assert_allclose(decoder.protected.T @ (matrix @ mode), 0., atol=1e-12)
    default = model.propose(resident, frame, rhs, **args)
    assert default.learned_modes is None
    total_scale = np.linalg.norm(fine) + np.linalg.norm(coarse)
    assert np.linalg.norm(default.learned_complement - split.learned_complement) < 2e-6 * total_scale
    opposite = model.propose(resident, frame, -rhs, separate_overlap=True, **args)
    energy_norm = lambda value: np.sqrt(value @ (matrix @ value))
    for positive, negative in zip(split.learned_modes, opposite.learned_modes, strict=True):
        assert energy_norm(positive + negative) < 3e-5 * energy_norm(positive)
    ablated = model.propose(resident, frame, rhs, separate_overlap=True, ablate_overlap=True, **args)
    assert not np.any(ablated.learned_modes[1])
    zero = model.propose(resident, frame, np.zeros_like(rhs), separate_overlap=True, **args)
    assert not any(np.any(mode) for mode in zero.learned_modes)


@pytest.mark.parametrize("odd_gated", [False, True])
@pytest.mark.amhf_model_runtime
def test_hp_signed_modes_and_composed_coarse_pool(case, odd_gated):
    import torch

    matrix, _, carrier = case
    torch.manual_seed(19)
    model = UnifiedPhysicsPSE(width=8, residual_conditioned=True, full_domain=True, odd_gated=odd_gated)
    resident = carrier.resident(model, device="cpu", capability=classify(matrix))
    load = np.random.default_rng(16).standard_normal(matrix.shape[0])
    frame = carrier.frame(load * .001, -load * .0003)
    signed = np.stack((load, -load, np.zeros_like(load)))
    prepared = resident.pack((frame,) * len(signed), signed)
    reference = model(resident, prepared, separate_overlap=True)
    fast = model(resident, prepared, separate_overlap=True, fast_graph=True)
    for mode, expected in zip(fast, reference, strict=True):
        assert torch.count_nonzero(mode[2]) == 0
        torch.testing.assert_close(mode[0], -mode[1], rtol=2e-5, atol=1e-12)
        torch.testing.assert_close(mode, expected, rtol=5e-5, atol=1e-9)
    (fast[0].square().mean() + fast[1].square().mean()).backward()
    assert torch.count_nonzero(model.decode[-1].weight.grad)
    assert torch.count_nonzero(model.overlap_decoder[-1].weight.grad)
    assert resident._pooled_overlap_basis.shape[0] == resident.level_sizes[0]
