from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from vkm_world.representations.world0.pse_schema import load_schema_checkpoint, physical_pse_schema
from vkm_world.representations.world0.solver_capability import classify

from test_p08_unified_pse import physical_case
from test_p10_residual_scaled_pse import _carrier


def _relative_energy_defect(matrix, actual, expected):
    """Compare the correction in the working SPD metric, including small coefficients."""
    error = actual - expected
    expected_energy = float(expected @ (matrix @ expected))
    error_energy = float(error @ (matrix @ error))
    assert np.isfinite(expected_energy) and expected_energy > 0.
    assert np.isfinite(error_energy) and error_energy >= 0.
    return np.sqrt(error_energy / expected_energy)


@pytest.mark.gpu
def test_v3_uses_signed_residual_on_bistride_nodes_and_ports(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("physicsnemo")
    from vkm_world.representations.world0.structured_pse import UnifiedPhysicsPSE

    fixture = physical_case(monkeypatch, source=77)
    original, rhs, _ = fixture.sample(20261206)
    decoder = fixture.binding.decoder
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261206)
        model = UnifiedPhysicsPSE(residual_conditioned=True).eval()
    carrier, frame = _carrier(model, fixture, original, classify(decoder.matrix))
    _, residual = fixture.mechanics.complement_rhs(rhs)
    variants = np.vstack((residual, -residual, 1.e-100 * residual, np.zeros_like(residual)))
    packed = carrier.pack([frame] * len(variants), variants, time_step_s=3_524_220)
    observed = {}

    def retain(key):
        def capture(_, args):
            observed[key] = args[0].detach().cpu()
        return capture

    hooks = (model.network.register_forward_pre_hook(retain("nodes")),
             model.edge_port.register_forward_pre_hook(retain("ports")))
    try:
        answer = model(carrier, packed)
    finally:
        for hook in hooks:
            hook.remove()

    nodes = observed["nodes"].reshape(2 * len(variants), carrier.level_sizes[0], -1)
    assert torch.max(torch.abs(nodes[0] - nodes[len(variants)])) > 1e-8
    ports = observed["ports"][..., -6:-3]
    assert torch.max(torch.abs(ports)) > 1e-6
    torch.testing.assert_close(ports[0], -ports[len(variants)], rtol=0., atol=0.)
    torch.testing.assert_close(ports[..., 2], ports[..., 0] - ports[..., 1], rtol=0., atol=0.)
    positive, negative, scaled, _ = answer.detach().numpy()
    matrix = fixture.mechanics.matrix
    odd_defect = _relative_energy_defect(matrix, positive, -negative)
    scale_defect = _relative_energy_defect(matrix, positive, 1.e100 * scaled)
    # BiStride aggregates FP32 messages independently for each signed row.
    # The Galerkin work metric tests the restored vector without division by
    # individual near-zero coefficients or use of a dimensional absolute floor.
    assert odd_defect < 3e-5
    assert scale_defect < 3e-5
    assert _relative_energy_defect(matrix, positive, negative) > 1.99
    print({"relative_odd_energy_defect": odd_defect, "relative_scale_energy_defect": scale_defect})
    torch.testing.assert_close(answer[3], torch.zeros_like(answer[3]), rtol=0., atol=0.)
    loss = answer[:2].square().mean()
    loss.backward()
    assert torch.isfinite(model.residual_encoder[0].weight.grad).all()
    assert model.residual_encoder[0].weight.grad.abs().max() > 0.
    candidate = model.propose(carrier, frame, rhs, time_step_s=3_524_220,
                              operator_sha256=decoder.operator_sha256)
    expected = decoder.components(rhs, answer[0].detach().numpy())
    np.testing.assert_allclose(candidate.value, expected.value, rtol=1e-8, atol=1e-10)
    assert candidate.protected_defect < 1e-12
    load_schema_checkpoint(model, {"schema": model.schema.manifest(), "signature": model.signature,
                                   "model": model.state_dict()})
    with pytest.raises(ValueError, match="schema fields"):
        load_schema_checkpoint(model, {"schema": physical_pse_schema(residual_scaled=True).manifest()})


@pytest.mark.gpu
def test_v3_coarse_channel_carries_remote_direction_and_reads_current_time(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("physicsnemo")
    from scipy.sparse.csgraph import shortest_path

    from vkm_world.representations.world0.structured_pse import UnifiedPhysicsPSE

    fixture = physical_case(monkeypatch, source=56)
    original, rhs, _ = fixture.sample(971)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(236)
        model = UnifiedPhysicsPSE(residual_conditioned=True).eval()
    matrix = fixture.mechanics.unit_matrix
    decoder = fixture.binding.decoder
    carrier, frame = _carrier(model, fixture, original, classify(decoder.matrix))
    _, residual = fixture.mechanics.complement_rhs(rhs)
    implicit = carrier.pack([frame], [residual])
    zero = carrier.pack([frame], [residual], time_step_s=0)
    later = carrier.pack([frame], [residual], time_step_s=12_000_000)
    torch.testing.assert_close(implicit.temporal, torch.zeros_like(implicit.temporal))
    assert torch.all(zero.temporal[..., 1] == 1.)
    assert torch.max(later.temporal[..., 2]) > 0.
    with pytest.raises(ValueError, match="exact nonnegative"):
        carrier.pack([frame], [residual], time_step_s=True)
    with pytest.raises(ValueError, match="exact nonnegative"):
        carrier.pack([frame], [residual], time_step_s=-1)
    with torch.no_grad():
        assert torch.linalg.vector_norm(model(carrier, implicit) - model(carrier, later)) > 0.
    # On the coefficient graph, the distant response cannot come from the
    # direct local covector or a single application of the signed tangent.
    distances = shortest_path(matrix, directed=False, unweighted=True)
    owners = fixture.binding.coefficient_owners
    admissible = (owners[:, None] != owners[None, :]) & np.isfinite(distances)
    first, distant = np.unravel_index(np.argmax(np.where(admissible, distances, 0.)), distances.shape)
    assert distances[first, distant] >= 2. and matrix[first, distant] == 0.
    effort = torch.zeros_like(later.effort)
    effort[0, first] = 1.
    impulse = replace(later, effort=effort, residual_amplitude=torch.ones_like(later.residual_amplitude))
    with torch.no_grad():
        response = model(carrier, impulse)[0, distant]
    observed = []

    def disable_coarse(_, args, value):
        observed.append(value.detach().clone())
        return torch.zeros_like(value)

    hook = model.coarse_residual.register_forward_hook(disable_coarse)
    try:
        with torch.no_grad():
            no_coarse = model(carrier, impulse)[0, distant]
    finally:
        hook.remove()
    assert observed and response != no_coarse
    print({"coefficient_graph_distance": distances[first, distant],
           "response_with_coarse_m": response.item(), "response_without_coarse_m": no_coarse.item(),
           "coarse_changed_response_m": (response - no_coarse).abs().item()})


@pytest.mark.gpu
def test_v3_reuses_canonical_work_conjugation_and_binds_current_carrier(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("physicsnemo")
    from scipy import sparse

    from vkm_world.representations.world0.pse_decoder import PhysicalDecoder, canonical_lift
    from vkm_world.representations.world0.structured_pse import PhysicalGraphBinding, UnifiedPhysicsPSE

    case = physical_case(monkeypatch, source=87)
    original, r1, _ = case.sample(632)
    _, r2, _ = case.sample(633)
    decoder = case.binding.decoder
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261206)
        model = UnifiedPhysicsPSE(residual_conditioned=True).eval()
    proof = classify(decoder.matrix)
    carrier, frame = _carrier(model, case, original, proof)
    rotations = tuple(np.linalg.qr(np.random.default_rng(i).normal(size=(n, n)))[0]
                      for i, n in enumerate(decoder.layout.d_i))
    changed_lift = decoder.lift @ sparse.block_diag([sparse.coo_matrix(x) for x in rotations], format="csr")
    remapped = PhysicalDecoder(decoder.matrix, decoder.operator_sha256, decoder.layout,
                               canonical_lift(changed_lift, decoder.layout, rotations), decoder.protected)
    moved = PhysicalGraphBinding(case.binding.graph, remapped, case.binding.ports,
                                 effort_scale=case.binding.effort_scale,
                                 coefficient_scale=case.binding.coefficient_scale)
    new_carrier, new_frame = _carrier(model, case, original, proof, moved)
    _, complement = carrier.blocks.complement_rhs(r1)
    bundle = carrier.pack([frame], [complement], time_step_s=3_524_220)
    with pytest.raises(ValueError, match="bind the current carrier"):
        model(new_carrier, bundle)
    args = {"operator_sha256": decoder.operator_sha256, "time_step_s": 3_524_220}
    old = model.propose(carrier, frame, r1, **args)
    same = model.propose(new_carrier, new_frame, r1, **args)
    covariance_defect = _relative_energy_defect(decoder.matrix, same.learned_complement, old.learned_complement)
    assert covariance_defect < 3e-5
    other = model.propose(carrier, frame, r2, **args)
    combined = model.propose(carrier, frame, r1 + r2, **args)
    total = old.learned_complement + other.learned_complement
    defect = np.linalg.norm(combined.learned_complement - total) / np.linalg.norm(total)
    assert np.isfinite(defect)
    print({"basis_covariance_relative_energy_defect": covariance_defect,
           "basis_covariance_defect_m": np.linalg.norm(same.learned_complement - old.learned_complement),
           "relative_raw_complement_superposition_defect": defect})


def test_v3_schema_binds_early_residual_and_remains_distinct():
    import json

    jsonschema = pytest.importorskip("jsonschema")
    path = Path(__file__).resolve().parents[2] / "schemas/physical_feature_schema.schema.json"
    verifier = jsonschema.Draft202012Validator(json.loads(path.read_text(encoding="utf-8")))
    manifests = [physical_pse_schema().manifest(), physical_pse_schema(residual_scaled=True).manifest(),
                 physical_pse_schema(residual_conditioned=True).manifest()]
    for manifest in manifests:
        verifier.validate(manifest)
    v3 = physical_pse_schema(residual_conditioned=True)
    assert v3.residual_conditioned and v3.residual_scaled
    with pytest.raises(ValueError, match="schema fields"):
        v3.require(manifests[1])
    del manifests[2]["residual_message_policy"]
    with pytest.raises(jsonschema.ValidationError):
        verifier.validate(manifests[2])
