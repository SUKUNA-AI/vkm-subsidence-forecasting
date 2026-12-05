import numpy as np
import pytest
from scipy import sparse

from test_pse_physical_fibers import fixture


pytestmark = pytest.mark.gpu


def graph_fixture(decoder, frame):
    from vkm_world.representations.world0.p03_neural import SparseOperatorGraph
    from vkm_world.representations.world0.structured_pse import PhysicalGraphBinding

    n = len(frame.layout.kernel_ids)
    index = np.arange(n - 1)
    pair_support = sparse.csr_matrix((np.ones(2 * len(index), dtype=bool), (
        np.r_[index, index + 1], np.r_[index + 1, index],
    )), shape=(n, n))
    graph_operator = sparse.diags((-np.ones(n - 1), 3 * np.ones(n), -np.ones(n - 1)), (-1, 0, 1), format="csr")
    positions = np.column_stack((np.arange(n), np.zeros((n, 2))))
    graph = SparseOperatorGraph(graph_operator, positions, coarse_levels=2,
                                edge_kinds={"shared_physical_port": pair_support})
    return PhysicalGraphBinding(graph, decoder, frame.packet.ports,
                                effort_scale=np.ones(decoder.lift.shape[1]),
                                coefficient_scale=np.full(decoder.lift.shape[1], 0.02))


@pytest.fixture
def model_case():
    torch = pytest.importorskip("torch")
    pytest.importorskip("physicsnemo")
    from vkm_world.representations.world0.structured_pse import PhysicsStructuredEncoder

    torch.manual_seed(20261205)
    decoder, frame = fixture()
    bound = graph_fixture(decoder, frame)
    model = PhysicsStructuredEncoder(frame.specs, coarse_levels=2, width=8, processor_size=1,
                                     edge_kind_names=tuple(bound.graph.edge_kinds))
    return model, bound, frame


def test_real_physicsnemo_forward_uses_signed_pairs_multiple_coordinates_and_full_global(model_case):
    from physicsnemo.models.meshgraphnet import MeshGraphNet
    from physicsnemo.models.meshgraphnet.bsms_mgn import BiStrideMeshGraphNet

    model, bound, frame = model_case
    assert isinstance(model.network, MeshGraphNet)
    assert isinstance(model.network, BiStrideMeshGraphNet)
    assert [level.system.shape[0] for level in bound.graph.levels] == [4, 2]
    assert len(bound.port_alignment[0]) == frame.packet.offsets[-1]
    rhs = np.linspace(-1., 1., bound.decoder.matrix.shape[0])
    operator = bound.decoder.operator_sha256
    authority = sparse.linalg.spsolve(bound.decoder.matrix, rhs)

    class FullGlobal:
        operator_sha256 = operator
        calls = 0

        def __call__(self, value, *, operator_sha256):
            assert operator_sha256 == operator
            assert value.shape == rhs.shape
            self.calls += 1
            np.testing.assert_array_equal(value, rhs)
            return authority

    global_action = FullGlobal()
    with_global = model.propose(bound, frame, rhs, operator_sha256=operator, global_action=global_action)
    local = model.propose(bound, frame, rhs, operator_sha256=operator)
    assert global_action.calls == 1
    assert model(bound, frame, rhs).shape == (bound.decoder.lift.shape[1],)
    np.testing.assert_array_equal(with_global.global_seed, authority)
    assert with_global.protected_defect < 2e-14
    assert np.linalg.norm(with_global.value - local.value) > 1e-3
    np.testing.assert_allclose(bound.decoder.protected.T @ (bound.decoder.matrix @ with_global.value),
                               bound.decoder.protected.T @ rhs, atol=8e-15)
    zero = model.propose(bound, frame, np.zeros_like(rhs), operator_sha256=operator, global_action=global_action)
    np.testing.assert_array_equal(zero.value, 0.)
    assert global_action.calls == 1
    with pytest.raises(ValueError, match="stale"):
        model.propose(bound, frame, rhs, operator_sha256="b" * 64, global_action=global_action)


def test_equal_rms_opposite_sign_affects_complete_decoder_and_finite_backward(model_case):
    import torch

    model, bound, frame = model_case
    _, reverse = fixture(negate=True)
    r = np.cos(np.arange(bound.decoder.matrix.shape[0]) * 0.2)
    operator = bound.decoder.operator_sha256
    signed_a = model.propose(bound, frame, r, operator_sha256=operator)
    signed_b = model.propose(bound, reverse, r, operator_sha256=operator)
    magnitude = np.linalg.norm(signed_a.learned_complement - signed_b.learned_complement)
    assert magnitude > 1e-6
    model(bound, frame, r).square().sum().backward()
    assert all(value.grad is None or torch.isfinite(value.grad).all() for value in model.parameters())
    assert any(value.grad is not None and value.grad.square().sum() > 0 for value in model.field_encoders.parameters())


def test_original_fp64_objective_and_actual_global_preserve_bypass(model_case):
    import torch

    from vkm_world.representations.world0.global_mechanics import GlobalAction
    from vkm_world.representations.world0.pse_training import OriginalMechanicalObjective
    from vkm_world.representations.world0.solver_capability import classify

    model, bound, frame = model_case
    decoder = bound.decoder
    matrix = decoder.matrix
    n = matrix.shape[0]
    r = np.linspace(-1., 1., n)
    action = GlobalAction(matrix, classify(matrix), decoder.protected)
    seed = action(r, operator_sha256=decoder.operator_sha256)
    teacher = sparse.linalg.spsolve(matrix, r)
    coefficients = model(bound, frame, r, global_seed=seed)
    objective = OriginalMechanicalObjective(decoder, np.eye(n, dtype=float)[:2], device="cpu",
                                           residual_floor=1e-12, energy_floor=1e-12, goal_scale=0.1)
    loss = objective(coefficients, r, teacher, global_seed=seed)
    expected = decoder.components(r, coefficients.detach().numpy(), global_seed=seed)
    np.testing.assert_allclose(loss.value.detach().numpy(), expected.value, atol=1e-14, rtol=0.)
    assert loss.value.dtype == torch.float64 and loss.total >= 0.
    loss.total.backward()
    assert any(p.grad is not None and p.grad.isfinite().all() and p.grad.abs().max() > 0
               for p in model.coordinate_decoder.parameters())
    with pytest.raises(ValueError, match="Teacher failed"):
        objective(coefficients, r, -teacher, global_seed=seed)


def test_independent_comparator_readback_on_separate_smoke_case(monkeypatch, model_case):
    from pathlib import Path

    from vkm_world.representations.world0.structured_pse import PhysicsStructuredEncoder

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts/amhf_p07"))
    from pse_independent_eval import measure
    from pse_training_pilot import case_resources

    source = dict(nodes=8, family="serial", carrier="test-smoke", operator_seed=130, case_seeds=[131])
    _, specs, _, _, _ = case_resources(source, "cpu")
    model = PhysicsStructuredEncoder(specs, edge_kind_names=("shared_physical_port",), width=16,
                                     coarse_levels=2, processor_size=1).eval()
    _, measured = measure(source, {}, model)
    arms = measured["cases"][0]["arms"]
    assert set(arms) == {"direct_reuse", "classic_iterative", "global_only", "frozen_local", "frozen_global",
                         "frozen_with_three_sweeps_original"}
    for arm in ("global_only", "frozen_local", "frozen_global", "frozen_with_three_sweeps_original"):
        candidate = arms[arm]
        assert candidate["raw"]["relative"] > 0.
        assert candidate["final"]["relative"] <= 1e-10
        assert (candidate["corrected"] is None) == (candidate["route"] == "EXACT_FALLBACK")


def test_improper_oriented_pair_rejected_and_guard_has_original_fallback(model_case):
    from vkm_world.representations.world0.p03_neural import (
        SparseOperatorGraph,
        solve_corrected,
    )

    _, bound, frame = model_case
    decoder, invalid = fixture(reverse_normal=True)
    with pytest.raises(ValueError, match="normals"):
        graph_fixture(decoder, invalid)
    original = bound.decoder.matrix
    n = original.shape[0]
    original_graph = SparseOperatorGraph(original, np.zeros((n, 3)))
    rhs = np.arange(n, dtype=float) / n
    baseline = solve_corrected(original_graph, rhs)
    bad = solve_corrected(original_graph, rhs, propose=lambda value: np.full_like(value, np.nan))
    assert not bad.warm_start.accepted and bad.fallback
    np.testing.assert_array_equal(baseline.value, bad.value)
    assert bad.residual < 1e-10


def test_complete_model_invariance_after_local_storage_basis_change(model_case):
    from vkm_world.representations.world0.pse_decoder import PhysicalDecoder, canonical_lift
    from vkm_world.representations.world0.pse_features import (
        PhysicalFeatures,
        SignedValues,
        canonical_fiber_values,
    )
    from vkm_world.representations.world0.structured_pse import PhysicalGraphBinding

    model, bound, frame = model_case
    decoder = bound.decoder
    layout = decoder.layout
    rng = np.random.default_rng(116)

    def rotations(widths):
        return tuple(np.linalg.qr(rng.normal(size=(k, k)))[0] if k else np.empty((0, 0)) for k in widths)

    d_maps = rotations(layout.d_i)
    m_maps = rotations(layout.m_i)
    d_transform = sparse.block_diag([sparse.csr_matrix(a) for a in d_maps], format="csr")
    m_transform = sparse.block_diag([sparse.csr_matrix(a) for a in m_maps], format="csr")
    raw_lift = decoder.lift @ d_transform
    canonical = canonical_lift(raw_lift, layout, d_maps)
    rebuilt = PhysicalDecoder(decoder.matrix, decoder.operator_sha256, layout, canonical, decoder.protected)
    new = PhysicalGraphBinding(bound.graph, rebuilt, bound.ports, effort_scale=bound.effort_scale,
                               coefficient_scale=bound.coefficient_scale)
    fields = {spec.name: frame.rows[spec.name].source for spec in frame.specs if spec.carrier != "port"}
    for key, transform, ptr, maps in (
        ("u_basis", d_transform, layout.d_ptr, d_maps), ("q_branch", m_transform, layout.m_ptr, m_maps),
    ):
        initial = fields[key]
        raw = SignedValues(transform.T @ initial.values, initial.valid)
        fields[key] = canonical_fiber_values(raw, ptr, maps)
    same = PhysicalFeatures(layout, frame.packet, fields, frame.specs)
    r = np.linspace(-1., 1., decoder.matrix.shape[0])
    direct = model.propose(bound, frame, r, operator_sha256=decoder.operator_sha256)
    transformed = model.propose(new, same, r, operator_sha256=decoder.operator_sha256)
    np.testing.assert_allclose(direct.value, transformed.value, atol=1e-8, rtol=2e-6)


def test_current_half2_context_and_raw_corrected_fallback_measurements(model_case):
    from vkm_world.representations.world0.pse_context import CausalFeatureBinding, audit_original_correction
    from vkm_world.representations.world0.pse_decoder import DecodedCorrection
    from vkm_world.representations.world0.pse_features import SignedValues
    from vkm_world.representations.world0.step_context import StepContext

    model, bound, initial = model_case
    decoder = bound.decoder
    size = decoder.matrix.shape[0]
    layout = decoder.layout
    recipe = "b" * 64
    r = np.sin(np.arange(size))
    u = np.linspace(-0.2, 0.3, size)
    q0 = np.full(size, 0.3)
    q1 = np.cos(np.arange(size))
    d = np.linspace(1., 2., size)
    common = dict(recipe_sha256=recipe, operator_sha256=decoder.operator_sha256, event_cursor=3)
    first = StepContext("HALF1", 10, 14, parent_fields={"U": u*d, "Q": q0*d, "D": d}, **common)
    second = StepContext("HALF2", 14, 18, parent_fields={"U": u*d, "Q": q1*d, "D": d}, **common)

    def local_fields(context, u, q):
        fields = {spec.name: initial.rows[spec.name].source for spec in initial.specs if spec.carrier != "port"}
        fields["u_basis"] = SignedValues(u[:layout.d_ptr[-1]], np.ones(layout.d_ptr[-1], dtype=bool))
        fields["q_branch"] = SignedValues(q[:layout.m_ptr[-1]], np.ones(layout.m_ptr[-1], dtype=bool))
        return fields

    causal = CausalFeatureBinding(bound, initial.specs, np.arange(size), recipe_sha256=recipe, dt_s=4,
                                  local_fields=local_fields, port_memory=lambda context, q: bound.ports.gather(q))
    first_features = causal(first)
    second_features = causal(second)
    raw_first = model.propose(bound, first_features, r, operator_sha256=decoder.operator_sha256)
    raw_second = model.propose(bound, second_features, r, operator_sha256=decoder.operator_sha256)
    assert first.parent_sha256 != second.parent_sha256
    np.testing.assert_allclose(second_features.packet.fields["memory_trace"].values, bound.ports.gather(q1))
    assert np.linalg.norm(raw_first.value - raw_second.value) > 1e-6
    wrong = StepContext("HALF1", 10, 15, parent_fields=first.parent_fields, **common)
    with pytest.raises(ValueError, match="current-substep"):
        causal(wrong)

    authority = sparse.linalg.factorized(decoder.matrix.tocsc())
    witness = authority(r)
    arbitrary = audit_original_correction(decoder, r, lambda _: raw_second, authority)
    assert arbitrary.raw_relative_residual is not None
    assert arbitrary.final_relative_residual < 1e-10
    corrected = audit_original_correction(
        decoder, r, lambda v: decoder.components(v, np.zeros(decoder.lift.shape[1]), 0.75 * witness), authority,
    )
    wrong_sign = DecodedCorrection(-witness, np.zeros_like(witness), np.zeros_like(witness), -witness, 0.)
    fallback = audit_original_correction(decoder, r, lambda _: wrong_sign, authority)
    assert corrected.route == "CORRECTED" and corrected.corrected_relative_residual < 1e-10
    assert fallback.route == "EXACT_FALLBACK" and fallback.corrected_relative_residual is None
    np.testing.assert_array_equal(fallback.value, witness)
    np.testing.assert_allclose(corrected.value, witness, atol=4e-15)
