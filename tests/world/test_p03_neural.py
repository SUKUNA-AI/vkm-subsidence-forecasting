import numpy as np
import pytest
from scipy import sparse

from vkm_world.representations.world0.scalar_graph import ScalarGraph


pytestmark = pytest.mark.gpu


@pytest.fixture
def ml():
    # The R01 runtime lane runs these tests on CPU as well as the separate CUDA parity.
    pytest.importorskip("physicsnemo")
    from vkm_world.representations.world0 import p03_neural, p03_neural_training

    return p03_neural, p03_neural_training


def test_same_system_corrector_and_unsafe_proposal_fallback(ml):
    neural, training = ml
    case = training.manufactured_case("evaluation", 1)
    true_solution = case.reference
    good = neural.solve_corrected(case.graph, case.rhs, propose=lambda r: true_solution.copy())
    bad = neural.solve_corrected(case.graph, case.rhs, propose=lambda r: -r)
    broken = neural.solve_corrected(case.graph, case.rhs, propose=lambda r: np.full_like(r, np.nan))
    assert good.warm_start.accepted and not good.fallback
    assert good.warm_start.after < 1e-12
    assert bad.fallback and broken.fallback
    assert max(good.residual, bad.residual, broken.residual) < 1e-10
    for result in good, bad, broken:
        np.testing.assert_allclose(result.value, true_solution, rtol=0, atol=1e-8)


def test_native_dof_mapping_and_partition_ports(ml):
    neural, _ = ml
    matrix = sparse.csr_matrix([[2., -1.], [-1., 2.]])
    positions = np.array([[0, 0, 0], [1, 0, 0]])
    graph = neural.SparseOperatorGraph(matrix, positions, native_dofs=[5, 2], native_size=7)
    np.testing.assert_array_equal(graph.to_native([1, 3]), [0, 0, 3, 0, 0, 1, 0])
    np.testing.assert_allclose(graph.coarse_system.toarray(), [[2.]])
    with pytest.raises(ValueError, match="unique"):
        neural.SparseOperatorGraph(matrix, positions, native_dofs=[2, 2])
    with pytest.raises(ValueError, match="Symmetric"):
        neural.SparseOperatorGraph([[2.0, -1.0], [-0.5, 2.0]], positions)


def test_physicsnemo_bistride_sparse_backward_and_deterministic_support(ml):
    import torch

    neural, training = ml
    torch.manual_seed(7)
    case = training.manufactured_case("train", 1)
    graph = case.graph.tensors()
    assert graph is case.graph.tensors()
    model = neural.OperatorCorrection(width=8, processor_size=1)
    residual = torch.as_tensor(case.rhs, dtype=torch.float32)
    prediction = model(graph, residual)
    assert prediction.shape == residual.shape
    assert torch.isfinite(prediction).all()
    physical_residual = residual - torch.sparse.mm(graph.system, prediction[:, None]).flatten()
    physical_residual.square().mean().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    isolated = neural.SparseOperatorGraph(sparse.eye(3, format="csr"), np.zeros((3, 3)))
    assert np.isfinite(model.propose(isolated, [1.0, 0.0, -1.0])).all()
    repeated_case = training.manufactured_case("train", 1)
    np.testing.assert_array_equal(case.graph.representatives, repeated_case.graph.representatives)



def test_typed_graph_preserves_work_and_rejects_mismatched_feature_schema(ml):
    import torch

    neural, _ = ml
    torch.manual_seed(17)
    dofs = np.arange(32)
    matrix = sparse.diags((-np.ones(31), 3 * np.ones(32), -np.ones(31)), [-1, 0, 1], format="csr")
    graph = neural.SparseOperatorGraph(
        matrix, np.column_stack((dofs, np.zeros((32, 2)))),
        native_dofs=dofs + 3, coarse_levels=2,
        row_masks={"contact": dofs < 2}, edge_kinds={"spring": matrix < 0},
    )
    prior = graph.system
    for level in graph.levels:
        displacement = level.prolongation @ np.ones(level.system.shape[0])
        effort = np.arange(level.prolongation.shape[0], dtype=float)
        np.testing.assert_allclose(effort @ displacement, (level.restriction @ effort).sum())
        np.testing.assert_allclose(
            displacement @ (prior @ displacement), level.system.sum(),
        )
        prior = level.system

    ports = neural.PackedPortMap([[1., -1., 0.], [0., 1., -1.], [0., 0., 1.]], [0, 1, 3])
    displacement = np.array([3., 1., 0.])
    effort = np.array([2., 4., 5.])
    np.testing.assert_allclose(ports.gather(displacement) @ effort, displacement @ ports.scatter_dual(effort))
    np.testing.assert_array_equal(ports.widths, [1, 2])

    model = neural.OperatorCorrection(
        width=8, processor_size=1, coarse_levels=2,
        row_mask_names=("contact",), edge_kind_names=("spring",), field_names=("prior_memory",),
    )
    kwargs = {"fields": {"prior_memory": np.linspace(0.1, 0.9, 32)}}
    np.testing.assert_array_equal(model.propose(graph, np.zeros(32), **kwargs), np.zeros(32))
    with pytest.raises(ValueError, match="Physical field names"):
        model.propose(graph, np.ones(32), fields={"unbound": np.zeros(32)})


def test_train_development_evaluation_families_independent(ml):
    _, training = ml
    groups = [training._records(training.case_set(split, 4, 17)) for split in
              ("train", "development", "evaluation")]
    training._assert_disjoint(*groups)
    with pytest.raises(RuntimeError, match="overlap"):
        training._assert_disjoint(groups[0], groups[0])


def test_authoritative_physical_state_memory_energy_and_trial_isolation(ml):
    neural, _ = ml
    graph = ScalarGraph.from_columns(
        [2., 3.], [[1.], [1.]], [10.], [4.], [[[0.2]], [[0.3]]],
        [[[0.5]], [[0.4]]], [(0, 1, [1.], 2.)], world_id="p03:test",
        world_binding_signature="manufactured-physical-ssm",
    )
    old = graph.state()
    force = np.array([3., 4.])
    cold = neural.advance_physical(graph, old, force, 0.5)
    positive = neural.advance_physical(
        graph, old, force, 0.5, proposal=lambda a, r: sparse.linalg.spsolve(a, r))
    fallback = neural.advance_physical(graph, old, force, 0.5, proposal=lambda a, r: -r)
    for result in positive, fallback:
        assert result.step.state.time_s == 0.5
        np.testing.assert_allclose(result.step.state.q, cold.step.state.q, rtol=1e-12)
        np.testing.assert_allclose(result.step.state.memory, cold.step.state.memory, rtol=1e-12)
        assert result.step.relative_energy_residual < 1e-12
        assert result.step.relative_force_residual < 1e-12
        assert result.step.relative_memory_residual < 1e-12
    assert positive.warm_start.accepted and not positive.fallback
    assert fallback.fallback
    np.testing.assert_array_equal(old.memory, 0.0)
    static = neural.advance_physical(graph, old, force, 0.0, proposal=lambda a, r: pytest.fail("dt=0"))
    np.testing.assert_array_equal(static.step.state.memory, old.memory)




def test_prepared_g04_payload_restores_and_refuses_tampering(tmp_path, ml):
    _, training = ml
    manifest = tmp_path / "TRAINING_MANIFEST.json"
    assert not manifest.exists()
    training.main(["manifest", "--output", str(manifest), "--train-cases", "2",
          "--development-cases", "1", "--evaluation-cases", "2"])
    saved, train, development = training.load_training_dataset(manifest)
    training._assert_disjoint(training._records(train), training._records(development))
    assert saved["evaluation"]["opening"] == "after checkpoint freeze"
    assert "operator_id" not in saved["evaluation"]
    assert len(train) == 2 and len(development) == 1
    data_path = tmp_path / saved["data"]["name"]
    with data_path.open("ab") as handle:
        handle.write(b"altered")
    with pytest.raises(RuntimeError, match="hash mismatch"):
        training.load_training_dataset(manifest)
