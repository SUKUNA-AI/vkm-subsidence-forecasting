"""Synthetic CPU coverage of the opt-in R3 decoder, envelope and final energy decision."""

import numpy as np
import pytest
from scipy import sparse
from scipy.optimize import nnls

torch = pytest.importorskip("torch")

from scripts.amhf_p12.hp_r3_objective import r3_derivative, r3_mechanical_choice, r3_objective
from scripts.amhf_p12.sparse_train import CSRAction, SparseObjective
from test_p12_carrier import case  # noqa: F401


def _double(values):
    return torch.tensor(values, dtype=torch.float64)


def test_regular_faces_sparse_forces_and_derivative():
    matrix = _double([[4, 1, 0, 0], [1, 3, 0, 0], [0, 0, 2, .5], [0, 0, .5, 1]])
    action = CSRAction(sparse.csr_matrix(matrix.numpy()), "cpu", symmetric=True)
    rhs = _double([[3, 2, 1, 2], [3, -2, 1, 2], [-3, 2, 1, 2], [-3, -2, 1, 2]])
    p = _double([[0, 0, .5, 0]]).repeat(4, 1)
    f, g = (v.repeat(4, 1).requires_grad_() for v in torch.linalg.inv(matrix)[:2])
    loss, raw, guarded, scales = r3_objective(action, rhs, p, f, g)
    assert loss.shape == (4,) and loss.dtype == torch.float64 and not scales.requires_grad
    torch.testing.assert_close(scales, rhs[:, :2].clamp_min(0))
    torch.testing.assert_close(raw, p + g + f)
    for i, r in enumerate(rhs):
        basis = torch.stack((f[i], g[i])).detach().numpy().T
        x, error = nnls(matrix.numpy() @ basis, (r - matrix @ p[i]).numpy())
        torch.testing.assert_close(guarded[i], p[i] + torch.from_numpy(basis @ x))
        expected = .5 * ((matrix @ raw[i] - r).square().sum() + error**2) / r.square().sum()
        torch.testing.assert_close(loss[i], expected)
    grads = torch.autograd.grad(loss.sum(), (f, g))
    expected = r3_derivative(action, rhs, raw, guarded, scales)
    for observed, target in zip(grads, expected, strict=True):
        torch.testing.assert_close(observed, target, atol=1e-14, rtol=1e-13)
        assert observed[-1].norm() > 0  # both NNLS rays off, raw still alive
    assert torch.autograd.gradcheck(lambda a, b: r3_objective(matrix, rhs, p, a, b)[0],
                                    (f, g), atol=1e-8, rtol=1e-6)


@pytest.mark.parametrize("factor", [1., -1e-200, 1e200])
def test_degenerate_rays_rank_threshold_and_force_units(factor):
    rhs = _double([[1, 1, 0]]).repeat(5, 1) * factor
    f = (_double([[0, 0, 0], [0, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0]]) * factor).requires_grad_()
    g = _double([[0, 0, 0], [1, 0, 0], [2, 0, 0], [1, 1e-12, 0], [-1, 0, 0]]) * factor
    loss, raw, guarded, scales = r3_objective(lambda x: x, rhs, torch.zeros_like(rhs), f, g)
    assert (scales >= 0).all() and (scales.count_nonzero(dim=1) <= 1).all()
    torch.testing.assert_close(guarded[0], torch.zeros_like(rhs[0]))
    torch.testing.assert_close(guarded[1:] / factor, _double([[1, 0, 0]]).repeat(4, 1), atol=2e-12, rtol=2e-12)
    assert loss[0] == 1
    gradient, = torch.autograd.grad(loss.sum(), f)
    explicit, _ = r3_derivative(lambda x: x, rhs, raw, guarded, scales)
    torch.testing.assert_close(gradient * factor, explicit * factor, atol=1e-14, rtol=1e-13)


def test_regular_oblique_rays_reuse_runtime_scales_and_match_directional_derivative():
    from scripts.amhf_p12.sparse_train import _scales_from_images

    rhs = _double([[3, 1, 2]])
    p = _double([[.2, 0, 0]])
    fine = _double([[1, 0, 0]]).requires_grad_()
    coarse = _double([[1, 1, .1]])
    direction = _double([[.6, -.2, .4]])

    def evaluate(f):
        return r3_objective(lambda x: x, rhs, p, f, coarse)

    loss, _, _, scales = evaluate(fine)
    assert (scales > 0).all()
    assert torch.equal(scales, _scales_from_images(rhs - p, torch.stack((fine, coarse), 1)))
    loss.sum().backward()
    h = 1e-5
    numeric = (evaluate(fine + h * direction)[0] - evaluate(fine - h * direction)[0]) / (2 * h)
    torch.testing.assert_close((fine.grad * direction).sum(1), numeric, rtol=1e-8, atol=1e-10)


def test_missing_denominators_bad_precision_and_protected_only_solution():
    rhs = _double([[2, 1]])
    zero = torch.zeros_like(rhs)
    with pytest.raises(ValueError, match="nonzero"):
        r3_objective(lambda x: x, zero, zero, zero, zero)
    with pytest.raises(ValueError, match="FP64"):
        r3_objective(lambda x: x, rhs, zero, zero.float(), zero)
    with pytest.raises(FloatingPointError):
        r3_objective(lambda x: x, rhs, zero, zero + torch.nan, zero)
    loss, _, guarded, scales = r3_objective(lambda x: x, rhs, rhs, zero, zero)
    assert not loss.any() and not scales.any()
    torch.testing.assert_close(guarded, rhs)


def test_final_energy_physical_veto_anchor_and_classical_fallback():
    action = CSRAction(sparse.eye(2, format="csr"), "cpu", symmetric=True)
    rhs = _double([[1, 0]]).repeat(7, 1)
    anchor = rhs * .5
    anchor[4] = rhs[4] * 3
    guarded = _double([[1, 0], [3, 0], [.2, 0], [.5 + 1e-16, 0], [1, 0], [1, 0], [np.nan, 0]])
    physical = torch.ones(len(rhs), dtype=torch.bool)
    physical[5] = False
    options = dict(parent_rhs=4 * rhs, guarded_ok=physical, anchor_ok=torch.ones_like(physical))
    selected, info = r3_mechanical_choice(action, rhs, guarded, anchor, **options)
    torch.testing.assert_close(selected[:, 0], _double([1, .5, .5, .5, 0, .5, .5]), rtol=0, atol=0)
    assert info["use_guarded"].tolist() == [True] + [False] * 6
    assert info["fallback"].tolist() == [False] * 4 + [True, False, False]
    assert (info["use_guarded"] | info["use_anchor"] | info["fallback"]).all()
    assert info["guarded_radius"][3] > 0
    torch.testing.assert_close(info["q"], 1 - selected[:, 0])
    torch.testing.assert_close(info["R"], info["q"] / 4)
    options["anchor_ok"][0] = False
    _, rejected = r3_mechanical_choice(action, rhs, guarded, anchor, abs_operator=action, **options)
    assert rejected["fallback"][0]
    with pytest.raises(ValueError, match="nonzero"):
        r3_mechanical_choice(action, rhs, guarded, anchor, **dict(options, parent_rhs=rhs * 0))


def test_rounding_certificate_includes_cancellation_inside_spmv():
    a = 1e14
    matrix = _double([[a + 1, -a], [-a, a + 1]])
    rhs = _double([[1, 1]])
    ok = torch.ones(1, dtype=torch.bool)
    selected, info = r3_mechanical_choice(matrix, rhs, rhs, rhs * 0, parent_rhs=rhs,
                                           guarded_ok=ok, anchor_ok=ok)
    assert info["guarded_energy"] == -2
    assert info["guarded_radius"] > 2
    assert info["use_anchor"] and not selected.any()


@pytest.mark.amhf_model_runtime
@pytest.mark.parametrize("fast_graph", [False, True])
def test_real_signed_decoder_zero_addition_gradient_and_legacy_isolation(case, fast_graph):  # noqa: F811
    from scripts.amhf_p12.hp_fixed_graph_action import fixed_graph_evaluation
    from vkm_world.representations.world0.pse_schema import load_schema_checkpoint
    from vkm_world.representations.world0.solver_capability import classify
    from vkm_world.representations.world0.structured_pse import UnifiedPhysicsPSE, fp64_signed_path

    matrix, _, carrier = case
    torch.manual_seed(47)
    legacy = UnifiedPhysicsPSE(width=8, residual_conditioned=True, full_domain=True)
    resident = carrier.resident(legacy, device="cpu", capability=classify(matrix))
    decoder = carrier.binding.decoder
    physics = SparseObjective(decoder, device="cpu")
    load = np.random.default_rng(42).standard_normal(matrix.shape[0])
    frame = carrier.frame(load * .001, -load * .0003)
    rhs = torch.from_numpy(np.stack((load, -load)))
    p = physics.protected_base(rhs)
    # Independent synthetic coarse basis. H removes both Zp and this mode.
    z = torch.from_numpy(np.column_stack((decoder.protected.toarray(), np.ones(len(load)))))
    gram = z.T @ physics.operator(z.T).T

    def q(rows):
        return torch.linalg.solve(gram, z.T @ rows.T).T @ z.T

    def project(rows):
        return rows - q(physics.operator(rows))

    g = q(rhs) - p
    residual = rhs - physics.operator(p + g)
    local = project(residual * physics.invdiag)
    prepared = resident.pack((frame, frame), residual.numpy())
    options = dict(lift_action=physics.lift_action, fast_graph=fast_graph)
    with torch.no_grad():
        before = legacy(resident, prepared, fast_graph=fast_graph)
    assert before.norm() > 0
    with pytest.raises(ValueError, match="r3_addition_model"):
        legacy.r3_addition(resident, prepared, **options)
    rng = torch.get_rng_state()
    model = legacy.r3_addition_model()
    assert torch.equal(rng, torch.get_rng_state())
    assert legacy.signature != model.signature
    with fixed_graph_evaluation(), fp64_signed_path(full=True):
        delta = model.r3_addition(resident, prepared, **options)
    assert delta.dtype == torch.float64 and delta.requires_grad and not delta.any()
    loss, raw, _, _ = r3_objective(physics.operator, rhs, p, local + project(delta), g)
    torch.testing.assert_close(raw, p + g + local, rtol=0, atol=0)
    loss.sum().backward()
    for head in (model.decode, model.overlap_decoder):
        gradient = head[-1].weight.grad
        assert torch.isfinite(gradient).all() and gradient.norm() > 0
    assert all(parameter.grad is None for parameter in legacy.parameters())
    # Inject a fixed nonzero projection to exercise native lifting and checkpoint isolation.
    with torch.no_grad():
        for name in ("decode", "overlap_decoder"):
            getattr(model, name)[-1].load_state_dict(getattr(legacy, name)[-1].state_dict())
        added = model.r3_addition(resident, prepared, **options)
        torch.testing.assert_close(added, physics.lift_action(before), rtol=0, atol=0)
        torch.testing.assert_close(added[0], -added[1], rtol=1e-5, atol=1e-10)
        after = legacy(resident, prepared, fast_graph=fast_graph)
        assert torch.equal(before, after)
        checkpoint = dict(schema=model.schema.manifest(), signature=model.signature, model=model.state_dict())
        with pytest.raises(ValueError, match="architecture"):
            load_schema_checkpoint(legacy, checkpoint)
        restored = legacy.r3_addition_model()
        load_schema_checkpoint(restored, checkpoint)
        assert torch.equal(restored.r3_addition(resident, prepared, **options), added)
