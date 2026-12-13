import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.amhf_p12.hp_r32_objective import (
    component_values,
    r32_bundle,
    r32_derivative,
    r32_objective,
    standalone_action,
)
from vkm_world.representations.world0 import r32_ray


def _fp64(rows):
    return torch.tensor(rows, dtype=torch.float64)


def _problem(*, skew=0.):
    a = _fp64([[1., .25 + skew], [.25, 4.]])
    h = _fp64([[1., .12], [-.9, 1.], [-1., -.12]])
    dc = _fp64([[.125, .125]]).expand_as(h)
    x = _fp64([[2., -1.]]).expand_as(h)
    rc = torch.ones_like(h)
    r = rc + dc @ a.T
    stage = SimpleNamespace(physics=SimpleNamespace(operator=a),
                            matrix=a.numpy(), residual=r, start=x, load=x @ a.T + r,
                            seed=SimpleNamespace(displacement=dc, remaining=rc))
    return stage, h


def _rows(stage, fine):
    return zip(*(t.detach().numpy() for t in (stage.load, stage.start, stage.residual,
               stage.seed.displacement, stage.seed.remaining, fine)), strict=True)


def _choices(stage, fine, selector=r32_ray.select_ray):
    return [selector(stage.matrix, *row) for row in _rows(stage, fine)]


def _check_components(stage, h, selector=r32_ray.select_ray):
    fine = h.clone().requires_grad_()
    (loss, raw, guard, scales), terms = r32_bundle(stage, fine)
    analytical = r32_derivative(stage, fine)
    torch.testing.assert_close(loss, .5 * (terms[0] + terms[1]))
    assert len(terms) == 2 and all(t.shape == (len(h),) for t in terms)
    assert torch.equal(raw, stage.seed.displacement + fine)
    choices = _choices(stage, h, selector)
    assert torch.equal(guard, _fp64(np.stack([c.guard for c in choices])))
    assert torch.equal(scales, _fp64([[c.alpha, 1.] for c in choices]))
    assert not scales.requires_grad

    # Compare each autograd row component with an explicit derivative and
    # a central difference of physical formulas evaluated with the CPU selector.
    for i, term in enumerate(terms):
        automatic, = torch.autograd.grad(term.sum(), fine, retain_graph=True)
        torch.testing.assert_close(automatic, analytical[i], atol=2e-15, rtol=2e-13)
    combined, = torch.autograd.grad(loss.sum(), fine)
    torch.testing.assert_close(combined, .5 * (analytical[0] + analytical[1]), atol=2e-15, rtol=2e-13)

    for i, row in enumerate(_rows(stage, h)):
        b, x, r, dc, rc, z = row
        matrix = stage.matrix
        expected = choices[i]

        def evaluate(direction):
            decision = selector(matrix, b, x, r, dc, rc, direction)
            assert (decision.policy, decision.fraction) == (expected.policy, expected.fraction)
            image = matrix @ direction
            rho = (rc @ image) / np.linalg.norm(rc) / np.linalg.norm(image)
            work = (rc @ direction) / np.linalg.norm(rc) / np.linalg.norm(direction)
            err = r - matrix @ ((x + decision.guard) - x)
            return np.array([((rc @ rc) / (r @ r)) * (1. - .5 * (rho + work)),
                             (err @ err) / (r @ r)])

        np.testing.assert_allclose([t.detach().numpy()[i] for t in terms], evaluate(z),
                                   atol=3e-15, rtol=1e-14)
        eps = 2e-6 * np.max(np.abs(z))
        numeric = np.stack([(evaluate(z + d) - evaluate(z - d)) / (2 * eps)
                            for d in eps * np.eye(len(z))], axis=1)
        np.testing.assert_allclose(torch.stack(analytical)[:, i].numpy(), numeric,
                                   atol=1e-9, rtol=1e-7)
    return analytical


def test_free_energy_and_fallback_gradients_and_original_q():
    stage, h = _problem()
    choices = _choices(stage, h)
    assert [c.policy for c in choices] == ["free", "energy", "fallback"]
    assert choices[1].fraction == 1.
    assert choices[1].alpha < choices[1].alpha_r
    orientation, guarded = _check_components(stage, h)
    assert not guarded[2].any() and orientation[2].any()

    applied = (stage.start + _fp64(np.stack([c.guard for c in choices]))) - stage.start
    error = applied @ stage.physics.operator - stage.residual
    alpha = choices[1].alpha
    frozen = 2 * alpha * (error[1] @ stage.physics.operator) / stage.residual[1].square().sum()
    assert torch.linalg.vector_norm(guarded[1] - frozen) > .05
    # Both terms are angular on regular faces, including the derivative of w/k.
    torch.testing.assert_close((orientation * h).sum(1), torch.zeros(3, dtype=h.dtype), atol=1e-14, rtol=0.)
    torch.testing.assert_close((guarded * h).sum(1), torch.zeros(3, dtype=h.dtype), atol=1e-14, rtol=0.)


@pytest.mark.parametrize("energy_cap", [False, True])
def test_controlled_half_backoff_gradients(monkeypatch, energy_cap):
    stage, h = _problem(skew=2.**-18)
    h = h[1 if energy_cap else 0].expand_as(h).clone()
    live = r32_ray.select_ray

    def backoff(matrix, b, x, r, dc, rc, direction):
        chosen = live(matrix, b, x, r, dc, rc, direction)
        assert chosen.policy == ("energy" if energy_cap else "free")
        # A controlled selector verdict exercises stable faces a real guard
        # reaches only after a higher fraction has failed its safety checks.
        alpha = .5 * chosen.alpha
        return SimpleNamespace(alpha=alpha, alpha_r=chosen.alpha_r, guard=dc + alpha * direction,
                               policy="energy", fraction=.5)

    monkeypatch.setattr(r32_ray, "select_ray", backoff)
    _check_components(stage, h, backoff)


def test_one_choice_in_bundle_and_independent_native_action(monkeypatch):
    stage, h = _problem()
    live = r32_ray.select_ray
    calls = []

    def spy(matrix, *row):
        calls.append(row)
        return live(matrix, *row)

    monkeypatch.setattr(r32_ray, "select_ray", spy)
    ((loss, raw, _, _), terms) = r32_bundle(stage, h)
    assert len(calls) == len(h)
    for seen, expected in zip(calls, _rows(stage, h), strict=True):
        np.testing.assert_array_equal(seen, expected)

    own = standalone_action(stage, h)
    assert len(calls) == len(h)
    norms = (h @ stage.physics.operator).norm(dim=1, keepdim=True)
    torch.testing.assert_close(own, (h / norms) * stage.seed.remaining.norm(dim=1, keepdim=True))
    torch.testing.assert_close((own @ stage.physics.operator).norm(dim=1), stage.seed.remaining.norm(dim=1))
    assert not torch.equal(own, raw)
    torch.testing.assert_close(loss, r32_objective(stage, h)[0])
    for expected, actual in zip(terms, component_values(stage, h), strict=True):
        torch.testing.assert_close(actual, expected)


def test_zero_direction_selected_affine_branch_and_solved_anchor():
    stage, h = _problem()
    stage.seed.remaining = stage.seed.remaining.clone()
    stage.seed.remaining[-1] = 0.
    stage.residual = stage.seed.remaining + stage.seed.displacement @ stage.physics.operator
    stage.load = stage.start @ stage.physics.operator + stage.residual
    zero = torch.zeros_like(h, requires_grad=True)
    ((loss, raw, guard, scales), terms) = r32_bundle(stage, zero)
    a, rc, r = stage.physics.operator, stage.seed.remaining, stage.residual
    unit = rc[:2] / rc[:2].norm(dim=1, keepdim=True)
    expected = -.5 * ((unit @ a) + (unit @ a).norm(dim=1, keepdim=True) * unit)
    expected *= rc[:2].norm(dim=1, keepdim=True) / r[:2].square().sum(1, keepdim=True)
    go, gg = r32_derivative(stage, zero)
    torch.testing.assert_close(go[:2], expected)
    assert not go[-1].any() and not gg.any()
    assert not standalone_action(stage, zero).any() and not scales[:, 0].any()
    assert torch.equal(raw, stage.seed.displacement) and torch.equal(guard, stage.seed.displacement)
    assert torch.equal(terms[0], rc.square().sum(1) / r.square().sum(1))

    for term, ref in zip(terms, (go, gg), strict=True):
        automatic, = torch.autograd.grad(term.sum(), zero, retain_graph=True)
        torch.testing.assert_close(automatic, ref)
    automatic, = torch.autograd.grad(loss.sum(), zero)
    torch.testing.assert_close(automatic, .5 * go)
    assert (-(go[:2] * rc[:2]).sum(1) > 0.).all()

    # There is no single limit at h=0. No finite differences across this switch.
    eps = 1e-100
    forward = component_values(stage, rc * eps)[0][:2]
    backward = component_values(stage, -rc * eps)[0][:2]
    assert (backward > terms[0][:2]).all() and (forward < terms[0][:2]).all()


@pytest.mark.parametrize("amplitude", [1e-200, 1e-8, 1e8, 1e200])
def test_common_angular_scaling_and_balanced_gradients(amplitude):
    stage, h = _problem()
    base, terms = r32_bundle(stage, h)
    ref = r32_derivative(stage, h)
    fine = (amplitude * h).requires_grad_()
    result, other = r32_bundle(stage, fine)
    torch.testing.assert_close(result[0], base[0], atol=5e-15, rtol=5e-14)
    torch.testing.assert_close(result[2], base[2], atol=5e-15, rtol=5e-14)
    torch.testing.assert_close(standalone_action(stage, fine), standalone_action(stage, h))
    grad = r32_derivative(stage, fine)
    for t, value, g, expected in zip(other, terms, grad, ref, strict=True):
        automatic, = torch.autograd.grad(t.sum(), fine, retain_graph=True)
        torch.testing.assert_close(t, value)
        torch.testing.assert_close(amplitude * automatic, expected, atol=1e-14, rtol=1e-12)
        torch.testing.assert_close(amplitude * g, expected, atol=1e-14, rtol=1e-12)
    # Both terms have the same inverse-amplitude scaling. On this active
    # two-dimensional fixture neither overwhelms the other.
    ratios = (grad[1][:2] * amplitude).norm(dim=1) / (grad[0][:2] * amplitude).norm(dim=1)
    assert ((ratios > .05) & (ratios < 20.)).all()


def test_direction_step_explicitly_improves_force_and_work_orientation():
    stage, h = _problem()
    initial = _fp64([[-1.1, 1.]]).expand_as(h).clone().requires_grad_()
    rc, a = stage.seed.remaining, stage.physics.operator
    assert all(c.policy == "fallback" for c in _choices(stage, initial))
    loss, *_ = r32_objective(stage, initial)
    gradient, = torch.autograd.grad(loss.sum(), initial)
    improved = initial.detach() - .1 * gradient
    own0, own1 = (standalone_action(stage, z) for z in (initial, improved))
    for before, after in ((own0, own1), (own0 @ a, own1 @ a)):
        assert (torch.cosine_similarity(rc, after) > torch.cosine_similarity(rc, before)).all()
    assert (component_values(stage, improved)[0] < component_values(stage, initial)[0]).all()


@pytest.mark.parametrize("factor", [1e-120, 1e120])
def test_joint_physical_unit_scaling(factor):
    stage, h = _problem()
    base, terms = r32_bundle(stage, h)
    own = standalone_action(stage, h)
    ref = r32_derivative(stage, h)
    for name in ("load", "start", "residual"):
        setattr(stage, name, getattr(stage, name) * factor)
    stage.seed.displacement = stage.seed.displacement * factor
    stage.seed.remaining = stage.seed.remaining * factor
    scaled = h * factor
    result, components = r32_bundle(stage, scaled)
    torch.testing.assert_close(result[0], base[0], atol=2e-15, rtol=2e-14)
    torch.testing.assert_close(result[2] / factor, base[2], atol=2e-15, rtol=2e-14)
    torch.testing.assert_close(standalone_action(stage, scaled) / factor, own)
    for component, t, g, gradient in zip(components, terms, r32_derivative(stage, scaled), ref, strict=True):
        torch.testing.assert_close(component, t)
        torch.testing.assert_close(factor * g, gradient, atol=1e-14, rtol=1e-12)


def test_guarded_loss_uses_rounded_native_step(monkeypatch):
    stage, h = _problem()
    stage.start = _fp64([[2.**52, -2.**52]]).expand_as(h)
    guard = _fp64([.75, .6])

    def selected(*_):
        # The forward guard must follow the selector, including FP64 state rounding.
        return SimpleNamespace(alpha=0., guard=guard.numpy(), policy="fallback", fraction=0.)

    monkeypatch.setattr(r32_ray, "select_ray", selected)
    (_, _, output, _), (_, q2) = r32_bundle(stage, h)
    assert torch.equal(output, guard.expand_as(h))
    applied = (stage.start + guard) - stage.start
    error = stage.residual - applied @ stage.physics.operator
    expected = error.square().sum(1) / stage.residual.square().sum(1)
    torch.testing.assert_close(q2, expected, atol=2e-15, rtol=2e-14)
    assert not math.isclose(q2[0].item(),
                            ((stage.residual[0] - guard @ stage.physics.operator).square().sum() /
                             stage.residual[0].square().sum()).item())


def test_sparse_action_matches_dense_forward_and_both_gradients():
    from scipy import sparse

    from scripts.amhf_p12.sparse_train import CSRAction

    stage, h = _problem()
    reference, reference_terms = r32_bundle(stage, h)
    reference_gradients = r32_derivative(stage, h)
    stage.matrix = sparse.csr_matrix(stage.matrix)
    stage.physics.operator = CSRAction(stage.matrix, "cpu")
    fine = h.requires_grad_()
    result, terms = r32_bundle(stage, fine)
    for expected, actual in zip(reference, result, strict=True):
        torch.testing.assert_close(actual, expected)
    for term, value, derivative, expected in zip(terms, reference_terms, r32_derivative(stage, fine),
                                                  reference_gradients, strict=True):
        automatic, = torch.autograd.grad(term.sum(), fine, retain_graph=True)
        torch.testing.assert_close(term, value)
        torch.testing.assert_close(automatic, expected)
        torch.testing.assert_close(derivative, expected)


@pytest.mark.parametrize("backend", ["dense", "csr"])
def test_nonsymmetric_operator_uses_its_transpose_on_each_gradient_face(backend):
    from scipy import sparse

    from scripts.amhf_p12.sparse_train import CSRAction

    # Synthetic skew large enough to expose a wrong VJP under the same
    # derivative tolerances. The symmetric part remains positive definite.
    stage, h = _problem(skew=2.**-18)
    a = stage.physics.operator
    assert not torch.equal(h @ a.T, h @ a)
    assert [choice.policy for choice in _choices(stage, h)] == ["free", "energy", "fallback"]
    if backend == "csr":
        stage.physics.operator = CSRAction(sparse.csr_matrix(stage.matrix), "cpu")
    _check_components(stage, h)

    zero = torch.zeros_like(h, requires_grad=True)
    orientation, guarded = component_values(stage, zero)
    rc = stage.seed.remaining
    norm = rc.norm(dim=1, keepdim=True)
    unit = rc / norm
    normalizer = -.5 * norm / stage.residual.square().sum(1, keepdim=True)
    expected = normalizer * (unit @ a + (unit @ a.T).norm(dim=1, keepdim=True) * unit)
    wrong = normalizer * (unit @ a.T + (unit @ a.T).norm(dim=1, keepdim=True) * unit)
    assert (expected - wrong).abs().max() > 1e-8
    for term, analytic, reference in zip((orientation, guarded), r32_derivative(stage, zero),
                                          (expected, torch.zeros_like(zero)), strict=True):
        automatic, = torch.autograd.grad(term.sum(), zero, retain_graph=True)
        torch.testing.assert_close(analytic, reference, atol=2e-15, rtol=2e-13)
        torch.testing.assert_close(automatic, reference, atol=2e-15, rtol=2e-13)
