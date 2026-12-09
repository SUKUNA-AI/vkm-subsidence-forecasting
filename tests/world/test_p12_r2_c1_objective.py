import math

import pytest

torch = pytest.importorskip("torch")

from scripts.amhf_p12.hp_objective import (
    C1_REVISION,
    RelativeMetric,
    c1_objective,
    c1_weights,
    relative_energy,
    relative_norm,
)


def fp64(values, *, requires_grad=False):
    return torch.tensor(values, dtype=torch.float64, requires_grad=requires_grad)


def metric(values, mask=None):
    if mask is None:
        mask = [True] * len(values)
    return RelativeMetric(fp64(values), torch.tensor(mask))


def phi(squared_ratio):
    return 2. * squared_ratio / (math.sqrt(1. + squared_ratio) + 1.)


def test_c1_hand_calculated_terms_and_both_residual_normalization_gradients():
    raw = fp64([[3., 4.], [1., 0.]], requires_grad=True)
    guarded = fp64([[0., 2.], [0., 0.]], requires_grad=True)
    stage = fp64([[0., 2.], [1., 0.]])
    parent = fp64([[8., 0.], [2., 0.]])
    obj = c1_objective(
        raw, guarded, stage, parent, weighted_raw=metric([2., 1.]), weighted_guarded=metric([.5, 0.]),
        guarded_energy=metric([.25, 0.]), guarded_motion=metric([.75, 0.]),
        guarded_goal=metric([.5, 0.], [True, False]),
    )
    expected = dict(
        raw=[(phi(2.5**2) + phi(.625**2)) / 2., (phi(1.) + phi(.25)) / 2.],
        guarded=[(phi(1.) + phi(.0625)) / 2., 0.],
        growth=[phi(1.5**2), 0.],
        weighted=[(phi(4.) + phi(.25)) / 2., phi(1.) / 2.],
        energy=[phi(.25**2), 0.],
        motion=[phi(.75**2), 0.],
        goal=[phi(.25), 0.],
    )
    weights = c1_weights()
    assert obj.revision == C1_REVISION
    for name, rows in expected.items():
        torch.testing.assert_close(obj.terms[name], fp64(rows))
    expected_loss = sum(weights[name] * math.fsum(rows) / 2. for name, rows in expected.items())
    torch.testing.assert_close(obj.loss, fp64(expected_loss))
    torch.testing.assert_close(obj.raw_absolute, fp64([5., 1.]))
    torch.testing.assert_close(obj.guarded_absolute, fp64([2., 0.]))
    assert not obj.raw_absolute.requires_grad and not obj.guarded_absolute.requires_grad
    assert obj.raw_parent.ratio.requires_grad and obj.guarded_parent.ratio.requires_grad
    grad, = torch.autograd.grad(obj.terms["raw"][0], raw)
    stage_part = 2.5 / (2. * math.hypot(1., 2.5))
    parent_part = .625 / (8. * math.hypot(1., .625))
    torch.testing.assert_close(grad, fp64([[(stage_part + parent_part) * .6,
                                          (stage_part + parent_part) * .8], [0., 0.]]))


@pytest.mark.parametrize("scale", [1e-200, 1., 1e200])
def test_c1_stable_ratios_on_widely_scaled_original_operator_rows(scale):
    raw = fp64([[2 * scale, 2 * scale]], requires_grad=True)
    guarded = fp64([[scale, scale]], requires_grad=True)
    stage = fp64([[scale, scale]])
    parent = fp64([[4 * scale, 4 * scale]])
    obj = c1_objective(raw, guarded, stage, parent, weighted_raw=metric([2.]), weighted_guarded=metric([1.]),
                       guarded_energy=metric([.25]), guarded_motion=metric([.25]), guarded_goal=None)
    torch.testing.assert_close(obj.raw_stage.squared(), fp64([4.]))
    torch.testing.assert_close(obj.raw_parent.squared(), fp64([.25]))
    torch.testing.assert_close(obj.raw_absolute / scale, fp64([2 * math.sqrt(2.)]))
    assert torch.equal(obj.terms["goal"], fp64([0.]))
    assert not bool(obj.enabled["goal"].any())
    obj.loss.backward()
    assert bool(torch.isfinite(raw.grad).all()) and bool(torch.isfinite(guarded.grad).all())


def test_c1_near_zero_s_has_the_correct_objective_and_finite_derivative():
    residual = fp64([[1e-10]], requires_grad=True)
    zero = fp64([[0.]])
    rhs = fp64([[1.]])
    obj = c1_objective(residual, zero, rhs, rhs, weighted_raw=metric([0.]), weighted_guarded=metric([0.]),
                       guarded_energy=metric([0.]), guarded_motion=metric([0.]), guarded_goal=None)
    torch.testing.assert_close(obj.loss, fp64(.25e-20), rtol=2e-15, atol=0.)
    obj.loss.backward()
    torch.testing.assert_close(residual.grad, fp64([[.5e-10]]), rtol=2e-15, atol=0.)


@pytest.mark.parametrize("error, expected", [(math.sqrt(5e-324), 5e-324), (5e307, 1e308)])
def test_c1_pair_average_preserves_representable_extreme_penalties(error, expected):
    residual, zero, rhs = fp64([[error]]), fp64([[0.]]), fp64([[1.]])
    zeros = dict(weighted_raw=metric([0.]), weighted_guarded=metric([0.]),
                 guarded_energy=metric([0.]), guarded_motion=metric([0.]), guarded_goal=None)
    obj = c1_objective(residual, zero, rhs, rhs, **zeros)
    torch.testing.assert_close(obj.terms["raw"][0], fp64(expected), rtol=1e-15, atol=0.)


def test_c1_requires_explicit_masks_for_missing_denominators_or_auxiliary_support():
    raw = fp64([[1., 0.], [float("nan"), 0.]], requires_grad=True)
    guarded = fp64([[0., 1.], [float("nan"), 0.]], requires_grad=True)
    stage = fp64([[1., 0.], [0., 0.]])
    parent = fp64([[2., 0.], [0., 0.]])
    masks = torch.tensor([True, False])
    common = dict(weighted_raw=metric([1., 0.], [True, False]), weighted_guarded=metric([1., 0.], [True, False]),
                  guarded_energy=metric([1., 0.], [True, False]), guarded_motion=metric([1., 0.], [True, False]),
                  guarded_goal=None)
    with pytest.raises(FloatingPointError, match="nonfinite|zero"):
        c1_objective(raw, guarded, stage, parent, **common)
    with pytest.raises(FloatingPointError, match="nonfinite|zero"):
        c1_objective(raw, guarded, stage, torch.zeros_like(parent), eligible=masks, **common)
    obj = c1_objective(raw, guarded, stage, parent, eligible=masks, **common)
    torch.testing.assert_close(obj.raw_absolute, fp64([1., 0.]))
    obj.loss.backward()
    torch.testing.assert_close(raw.grad[1], fp64([0., 0.]))
    torch.testing.assert_close(guarded.grad[1], fp64([0., 0.]))
    with pytest.raises(ValueError, match="share eligibility"):
        wrong_weighted = dict(common, weighted_guarded=metric([0., 0.], [False, False]))
        c1_objective(raw, guarded, stage, parent, eligible=masks, **wrong_weighted)
    with pytest.raises(ValueError, match="excluded from supervised"):
        wrong_goal = dict(common, guarded_goal=metric([0., 1.], [False, True]))
        c1_objective(raw, guarded, stage, parent, eligible=masks, **wrong_goal)
    with pytest.raises(ValueError, match="Guarded energy requires"):
        c1_objective(raw, guarded, stage, parent, eligible=masks, **dict(common, guarded_energy=None))


def test_c1_one_action_uses_the_fixed_detached_nnls_surrogate():
    diagonal = fp64([[1., 4., .5]])
    inverse_root = diagonal.rsqrt()
    rhs = fp64([[1., 1., 1.]])
    parent = fp64([[2., 3., 6.]])
    teacher = rhs / diagonal
    goal = fp64([[.2, 1., .05]])
    eligible = torch.tensor([True])

    def example(theta, coefficients=None):
        fixed_one, fixed_zero = theta.new_ones(()), theta.new_zeros(())
        fine = torch.stack((fixed_one, theta, fixed_zero)).reshape(1, 3)
        coarse = fp64([[0., 0., 1.3]])
        if coefficients is None:
            images = torch.stack((diagonal * fine, diagonal * coarse))
            coefficients = ((images * rhs).sum(dim=(1, 2)) / images.square().sum(dim=(1, 2))).clamp_min(0.)
        alpha, beta = coefficients.detach().unbind()
        guarded = alpha * fine + beta * coarse
        raw_error = rhs - diagonal * (fine + coarse)
        guarded_error = rhs - diagonal * guarded
        displacement_error = teacher - guarded
        return c1_objective(
            raw_error, guarded_error, rhs, parent,
            weighted_raw=relative_norm(raw_error * inverse_root, rhs * inverse_root),
            weighted_guarded=relative_norm(guarded_error * inverse_root, rhs * inverse_root),
            guarded_energy=relative_energy((diagonal * displacement_error.square()).sum(dim=1),
                                           (diagonal * teacher.square()).sum(dim=1), eligible=eligible),
            guarded_motion=relative_norm(displacement_error, teacher),
            guarded_goal=relative_norm(displacement_error @ goal.T, teacher @ goal.T, eligible=eligible),
        ), coefficients.detach()

    theta = fp64(.125, requires_grad=True)
    result, coefficients = example(theta)
    assert bool((coefficients > 0.).all())
    step = 1e-6
    fixed_plus, _ = example(theta + step, coefficients)
    fixed_minus, _ = example(theta - step, coefficients)
    selected_plus, _ = example(theta + step)
    selected_minus, _ = example(theta - step)
    grad_loss, = torch.autograd.grad(result.loss, theta, retain_graph=True)
    grad_residual, = torch.autograd.grad(result.terms["guarded"][0], theta, retain_graph=True)
    grad_energy, = torch.autograd.grad(result.terms["energy"][0], theta)
    torch.testing.assert_close(grad_loss, (fixed_plus.loss - fixed_minus.loss) / (2 * step),
                               rtol=1e-7, atol=1e-10)
    torch.testing.assert_close(
        grad_residual, (selected_plus.terms["guarded"][0] - selected_minus.terms["guarded"][0]) / (2 * step),
        rtol=1e-7, atol=1e-10,
    )
    energy_reselected = (selected_plus.terms["energy"][0] - selected_minus.terms["energy"][0]) / (2 * step)
    assert abs(float((grad_energy - energy_reselected).detach())) > .04
