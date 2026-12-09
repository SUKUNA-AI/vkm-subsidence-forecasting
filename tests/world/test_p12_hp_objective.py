import pytest

torch = pytest.importorskip("torch")

from scripts.amhf_p12.hp_objective import (
    HPObjectiveConfig,
    RelativeMetric,
    hp_objective,
    pseudo_huber,
    raw_growth,
    relative_energy,
    relative_norm,
    relative_squared,
)


def fp64(values, *, requires_grad=False):
    return torch.tensor(values, dtype=torch.float64, requires_grad=requires_grad)


@pytest.mark.parametrize("scale", [1e-200, 1., 1e200])
def test_stable_squared_ratio_and_gradient_under_rescaling(scale):
    reference = fp64([[scale, scale]], requires_grad=True)
    error = fp64([[2 * scale, 2 * scale]], requires_grad=True)
    ratio2 = relative_squared(error, reference)
    torch.testing.assert_close(ratio2, fp64([4.]))
    ratio2.sum().backward()
    torch.testing.assert_close(error.grad * scale, fp64([[2., 2.]]))
    assert reference.grad is None


def test_norm_ratio_handles_overflow_and_underflow_of_intermediate_scale_ratio():
    # Norms rescue both cases although the individual scale ratio would
    # overflow or round to zero before being combined with the shape ratio.
    error = fp64([[1.7e308, 0., 0., 0.], [1.5e-323, 1.5e-323, 1.5e-323, 1.5e-323]], requires_grad=True)
    reference = fp64([[.75, .75, .75, .75], [8., 0., 0., 0.]])
    got = relative_norm(error, reference).ratio
    assert got.tolist() == pytest.approx([1.7e308 / 1.5, 5e-324], rel=2e-15, abs=0.)
    got.sum().backward()
    torch.testing.assert_close(error.grad, fp64([[2. / 3., 0., 0., 0.], [.0625] * 4]))


def test_relative_norm_first_derivative_matches_finite_differences():
    reference = fp64([[1., 5.], [3., 4.]])
    error = fp64([[1., 2.], [4., 1.]], requires_grad=True)
    assert torch.autograd.gradcheck(lambda e: relative_norm(e, reference).ratio, (error,))


def test_invalid_references_error_and_only_explicitly_disabled_rows_are_zero():
    error = fp64([[1., 2.], [float("nan"), 0.]], requires_grad=True)
    reference = fp64([[1., 0.], [0., 0.]])
    with pytest.raises(FloatingPointError, match="nonfinite|zero"):
        relative_squared(error, reference)
    mask = torch.tensor([True, False])
    metric = relative_norm(error, reference, eligible=mask)
    torch.testing.assert_close(metric.squared(), fp64([5., 0.]))
    assert torch.equal(metric.eligible, mask)
    metric.ratio.sum().backward()
    assert torch.isfinite(error.grad).all()
    torch.testing.assert_close(error.grad[1], fp64([0., 0.]))
    with pytest.raises(ValueError, match="bool vector"):
        relative_squared(error, reference, eligible=fp64([1., 0.]))


def test_exact_zero_error_and_growth_threshold_have_finite_gradients():
    error = fp64([[0., 0.]], requires_grad=True)
    metric = relative_norm(error, fp64([[1., 0.]]))
    (pseudo_huber(metric.ratio) + raw_growth(metric.ratio)).sum().backward()
    torch.testing.assert_close(error.grad, fp64([[0., 0.]]))
    ratios = fp64([.5, 1., 2.], requires_grad=True)
    growth = raw_growth(ratios)
    torch.testing.assert_close(growth, fp64([0., 0., 2 * (2**.5 - 1)]))
    growth.sum().backward()
    torch.testing.assert_close(ratios.grad, fp64([0., 0., 2**.5]))


def test_pseudo_huber_values_and_first_derivatives_on_widely_separated_inputs():
    ratios = fp64([0., 1e-10, 1., 1e6, 1e200], requires_grad=True)
    loss = pseudo_huber(ratios)
    torch.testing.assert_close(
        loss, fp64([0., 1e-20, 2 * (2**.5 - 1), 1999998.000001, 2e200]), rtol=2e-15, atol=0.,
    )
    loss.sum().backward()
    torch.testing.assert_close(
        ratios.grad, fp64([0., 2e-10, 2**.5, 2 / (1. + 1e-12)**.5, 2.]), rtol=2e-15, atol=0.,
    )
    assert torch.autograd.gradcheck(pseudo_huber, (fp64([.2, 1., 10.], requires_grad=True),))


@pytest.mark.parametrize("delta, ratio, expected, gradient", [
    (1e308, 1e-16, 1e-32, 2e-16),
    (5e-324, 1e300, 9.88131291682493e-24, 1e-323),
])
def test_pseudo_huber_handles_extreme_finite_delta_and_finite_penalty(delta, ratio, expected, gradient):
    ratio = fp64([ratio], requires_grad=True)
    value = pseudo_huber(ratio, delta=delta)
    torch.testing.assert_close(value, fp64([expected]), rtol=5e-15, atol=0.)
    value.sum().backward()
    torch.testing.assert_close(ratio.grad, fp64([gradient]), rtol=5e-15, atol=0.)


def test_energy_uses_ratio_of_spd_contractions_and_rejects_bad_signs():
    stiffness = fp64([1., 64.])
    error = fp64([[1., 1.]], requires_grad=True)
    target = fp64([[2., 1.]])
    eligible = torch.tensor([True])
    e_energy = (error.square() * stiffness).sum(1)
    t_energy = (target.square() * stiffness).sum(1)
    energy = relative_energy(e_energy, t_energy, eligible=eligible)
    torch.testing.assert_close(energy.squared(), fp64([65. / 68.]))
    assert not torch.allclose(energy.squared(), relative_squared(error, target))
    assert not torch.allclose(energy.squared(), relative_squared(error * stiffness, target * stiffness))
    with pytest.raises(FloatingPointError, match="valid signs"):
        relative_energy(fp64([-1.]), t_energy, eligible=eligible)
    with pytest.raises(FloatingPointError, match="valid signs"):
        relative_energy(e_energy, fp64([0.]), eligible=eligible)


def test_objective_reports_separate_parent_ratios_and_leaves_goal_weight_inactive():
    raw_error = fp64([[2.], [1.]], requires_grad=True)
    guarded_error = fp64([[1.], [0.]], requires_grad=True)
    stage = fp64([[1.], [1.]])
    parent = fp64([[10.], [10.]])
    weighted = relative_norm(guarded_error, stage)
    energy = relative_energy(guarded_error.flatten().square(), fp64([1., 1.]),
                             eligible=torch.tensor([True, True]))
    motion = relative_norm(raw_error, stage)
    result = hp_objective(raw_error, guarded_error, stage, parent, weighted=weighted,
                          energy=energy, motion=motion, goal=None)
    torch.testing.assert_close(result.raw_stage.squared(), fp64([4., 1.]))
    torch.testing.assert_close(result.raw_parent.squared(), fp64([.04, .01]))
    torch.testing.assert_close(result.guarded_stage.squared(), fp64([1., 0.]))
    torch.testing.assert_close(result.guarded_parent.squared(), fp64([.01, 0.]))
    assert not result.raw_parent.ratio.requires_grad
    assert not result.enabled["goal"].any()
    torch.testing.assert_close(result.terms["goal"], fp64([0., 0.]))
    expected = (.30 * pseudo_huber(result.raw_stage.ratio).mean()
                + .50 * pseudo_huber(result.guarded_stage.ratio).mean()
                + .15 * raw_growth(result.raw_stage.ratio).mean())
    torch.testing.assert_close(result.loss, expected)
    result.loss.backward()
    assert torch.isfinite(raw_error.grad).all() and torch.isfinite(guarded_error.grad).all()


def test_partial_qualified_goal_is_mean_over_whole_batch_at_its_configured_weight():
    error = fp64([[0.], [0.]])
    reference = fp64([[1.], [1.]])
    goal = relative_norm(fp64([[1.], [99.]]), reference, eligible=torch.tensor([True, False]))
    config = HPObjectiveConfig(weighted=0., energy=0., motion=0.)
    result = hp_objective(error, error, reference, reference,
                          weighted=None, energy=None, motion=None, goal=goal, config=config)
    torch.testing.assert_close(result.loss, .05 * pseudo_huber(fp64([1.]))[0] / 2)


def test_missing_metrics_and_ineligible_row_promotion_fail_explicitly():
    error, reference = fp64([[1.]]), fp64([[1.]])
    with pytest.raises(ValueError, match="weighted weight"):
        hp_objective(error, error, reference, reference, weighted=None, energy=None, motion=None, goal=None)
    with pytest.raises(ValueError, match="excluded from supervised"):
        hp_objective(error, error, reference, reference, weighted=relative_norm(error, reference),
                     energy=None, motion=None, goal=None, eligible=torch.tensor([False]))
    with pytest.raises(ValueError, match="zero contribution"):
        RelativeMetric(fp64([1.]), torch.tensor([False]))
    with pytest.raises(ValueError, match="weights"):
        HPObjectiveConfig(raw=True)


def test_large_finite_batched_loss_does_not_overflow_before_averaging():
    raw_error = fp64([[5e307], [5e307]], requires_grad=True)
    guarded_error, reference = fp64([[0.], [0.]]), fp64([[1.], [1.]])
    config = HPObjectiveConfig(guarded=0., growth=0., weighted=0., energy=0., motion=0.)
    result = hp_objective(raw_error, guarded_error, reference, reference,
                          weighted=None, energy=None, motion=None, goal=None, config=config)
    torch.testing.assert_close(result.loss, fp64(2.5e307))
    result.loss.backward()
    torch.testing.assert_close(raw_error.grad, fp64([[.25], [.25]]))


def test_objective_refuses_to_report_success_for_an_all_masked_batch():
    error, reference = fp64([[0.]]), fp64([[0.]])
    config = HPObjectiveConfig(weighted=0., energy=0., motion=0.)
    with pytest.raises(ValueError, match="no eligible positively weighted term"):
        hp_objective(error, error, reference, reference, weighted=None, energy=None, motion=None,
                     goal=None, eligible=torch.tensor([False]), config=config)


def test_detached_nonnegative_guard_gradient_contract():
    stiffness = fp64([1., 4.])
    rhs = fp64([1., 1.])
    target = rhs / stiffness

    def errors(parameter, alpha=None):
        direction = torch.stack((parameter.new_tensor(1.), parameter))
        image = stiffness * direction
        scale = ((rhs @ image) / (image @ image)).clamp_min(0.) if alpha is None else alpha
        error = scale * direction - target
        residual = (stiffness * error).square().sum()
        energy = (stiffness * error.square()).sum()
        return torch.stack((residual, energy)), scale

    parameter = fp64(.125, requires_grad=True)
    alpha = errors(parameter)[1].detach()
    fixed = errors(parameter, alpha)[0]
    analytic = torch.stack(tuple(torch.autograd.grad(term, parameter, retain_graph=True)[0] for term in fixed))
    increment = 1e-6
    numerical_fixed = (errors(parameter + increment, alpha)[0] - errors(parameter - increment, alpha)[0]) / (2 * increment)
    numerical_reselected = (errors(parameter + increment)[0] - errors(parameter - increment)[0]) / (2 * increment)
    torch.testing.assert_close(analytic, numerical_fixed, atol=1e-9, rtol=0.)
    torch.testing.assert_close(analytic[0], numerical_reselected[0], atol=1e-9, rtol=0.)
    assert abs(float((analytic[1] - numerical_reselected[1]).detach())) > .1
