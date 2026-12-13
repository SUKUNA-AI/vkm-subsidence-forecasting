"""Synthetic CPU witnesses for the fixed-target R3.2 amplitude correction."""

from dataclasses import replace
from decimal import Decimal as D, localcontext
import math
from types import SimpleNamespace

import pytest
import torch

from scripts.amhf_p12 import hp_r32_objective as obj
from vkm_world.representations.world0 import r32_ray


S0 = 0.8148148742128007
CONFIG = (S0, .13)


def _problem(matrix, r, h, *, anchor=None, start=None):
    a, r, h = [torch.tensor(v, dtype=torch.float64) for v in (matrix, r, h)]
    x = torch.zeros_like(r) if start is None else r.new_tensor(start)
    c = torch.zeros_like(r) if anchor is None else r.new_tensor(anchor)
    rc = r - ((x + c) - x) @ a.T
    stage = SimpleNamespace(physics=SimpleNamespace(operator=a), matrix=a.numpy(),
                            residual=r, start=x, load=x @ a.T + r,
                            seed=SimpleNamespace(remaining=rc, displacement=c))
    return stage, h.requires_grad_()


def _decimal(stage, h, row, alpha, s0):
    """Direct high-precision physical norms and transposed matrix product."""
    a = [list(map(D, v)) for v in stage.matrix.tolist()]
    r, rc, h = [list(map(D, v[row].tolist())) for v in (stage.residual, stage.seed.remaining, h)]

    def dot(u, v):
        return sum(x * y for x, y in zip(u, v, strict=True))

    y = [dot(line, h) for line in a]
    yn = dot(y, y).sqrt()
    rn = dot(rc, rc).sqrt()
    s = yn / rn
    t = D(alpha) * s
    w = dot(rc, rc) / dot(r, r)
    z = (1 + s / D(s0)).ln() - (1 + t / D(s0)).ln()
    root = (1 + z * z).sqrt()
    g = [w * z * dot(col, y) / (root * yn * (D(s0) * rn + yn)) for col in zip(*a, strict=True)]
    return dict(s=s, target=t, w=w, z=z, loss=w * (root - 1)), g


def _check(stage, h, choices, s0, precision=100):
    loss, diag = obj.amplitude_terms(stage, h, choices, s0)
    assert not diag["target"].requires_grad and not diag["w"].requires_grad
    explicit = obj.amplitude_derivative(stage, h, choices, s0)
    auto, = torch.autograd.grad(loss.sum(), h)
    with localcontext() as ctx:
        ctx.prec = precision
        for i, decision in enumerate(choices):
            assert diag["mask"][i]
            expected, g = _decimal(stage, h, i, decision.alpha, s0)
            for k, value in expected.items():
                actual = loss if k == "loss" else diag[k]
                assert actual[i].item() == pytest.approx(float(value), rel=5e-13, abs=5e-324)
            for grad in (explicit, auto):
                torch.testing.assert_close(grad[i], h.new_tensor(list(map(float, g))), rtol=8e-13, atol=5e-324)
    return loss, diag, explicit


@pytest.mark.parametrize("backend", ["dense", "csr"])
def test_single_selection_skew_weighted_vjp_and_legacy_guard(monkeypatch, backend):
    stage, h = _problem([[1, .375], [.25, 4]], [[1.375, 2.0625]] * 3,
                        [[1., .125], [-.9, 1.], [-1., -.125]], anchor=[[.25, .25]] * 3)
    if backend == "csr":
        from scipy.sparse import csr_matrix

        from scripts.amhf_p12.sparse_train import CSRAction

        stage.physics.operator = CSRAction(csr_matrix(stage.matrix), "cpu")
    legacy, old = obj.r32_bundle(stage, h)
    legacy_grad = obj.r32_derivative(stage, h)
    seen = []
    select = r32_ray.select_ray

    def track(*args):
        seen.append(select(*args))
        return seen[-1]

    monkeypatch.setattr(r32_ray, "select_ray", track)
    choices = []
    result, terms = obj.r32_bundle(stage, h, decisions=choices, amplitude=CONFIG)
    assert [c.policy for c in choices] == ["free", "energy", "fallback"]
    assert all(x is y for x, y in zip(choices, seen, strict=True))
    explicit = obj.r32_derivative(stage, h, decisions=tuple(choices), amplitude=CONFIG)
    amp, diag, grad = _check(stage, h, choices, S0)
    assert len(seen) == len(h) and (0. < diag["w"]).all() and (diag["w"] < .5).all()
    torch.testing.assert_close((result[1:], terms[:2], explicit[:2]), (legacy[1:], old, legacy_grad),
                               rtol=0., atol=0.)
    torch.testing.assert_close(terms[2], amp)
    torch.testing.assert_close(explicit[2], grad)
    torch.testing.assert_close(result[0], legacy[0] + CONFIG[1] * amp)
    for value, reference in zip(terms, explicit, strict=True):
        auto, = torch.autograd.grad(value.sum(), h, retain_graph=True)
        torch.testing.assert_close(auto, reference, rtol=1e-12, atol=1e-15)
    total, = torch.autograd.grad(result[0].mean(), h)
    expected = (.5 * (legacy_grad[0] + legacy_grad[1]) + CONFIG[1] * grad) / len(h)
    torch.testing.assert_close(total, expected, rtol=1e-12, atol=1e-15)


def test_positive_rescaling_and_nonradial_frozen_target_difference():
    stage, h = _problem([[1., .375], [.25, 4.]], [[1.25, 1.0625]] * 3,
                        [[k, k / 8] for k in (.125, 1., 8.)], anchor=[[.25, 0.]] * 3)
    decisions = []
    _, terms = obj.r32_bundle(stage, h, decisions=decisions, amplitude=(S0, .7))
    loss, diag, grad = _check(stage, h, decisions, S0)
    torch.testing.assert_close(diag["target"], diag["target"][0].expand(3))
    assert loss[1] < loss[0] and loss[1] < loss[2]
    radial = (grad * h).sum(1)
    assert radial[0] < 0. < radial[2]
    for term in terms[:2]:
        torch.testing.assert_close(term, term[0].expand(3))
    # Freeze t, not alpha. Re-selecting at perturbed h would move the label.
    def reference(v):
        y = v @ stage.physics.operator.T
        s = torch.linalg.vector_norm(y, dim=1) / math.sqrt(2.)
        z = torch.log1p(s / S0) - torch.log1p(diag["target"] / S0)
        w = 2. / (1.25**2 + 1.0625**2)
        return w * (torch.sqrt(1 + z.square()) - 1)

    tangent = torch.stack((-h[:, 1], h[:, 0]), 1)
    for step in (h, tangent):
        eps = 2.**-18
        fd = (reference(h + eps * step) - reference(h - eps * step)) / (2 * eps)
        assert abs(fd[2]) > .05
        torch.testing.assert_close((grad * step).sum(1), fd, atol=2e-10, rtol=2e-9)


@pytest.mark.parametrize("a,r,size,s0", [
    (1e-310, 1e-310, 1., S0), (1e307, .01, .01, S0), (1., 1., 1e308, S0),
    (1., 1., 1e-250, S0), (1., 1., 1e-300, 5e-324), (1., 1., 1., 5e-324),
    (1., 1., 1e308, 1e308),
])
def test_extreme_norms_and_positive_finite_s0(a, r, size, s0):
    stage, h = _problem([[a, 0], [0, a]], [[r, r]] * 2, [[size, size / 2], [-size, -size / 2]])
    choices = []
    _, terms = obj.r32_bundle(stage, h, decisions=choices, amplitude=(s0, .4))
    loss, _, grad = _check(stage, h, choices, s0, precision=650)
    torch.testing.assert_close(loss, terms[2], atol=0., rtol=0.)
    auto, = torch.autograd.grad(terms[2].sum(), h)
    torch.testing.assert_close(auto, grad, atol=5e-324, rtol=1e-12)


def test_rounded_energy_backoff_uses_actual_fraction_and_preserves_guard_gradient():
    stage, h = _problem([[.125, 0], [0, 1]], [[-15, -47]], [[50, -18]], start=[[2.**52, 0]])
    decisions = []
    _, terms = obj.r32_bundle(stage, h, decisions=decisions, amplitude=CONFIG)
    assert decisions[0].policy == "energy" and decisions[0].fraction == .5
    _check(stage, h, decisions, S0)
    guard, = torch.autograd.grad(terms[1].sum(), h)
    assert guard.abs().min() > 0.
    torch.testing.assert_close(guard, obj.r32_derivative(stage, h, decisions=decisions)[1])


def test_adjacent_alpha_does_not_cancel_pseudo_huber():
    stage, h = _problem([[1.]], [[math.nextafter(1., 2.)], [1.]], [[1.], [1.]])
    choices = obj._select(stage, h)
    loss, _, grad = _check(stage, h, choices, S0)
    assert 0 < loss[0] < 1e-30 and grad[0] < 0
    assert loss[1] == grad[1] == 0


def test_cold_start_solved_anchor_and_unresolved_image_are_distinct():
    stage, h = _problem([[1., 0.], [0., 1.]], [[1., 1.]] * 2,
                        [[0., 0.], [2., 1.]], anchor=[[0., 0.], [1., 1.]])
    choices = []
    _, terms = obj.r32_bundle(stage, h, amplitude=CONFIG, decisions=choices)
    explicit = obj.r32_derivative(stage, h, amplitude=CONFIG, decisions=choices)
    _, diag = obj.amplitude_terms(stage, h, choices, S0)
    assert diag["solved"].tolist() == [False, True] and diag["mask"].all()
    assert diag["w"][0].item() == pytest.approx(1., abs=3e-16)
    assert diag["w"][1] == 0. and not diag["target"].any()
    assert not terms[2].any() and not explicit[2].any() and explicit[0][0].abs().min() > 0
    assert not torch.autograd.grad(terms[2].sum(), h)[0].any()
    stage.physics.operator.zero_()
    with pytest.raises(FloatingPointError, match="image"):
        obj.r32_bundle(stage, h, amplitude=CONFIG)


@pytest.mark.parametrize("r,c,x,h,reason,teach", [
    ([-2., 1.], [0., 0.], [0., 0.], [1., 1.], "FREE_ENERGY_REJECTED", True),
    ([-1., 1.], [0., 0.], [0., 0.], [1., 1.], "FREE_ENERGY_REJECTED", False),
    ([-4., 1.], [0., 0.], [0., 0.], [1., 1.], "NONPOSITIVE_RESIDUAL_SLOPE", True),
    ([1., 0.], [0., 0.], [0., 2.**53], [1., 0.], "GAIN_BELOW_ROUNDOFF", False),
    ([1., 0.], [0., 0.], [2.**53, 0.], [1., 0.], "UNCHANGED_SEED", False),
    ([1e-5, 1.], [0., 0.], [0., 0.], [1., 0.], "NO_RESOLVED_RESIDUAL_GAIN", False),
])
def test_rejections_keep_all_rows_in_denominator(r, c, x, h, reason, teach):
    stage, h = _problem([[1., 0.], [0., 4.]], [r, [1., 1.]], [h, [1., 1.]],
                        anchor=[c, [0., 0.]], start=[x, [0., 0.]])
    decisions = []
    _, terms = obj.r32_bundle(stage, h, decisions=decisions, amplitude=CONFIG)
    assert decisions[0].reason == reason
    loss, diag = obj.amplitude_terms(stage, h, decisions, S0)
    assert diag["mask"].tolist() == [teach, True] and diag["target"][0] == 0.
    assert bool(loss[0] > 0.) == teach and loss[1] > 0.
    auto, = torch.autograd.grad(terms[2].mean(), h)
    explicit = obj.amplitude_derivative(stage, h, decisions, S0)
    torch.testing.assert_close(auto, explicit / 2)
    assert bool(auto[0].any()) == teach and auto[1].any()


def test_exhaustion_and_skew_ambiguity_have_no_amplitude_label():
    problems = [
        (_problem([[1., 0., 0.], [0., 10., 0.], [0., 0., 1.]], [[-.9, 1., 1e8]],
                  [[1., 1., 0.]], anchor=[[0., 0., 1e8]]), "ENERGY_SEARCH_EXHAUSTED"),
        # rc.h = -.1 but (r-S c).h = +.15 with S the symmetric part of A.
        (_problem([[1., .5], [0., 4.]], [[-.6, 5.]], [[1., 1.]], anchor=[[0., 1.]]),
         "FREE_ENERGY_REJECTED"),
    ]
    for (stage, h), reason in problems:
        choices = obj._select(stage, h)
        assert choices[0].reason == reason
        loss, diag = obj.amplitude_terms(stage, h, choices, S0)
        assert not diag["mask"].any() and not loss.any()
        assert not torch.autograd.grad(loss.sum(), h)[0].any()
        assert not obj.amplitude_derivative(stage, h, choices, S0).any()


@pytest.mark.parametrize("bad", [0., -1., math.inf, math.nan, True, 1])
def test_invalid_config_never_exports_decisions(bad):
    stage, h = _problem([[1.]], [[1.]], [[.25]])
    decisions = []
    for config in [(bad, .1), (S0, bad), [S0, .1], (S0,)]:
        with pytest.raises(ValueError):
            obj.r32_bundle(stage, h, decisions=decisions, amplitude=config)
        with pytest.raises(ValueError):
            obj.r32_derivative(stage, h, amplitude=config)
    assert not decisions


def test_no_silent_masking_of_invalid_decisions_or_inputs():
    stage, h = _problem([[1.]], [[1.]], [[.25]])
    choice, = obj._select(stage, h)
    for invalid in [[], [replace(choice, reason="UNKNOWN")], [replace(choice, alpha=math.nan)],
                    [replace(choice, reason="UNRESOLVED_ARITHMETIC")]]:
        with pytest.raises((ArithmeticError, ValueError)):
            obj.r32_derivative(stage, h, decisions=invalid, amplitude=CONFIG)
        with pytest.raises((ArithmeticError, ValueError)):
            obj.amplitude_terms(stage, h, invalid, S0)
    with pytest.raises(FloatingPointError):
        obj.amplitude_terms(stage, h * math.nan, [choice], S0)
    with pytest.raises(ArithmeticError, match="UNRESOLVED"):
        obj.r32_bundle(stage, h * 1e-320, amplitude=CONFIG)


def test_nonzero_rc_with_unrepresentable_weight_is_not_a_solved_anchor():
    stage, h = _problem([[1., 0.], [0., 1.]], [[1e-200, 1.]], [[-1e-200, 0.]], anchor=[[0., 1.]])
    decisions = []
    with pytest.raises(FloatingPointError, match="weight"):
        obj.r32_bundle(stage, h, decisions=decisions, amplitude=CONFIG)
    assert not decisions


@pytest.mark.parametrize("a,rc,h", [
    (2.**-850, 2.**-42, 2.**-192),   # w * share underflows before division by size
    (1., 2.**-450, -2.**-650),       # w * z underflows, even in the explicit gradient
    (2.**800, 2.**-50, -2.**-1050),  # dividing by the force peak first loses the VJP
])
def test_representable_gradient_after_extreme_intermediate_scaling(a, rc, h):
    stage, fine = _problem([[a, 0.], [0., 1.]], [[rc, 1.]], [[h, 0.]], anchor=[[0., 1.]])
    decisions = []
    config = (S0, 1.)
    result, terms = obj.r32_bundle(stage, fine, decisions=decisions, amplitude=config)
    if h > 0.:
        assert decisions[0].reason == "IMPROVED" and decisions[0].alpha == 2.**1000
    else:
        assert decisions[0].reason == "NONPOSITIVE_RESIDUAL_SLOPE"
    loss, diag, gradient = _check(stage, fine, decisions, S0, precision=650)
    assert gradient[0, 0] < 0. and gradient[0, 1] == 0.
    if h > 0.:
        assert diag["s"].item() == 2.**-1000 and diag["w"].item() == 2.**-84
        total, = torch.autograd.grad(result[0].sum(), fine, retain_graph=True)
        torch.testing.assert_close(total, gradient, rtol=1e-14, atol=0.)
    torch.testing.assert_close(terms[2], loss, rtol=0., atol=0.)
    auto, = torch.autograd.grad(terms[2].sum(), fine)
    explicit = obj.r32_derivative(stage, fine, decisions=decisions, amplitude=config)[2]
    for candidate in (auto, explicit):
        torch.testing.assert_close(candidate, gradient, rtol=8e-13, atol=0.)


def test_lossy_work_normalization_masks_only_ambiguous_label():
    stage, h = _problem([[1., 0., 0.], [0., 4., 0.], [0., 0., 1.]], [[-2., 1., 0.]] * 2,
                        [[1., 1., 2.**-1074], [1., 1., 0.]])
    decisions = []
    legacy, old = obj.r32_bundle(stage, h)
    result, terms = obj.r32_bundle(stage, h, decisions=decisions, amplitude=CONFIG)
    assert [c.reason for c in decisions] == ["FREE_ENERGY_REJECTED"] * 2
    torch.testing.assert_close((result[1:], terms[:2]), (legacy[1:], old), atol=0., rtol=0.)
    loss, diag = obj.amplitude_terms(stage, h, decisions, S0)
    assert diag["mask"].tolist() == [False, True] and loss[0] == 0. < loss[1]
    auto, = torch.autograd.grad(terms[2].sum(), h)
    explicit = obj.r32_derivative(stage, h, decisions=decisions, amplitude=CONFIG)[2]
    assert not auto[0].any() and auto[1].any()
    torch.testing.assert_close(auto, explicit)
    for reason in r32_ray.FATAL_RAY_REASONS:
        broken = [replace(decisions[0], reason=reason), decisions[1]]
        with pytest.raises(ArithmeticError, match=reason):
            obj.amplitude_terms(stage, h, broken, S0)


@pytest.mark.parametrize("ae,be,de,re", [
    (-900, 600, 0, -160), (-901, 600, 0, -160), (-920, 600, 0, -160),
    (-740, 1000, -334, 0), (-739, 1000, -334, 0), (-688, 1000, -334, 0),
])
@pytest.mark.parametrize("sparse_host", [False, True])
def test_extreme_transpose_and_subnormal_slope(ae, be, de, re, sparse_host):
    from scipy.sparse import csr_matrix

    a, b, d, r = (2.**e for e in (ae, be, de, re))
    stage, h = _problem([[a, a, a, a], [a, b, 0, 0], [a, 0, b, 0], [a, 0, 0, b]],
                        [[r] * 4], [[-d, 0., 0., 0.]])
    if sparse_host:
        stage.matrix = csr_matrix(stage.matrix)
    config = (S0, 1.)
    choices = []
    result, terms = obj.r32_bundle(stage, h, decisions=choices, amplitude=config)
    assert choices[0].reason == "NONPOSITIVE_RESIDUAL_SLOPE"
    loss, diag = obj.amplitude_terms(stage, h, choices, S0)
    # Independent closed form for this SPD family, including the coordinates
    # orthogonal to h. The small slope must survive multiplication by b.
    with localcontext() as ctx:
        ctx.prec = 420
        s = D(2)**(ae + de - re)
        z = (1 + s / D(S0)).ln()
        common = -z / (4 * (1 + z*z).sqrt() * (D(a)*D(d) + D(S0)*D(r)))
        other = float(common * (D(a) + D(b)))
        reference = h.new_tensor([[float(common * 4 * D(a)), other, other, other]])
    assert diag["mask"].item() and diag["z"].item() == pytest.approx(float(z), rel=1e-14, abs=0.)
    assert other != 0. and math.isfinite(other)
    for candidate in (torch.autograd.grad(loss.sum(), h)[0],
                      torch.autograd.grad(terms[2].sum(), h, retain_graph=True)[0],
                      obj.amplitude_derivative(stage, h, choices, S0),
                      obj.r32_derivative(stage, h, decisions=choices, amplitude=config)[2]):
        torch.testing.assert_close(candidate, reference, rtol=2e-14, atol=5e-324)
    if de == 0:
        total, = torch.autograd.grad(result[0].sum(), h)
        torch.testing.assert_close(total[0, 1:], reference[0, 1:] - .125, rtol=2e-14, atol=0.)


def test_extreme_mixed_batch_uses_full_skew_transpose():
    stage, h = _problem([[1., .375], [.25, 4.]], [[1., 1.]] * 3,
                        [[k, k / 8] for k in (-2.**-300, 1., 2.**300)])
    choices = obj._select(stage, h)
    _check(stage, h, choices, S0, precision=250)


def test_unrepresentable_extreme_gradient_is_fatal():
    stage, h = _problem([[1.]], [[1.]], [[-1e-310]])
    choices = obj._select(stage, h)
    assert choices[0].reason == "NONPOSITIVE_RESIDUAL_SLOPE"
    with pytest.raises(FloatingPointError, match="gradient"):
        obj.amplitude_terms(stage, h, choices, 5e-324)
