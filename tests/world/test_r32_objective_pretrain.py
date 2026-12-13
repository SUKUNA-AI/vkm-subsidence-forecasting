"""Synthetic CPU checks of the selected R3.2 face, independently of training."""

from dataclasses import replace
from decimal import Decimal as D, localcontext
from types import SimpleNamespace

import pytest
import torch

from scripts.amhf_p12 import hp_r32_objective as obj
from vkm_world.representations.world0 import r32_ray


def _stage(matrix, residual, *, start=None, anchor=None):
    a = torch.tensor(matrix, dtype=torch.float64)
    r = torch.tensor(residual, dtype=torch.float64)
    x = torch.zeros_like(r) if start is None else torch.tensor(start, dtype=r.dtype)
    dc = torch.zeros_like(r) if anchor is None else torch.tensor(anchor, dtype=r.dtype)
    return SimpleNamespace(matrix=a.numpy(), physics=SimpleNamespace(operator=a),
                           load=x @ a.T + r, start=x, residual=r,
                           seed=SimpleNamespace(displacement=dc, remaining=r - dc @ a.T))


def _dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def _fixed_face(stage, row, proposal, choice):
    # Decimal finite differences of physical formulas. Freeze the route,
    # backoff and additive state rounding error, but differentiate the cap.
    a = [[D(x) for x in line] for line in stage.matrix.tolist()]
    r, rc, h = ([D(x) for x in v.tolist()]
                for v in (stage.residual[row], stage.seed.remaining[row], proposal))
    actual = (stage.start[row] + torch.from_numpy(choice.guard)) - stage.start[row]
    base = [D(x) for x in actual.tolist()]

    def apply(z):
        return [_dot(line, z) for line in a]

    def step(z):
        if not choice.alpha:
            return [D(0)] * len(z)
        image = apply(z)
        test = z if choice.alpha_energy is not None and choice.alpha_energy < choice.alpha_r else image
        alpha = D(choice.fraction) * _dot(rc, test) / _dot(image, test)
        return [alpha * x for x in z]

    offset = [x - y for x, y in zip(base, step(h), strict=True)]

    def evaluate(z):
        def cosine(v):
            return _dot(rc, v) / (_dot(rc, rc) * _dot(v, v)).sqrt()

        orient = _dot(rc, rc) * (1 - (cosine(z) + cosine(apply(z))) / 2)
        force = apply([x + y for x, y in zip(offset, step(z), strict=True)])
        err = [x - y for x, y in zip(force, r, strict=True)]
        return orient / _dot(r, r), _dot(err, err) / _dot(r, r)

    eps = D("1e-25")
    # Directions h and (-h2,h1) span the row and isolate the radial null.
    for direction in (h, [-h[1], h[0]]):
        plus, minus = (evaluate([x + s * y for x, y in zip(h, direction, strict=True)])
                       for s in (eps, -eps))
        yield [float(x) for x in direction], [(x - y) / (2 * eps) for x, y in zip(plus, minus, strict=True)]


@pytest.mark.parametrize("rounded", [False, True])
def test_radial_and_tangential_derivatives_on_fixed_face(rounded):
    if rounded:
        stage = _stage([[.125, 0], [0, 1]], [[-15, -47]], start=[[2**52, 0]])
        h = [[50, -18]]
    else:
        # Positive definite symmetric part, deliberate skew to distinguish A.T from A.
        stage = _stage([[1, .375], [.25, 4]], [[1, 1]] * 3)
        h = [[1, .125], [-.9, 1], [-1, -.125]]
    fine = torch.tensor(h, dtype=torch.float64, requires_grad=True)
    decisions = []
    _, terms = obj.r32_bundle(stage, fine, decisions=decisions)
    assert [(c.policy, c.fraction) for c in decisions] == (
        [("energy", .5)] if rounded else [("free", 1.), ("energy", 1.), ("fallback", 0.)])
    explicit = obj.r32_derivative(stage, fine)
    automatic = [torch.autograd.grad(t.sum(), fine, retain_graph=True)[0] for t in terms]
    with localcontext() as ctx:
        ctx.prec = 90
        for i, decision in enumerate(decisions):
            for direction, slopes in _fixed_face(stage, i, fine[i], decision):
                if direction == h[i]:
                    assert all(abs(s) < D("1e-48") for s in slopes)
                elif decision.policy == "energy":
                    assert abs(slopes[1]) > D("0.01")
                for gradients in (explicit, automatic):
                    for g, ref in zip(gradients, slopes, strict=True):
                        assert _dot(g[i].tolist(), direction) == pytest.approx(float(ref), abs=3e-14, rel=2e-13)


def test_decisions_extend_by_identity_without_reselection(monkeypatch):
    stage = _stage([[1, 0], [0, 4]], [[1, 1]] * 3)
    h = torch.tensor([[1., .25], [-.9, 1.], [0., 0.]], dtype=torch.float64)
    default = obj.r32_bundle(stage, h)
    observed = []
    live = r32_ray.select_ray

    def track(*args):
        observed.append(live(*args))
        return observed[-1]

    monkeypatch.setattr(r32_ray, "select_ray", track)
    marker = object()
    decisions = [marker]
    result = obj.r32_bundle(stage, h, decisions=decisions)
    assert len(observed) == len(h) and decisions[0] is marker
    assert all(x is y and isinstance(x, r32_ray.RaySelection)
               for x, y in zip(decisions[1:], observed, strict=True))
    torch.testing.assert_close(result, default, rtol=0, atol=0)
    with pytest.raises(TypeError):
        obj.r32_bundle(stage, h, decisions)
    with pytest.raises(TypeError):
        obj.r32_bundle(stage, h, decisions=())


@pytest.mark.parametrize("reason", sorted(r32_ray.FATAL_RAY_REASONS))
@pytest.mark.parametrize("evaluate", [obj.r32_bundle, obj.r32_derivative])
def test_fatal_row_stops_before_consuming_guard_or_exporting_partial_batch(monkeypatch, reason, evaluate):
    stage = _stage([[1, 0], [0, 1]], [[1, 1]] * 3)
    h = torch.tensor([[1., 1.], [0., 0.], [1., 1.]], dtype=torch.float64)
    live = r32_ray.select_ray
    calls = []

    def fatal_second(*args):
        choice = live(*args)
        calls.append(choice)
        return replace(choice, reason=reason) if len(calls) == 2 else choice

    monkeypatch.setattr(r32_ray, "select_ray", fatal_second)
    decisions = []
    kwargs = {"decisions": decisions} if evaluate is obj.r32_bundle else {}
    with pytest.raises(ArithmeticError, match=f"row 1: {reason}"):
        evaluate(stage, h, **kwargs)
    assert len(calls) == 2 and not decisions


def test_free_face_boundaries_do_not_differentiate_the_switch():
    # A=diag(1,4), h=(1,1), rc=(t,1). alpha_r=(t+4)/17, w/k=(t+1)/5.
    # At t=-14/29 the ideal free step ties the anchor in energy.
    edge = -14 / 29
    ts = [-4 - 1e-8, -4., -4 + 1e-8, -1., edge - 1e-8, edge, edge + 1e-8]
    stage = _stage([[1, 0], [0, 4]], [[t, 1] for t in ts])
    h = torch.ones_like(stage.residual, requires_grad=True)
    choices = []
    _, (_, q2) = obj.r32_bundle(stage, h, decisions=choices)
    assert [c.reason for c in choices[:4]] == ["NONPOSITIVE_RESIDUAL_SLOPE"] * 2 + ["FREE_ENERGY_REJECTED"] * 2
    assert [c.policy for c in choices[4:]] == ["energy", "energy", "free"]
    grad, = torch.autograd.grad(q2.sum(), h)
    assert not grad[:4].any() and grad[4:].abs().amin() > 0
    torch.testing.assert_close(grad, obj.r32_derivative(stage, h)[1], rtol=1e-13, atol=1e-15)

    # Straddle the existing relative gain veto without changing its threshold.
    stage = _stage([[1, 0], [0, 1]], [[1.414e-4, 1], [1.415e-4, 1]])
    h = torch.tensor([[1., 0.]] * 2, dtype=torch.float64, requires_grad=True)
    choices = []
    _, (_, q2) = obj.r32_bundle(stage, h, decisions=choices)
    assert all(c.free_energy_ok for c in choices)
    assert [c.policy for c in choices] == ["fallback", "free"]
    grad, = torch.autograd.grad(q2.sum(), h)
    assert not grad[0].any() and grad[1, 1] != 0


@pytest.mark.parametrize("a,r,size", [(1e-310, 1e-310, 1.), (1e307, .01, .01), (1., 1., 1e308)])
def test_extreme_units_preserve_resolved_free_face(a, r, size):
    stage = _stage([[a, 0], [0, a]], [[r, r]])
    h = torch.tensor([[size, .5 * size]], dtype=torch.float64, requires_grad=True)
    decisions = []
    _, terms = obj.r32_bundle(stage, h, decisions=decisions)
    assert decisions[0].policy == "free"
    assert terms[0].item() == pytest.approx(1 - 3 / 10**.5, abs=1e-13)
    assert terms[1].item() == pytest.approx(.1, abs=1e-13)
    for term, grad, slope in zip(terms, obj.r32_derivative(stage, h), (.4 / 10**.5, .24), strict=True):
        automatic, = torch.autograd.grad(term.sum(), h, retain_graph=True)
        for g in (grad, automatic):
            torch.testing.assert_close(g * size, h.new_tensor([[slope, -2 * slope]]), rtol=2e-12, atol=0)


def test_skew_operator_subnormal_units_match_regular_face_gradients():
    def gradients(f):
        stage = _stage([[f, .375 * f], [.25 * f, 4 * f]], [[f, f]] * 3)
        h = torch.tensor([[1., .125], [-.9, 1.], [-1., -.125]], dtype=torch.float64, requires_grad=True)
        choices = []
        (_, _, guard, _), terms = obj.r32_bundle(stage, h, decisions=choices)
        assert [c.policy for c in choices] == ["free", "energy", "fallback"]
        outputs = (guard, *terms, obj.standalone_action(stage, h))
        automatic = [torch.autograd.grad(v.sum(), h, retain_graph=True)[0] for v in outputs]
        return (*automatic, *obj.r32_derivative(stage, h))

    torch.testing.assert_close(gradients(1e-310), gradients(1.), atol=3e-13, rtol=2e-12)


def test_tiny_operator_on_remaining_subspace_and_finite_cold_slope():
    stage = _stage([[1e-310, 0, 0], [0, 1e-310, 0], [0, 0, 1]], [[.001, .001, 1]],
                   anchor=[[0, 0, 1]])
    h = torch.tensor([[1e305, .5e305, 0]], dtype=torch.float64, requires_grad=True)
    decisions = []
    (_, _, guard, _), terms = obj.r32_bundle(stage, h, decisions=decisions)
    assert decisions[0].policy == "free"
    torch.testing.assert_close(guard, h.new_tensor([[1.2e307, 6e306, 1]]), atol=0, rtol=1e-13)
    own = obj.standalone_action(stage, h)
    torch.testing.assert_close(own / 1e307, h.new_tensor([[1., .5, 0.]]) * 1.6**.5, atol=0, rtol=1e-13)
    for action, expected in ((guard, h.new_tensor([[-48., 96., 120.]])),
                             (own, 100 * 1.6**.5 * h.new_tensor([[-.2, .4, 1.]]))):
        derivative, = torch.autograd.grad(action.sum(), h, retain_graph=True)
        torch.testing.assert_close(derivative, expected, rtol=1e-12, atol=0)
    for term, grad in zip(terms, obj.r32_derivative(stage, h), strict=True):
        automatic, = torch.autograd.grad(term.sum(), h, retain_graph=True)
        torch.testing.assert_close(automatic * 1e305, grad * 1e305, rtol=1e-10, atol=0)

    stage = _stage([[1e307, 0], [0, 1e307]], [[.01, .01]], anchor=[[9e-310, 9e-310]])
    zero = torch.zeros_like(stage.residual, requires_grad=True)
    _, (orientation, _) = obj.r32_bundle(stage, zero)
    automatic, = torch.autograd.grad(orientation.sum(), zero)
    for g in (automatic, obj.r32_derivative(stage, zero)[0]):
        torch.testing.assert_close(g, torch.full_like(zero, -5e307), rtol=1e-13, atol=0)


def test_energy_cap_compared_before_subnormal_backoff():
    stage = _stage([[1, 0], [0, 4]], [[1, 1]])
    h = torch.ones_like(stage.residual)
    data = obj._inputs(stage, h)
    tiny = float.fromhex("0x1p-1074")
    # Controlled rounding witness for the cap comparison, not a safety verdict.
    choice = SimpleNamespace(alpha=2 * tiny, alpha_r=5 * tiny, alpha_energy=4 * tiny, fraction=.5)
    assert choice.alpha == choice.fraction * choice.alpha_r
    ray = obj._ray(data, obj._direction(data, h), [choice])
    assert not ray.residual_fit.item()
    choice.alpha_r = choice.alpha_energy
    assert obj._ray(data, obj._direction(data, h), [choice]).residual_fit.item()


def test_invalid_and_unrepresentable_rows_do_not_get_silent_finite_gradients():
    stage = _stage([[1, 0], [0, 1]], [[1, 1]])
    with pytest.raises(FloatingPointError):
        obj.r32_bundle(stage, torch.full_like(stage.residual, float("nan")))
    for evaluate in (obj.r32_bundle, obj.r32_derivative):
        with pytest.raises(ArithmeticError, match="UNRESOLVED_ARITHMETIC"):
            evaluate(stage, torch.tensor([[1e-320, 5e-321]], dtype=torch.float64))
    with pytest.raises(ValueError):
        obj.r32_bundle(stage, stage.residual.float())
    stage.residual.zero_()
    with pytest.raises(ValueError):
        obj.r32_bundle(stage, torch.ones_like(stage.residual))
