"""Independent single-ray references for R3.1. CPU only, synthetic fixed SPD rows."""

import math

import numpy as np
import pytest
from scipy import sparse
from scipy.optimize import nnls

torch = pytest.importorskip("torch")

from scripts.amhf_p12.hp_r31_objective import r31_derivative, r31_objective
from scripts.amhf_p12.sparse_train import CSRAction


def _fp64(values):
    return torch.tensor(values, dtype=torch.float64)


def _problem():
    a = _fp64([[4, 1, 0], [1, 3, -.5], [0, -.5, 2]])
    r = _fp64([[3, 2, 1], [3, 2, 1], [1, -2, 3]])
    dc = _fp64([[.5, .25, 0], [.5, .25, 0], [0, -.125, .25]])
    h = _fp64([[.25, -.1, .2], [-.25, .1, -.2], [.1, -.25, .5]])
    return a, r, dc, h, r - dc @ a.T


def _reference(a, r, dc, h):
    # Solve the constrained least-squares problem afresh, including for
    # every finite-difference perturbation. No reuse of fitted torch scales.
    alpha, _ = nnls((a @ h)[:, None], r - a @ dc)
    raw, trial = dc + h, dc + alpha[0] * h
    qraw = np.linalg.norm(r - a @ raw) / np.linalg.norm(r)
    qtrial = np.linalg.norm(r - a @ trial) / np.linalg.norm(r)
    return alpha[0], np.array([np.log1p(qraw**2), qtrial**2])


@pytest.mark.parametrize("csr", [False, True])
def test_two_separate_derivatives_against_refitted_finite_differences(csr):
    a, r, dc, h, rc = _problem()
    op = CSRAction(sparse.csr_matrix(a.numpy()), "cpu", symmetric=True) if csr else a
    loss, raw, trial, scales = r31_objective(op, r, dc, h.requires_grad_(), rc)
    assert loss.shape == (3,) and loss.dtype == torch.float64
    assert raw.shape == trial.shape == h.shape
    assert not scales.requires_grad and scales.shape == (3, 2)
    assert scales[:, 1].eq(1).all() and (scales[:, 0] > 0).tolist() == [True, False, True]
    torch.testing.assert_close(raw, dc + h)
    torch.testing.assert_close(trial, dc + scales[:, :1] * h)
    glog, gtrial = r31_derivative(op, r, raw, trial, scales)
    assert glog.shape == gtrial.shape == h.shape and not gtrial[1].any()
    assert not glog.requires_grad and not gtrial.requires_grad
    direct, = torch.autograd.grad(loss.sum(), h)
    torch.testing.assert_close(direct, .5 * (glog + gtrial), rtol=2e-13, atol=2e-15)
    for i, (ri, di, hi) in enumerate(zip(r.numpy(), dc.numpy(), h.detach().numpy(), strict=True)):
        def solve(x):
            return _reference(a.numpy(), ri, di, x)

        expected, terms = solve(hi)
        assert scales[i, 0].item() == pytest.approx(expected, rel=1e-13)
        assert loss[i].item() == pytest.approx(terms.mean(), rel=1e-13)
        # Central differences per coordinate and per term (not only their sum).
        eps = 2e-6
        numeric = np.stack([(solve(hi + d)[1] - solve(hi - d)[1]) / (2 * eps)
                            for d in eps * np.eye(len(hi))], axis=1)
        np.testing.assert_allclose(torch.stack((glog[i], gtrial[i])).numpy(), numeric,
                                   rtol=2e-7, atol=2e-10)
    torch.testing.assert_close((gtrial * h).sum(1), torch.zeros_like(loss), atol=2e-15, rtol=0)


def test_refit_nonincrease_over_anchor_and_unit_step_for_many_spd_rows():
    rng = torch.Generator().manual_seed(31)
    m = torch.randn(7, 7, generator=rng, dtype=torch.float64)
    a = m.T @ m + torch.eye(7, dtype=torch.float64)
    r, dc, h = torch.randn(3, 64, 7, generator=rng, dtype=torch.float64)
    rc = r - dc @ a.T
    _, raw, trial, scales = r31_objective(a, r, dc, h, rc)
    after = r - trial @ a.T
    bound = torch.minimum(rc.norm(dim=1), (r - raw @ a.T).norm(dim=1))
    assert (after.norm(dim=1) <= bound + 32 * torch.finfo(r.dtype).eps * bound).all()
    active = scales[:, 0] > 0
    assert active.any() and (~active).any()
    image = h @ a.T
    dot = (image * after).sum(1)
    assert (dot[~active] <= 0).all()
    assert (dot[active].abs() <= 64 * torch.finfo(r.dtype).eps *
            (image.norm(dim=1) * rc.norm(dim=1))[active]).all()


def test_autograd_gradcheck_on_regular_active_and_inactive_rows():
    a, r, dc, h, rc = _problem()
    assert torch.autograd.gradcheck(lambda z: r31_objective(a, r, dc, z, rc)[0],
                                    (h.requires_grad_(),), atol=1e-8, rtol=1e-6)


def test_log1p_retains_small_raw_error_when_guarded_residual_vanishes():
    r = _fp64([[1.]])
    h = _fp64([[1. + 2.**-40]]).requires_grad_()
    loss, raw, trial, scales = r31_objective(lambda x: x, r, r*0, h, r)
    assert trial.item() == 1.
    assert loss.item() == .5 * math.log1p(2.**-80)
    glog, gtrial = r31_derivative(lambda x: x, r, raw, trial, scales)
    loss.sum().backward()
    assert h.grad.item() == .5 * glog.item() == 2.**-40
    assert gtrial.item() == 0.


def test_zero_direction_is_an_inactive_convention_with_live_raw_gradient():
    a, r, dc, _, rc = _problem()
    h = torch.zeros_like(r, requires_grad=True)
    loss, raw, trial, scales = r31_objective(a, r, dc, h, rc)
    glog, gtrial = r31_derivative(a, r, raw, trial, scales)
    assert torch.equal(trial, dc) and torch.equal(raw, dc)
    assert not scales[:, 0].any() and not gtrial.any()
    expected = -2 * (rc @ a.T) / (r.square().sum(1) + rc.square().sum(1))[:, None]
    torch.testing.assert_close(glog, expected)
    loss.sum().backward()
    torch.testing.assert_close(h.grad, .5 * expected)
    assert (h.grad.norm(dim=1) > 0).all()
    # Along a vanishing positive exact ray the optimized residual vanishes,
    # whereas at zero it equals rc. Do not gradcheck this discontinuity.
    tiny = torch.linalg.solve(a, rc.T).T * 1e-100
    _, _, limit, _ = r31_objective(a, r, dc, tiny, rc)
    assert (r - limit @ a.T).abs().max() < 2e-15


@pytest.mark.parametrize("factor", [1e-200, -1e-200, 1e200, -1e200])
def test_joint_homogeneity_and_inverse_gradient_scaling(factor):
    a, r, dc, h, rc = _problem()
    base, raw, trial, scales = r31_objective(a, r, dc, h, rc)
    grads = r31_derivative(a, r, raw, trial, scales)
    rs, ds, hs, cs = (x * factor for x in (r, dc, h, rc))
    loss, other_raw, other_trial, other_scales = r31_objective(a, rs, ds, hs.requires_grad_(), cs)
    for got, expected in ((loss, base), (other_raw / factor, raw), (other_trial / factor, trial),
                          (other_scales, scales)):
        torch.testing.assert_close(got, expected, rtol=1e-13, atol=1e-15)
    for g, ref in zip(r31_derivative(a, rs, other_raw, other_trial, other_scales), grads, strict=True):
        torch.testing.assert_close(g * factor, ref, rtol=1e-12, atol=2e-14)
    loss.sum().backward()
    torch.testing.assert_close(hs.grad * factor, .5 * sum(grads), rtol=1e-12, atol=2e-14)


@pytest.mark.parametrize("magnitude", [1e-250, 1e250])
def test_ray_magnitude_does_not_change_minimum_or_overflow_log(magnitude):
    r = _fp64([[1, 2]])
    h = _fp64([[magnitude, 0]]).requires_grad_()
    zero = torch.zeros_like(r)
    loss, raw, trial, scales = r31_objective(lambda x: x, r, zero, h, r)
    assert scales[0, 0].item() == pytest.approx(1 / magnitude, rel=1e-14, abs=0)
    torch.testing.assert_close(trial, _fp64([[1, 0]]), atol=1e-15, rtol=0)
    log_term = 2 * math.log(math.hypot(math.sqrt(5), magnitude - 1, 2)) - math.log(5)
    assert loss.item() == pytest.approx(.5 * (log_term + .8), rel=1e-14)
    glog, gtrial = r31_derivative(lambda x: x, r, raw, trial, scales)
    assert gtrial[0, 1].item() == pytest.approx(-.8 / magnitude, rel=1e-14, abs=0)
    loss.sum().backward()
    torch.testing.assert_close(h.grad, .5 * (glog + gtrial), rtol=1e-13, atol=0)


def test_orthogonal_ray_solved_anchor_and_subnormal_image():
    r = _fp64([[1., 0], [1., 0], [1., 0]])
    dc = _fp64([[0., 0], [1., 0], [0., 0]])
    h = _fp64([[0., 1], [1., 0], [1e-308, 0]])
    loss, raw, trial, scales = r31_objective(lambda x: x, r, dc, h, r - dc)
    assert scales[:2, 0].eq(0).all() and scales[2, 0].item() == pytest.approx(1e308)
    torch.testing.assert_close(trial[:2], dc[:2])
    torch.testing.assert_close(trial[2], r[2])
    assert torch.isfinite(loss).all()
    assert not r31_derivative(lambda x: x, r, raw, trial, scales)[1][:2].any()


def test_inactive_ray_has_zero_gradient_even_when_reciprocal_rhs_overflows():
    r = _fp64([[1e-309]])
    h = _fp64([[-1.]]).requires_grad_()
    loss, raw, trial, scales = r31_objective(lambda x: x, r, r*0, h, r)
    glog, gtrial = r31_derivative(lambda x: x, r, raw, trial, scales)
    assert torch.isfinite(loss).all() and scales[0, 0] == 0.
    loss.sum().backward()
    assert glog.item() == -2. and gtrial.item() == 0. and h.grad.item() == -1.


def test_solved_stage_rejected_before_application_and_strict_fp64_contract():
    a, r, dc, h, rc = _problem()

    def forbidden(_):
        pytest.fail("A zero RHS reached the operator")

    r[1] = 0.
    with pytest.raises(ValueError, match="nonzero"):
        r31_objective(forbidden, r, dc, h, rc)
    with pytest.raises(ValueError, match="nonzero"):
        r31_derivative(forbidden, r, dc, h, torch.ones((3, 2), dtype=r.dtype))
    with pytest.raises(ValueError, match="FP64"):
        r31_objective(a, r, dc, h.float(), rc)
    with pytest.raises(ValueError, match="FP64"):
        r31_objective(a, r, dc, h, rc[:1])
    with pytest.raises(ValueError, match="FP64"):
        r31_objective(a, r[:0], dc[:0], h[:0], rc[:0])


def test_nonfinite_data_unrepresentable_fit_and_bad_scales_fail_closed():
    a, r, dc, h, rc = _problem()
    for bad in (h * float("inf"), h * float("nan")):
        with pytest.raises(FloatingPointError):
            r31_objective(a, r, dc, bad, rc)
        with pytest.raises(FloatingPointError):
            r31_objective(a, r, dc, h, bad)
    with pytest.raises(FloatingPointError, match="Unrepresentable"):
        r31_objective(lambda x: x, r, torch.zeros_like(r), r * 1e-320, r)
    for bad in ([-1, 1], [1, 0], [float("inf"), 1]):
        with pytest.raises(ValueError, match="alpha"):
            r31_derivative(a, r, dc, h, _fp64([bad] * len(r)))
