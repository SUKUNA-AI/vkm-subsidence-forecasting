"""Independent, synthetic R3.2 energy and failure-path witnesses."""

from fractions import Fraction

import numpy as np
import pytest
from scipy import sparse

from vkm_world.representations.world0 import r3_mechanics, r32_ray


def _exact_energy(a, r, c, d):
    # Convert the actual stored binary64 values, not the input decimals.
    a, r, c, d = (np.vectorize(Fraction, otypes=[object])(v) for v in (a, r, c, d))
    t = d - c
    s = (a + a.T) / 2
    ec = c @ a @ c - 2 * (r @ c)
    ed = d @ a @ d - 2 * (r @ d)
    local = t @ s @ t - 2 * ((r - s @ c) @ t)
    original = t @ a @ t - 2 * ((r - a @ c) @ t)
    assert ed - ec == local == original + t @ (a.T - a) @ c
    return ec, ed, original


@pytest.mark.parametrize("skew", [0., 2.**-50, 2.**-18])
def test_local_energy_uses_symmetric_part_and_one_anchor(skew):
    a = np.array([[1., .25 + skew], [.25, 4.]])
    x = np.array([2., -1.])
    c = np.array([.125, .125])
    rc = np.ones(2)
    r = rc + a @ c
    h = np.array([-.9, 1.])
    ray = r32_ray.select_ray(a, a @ x + r, x, r, c, rc, h)
    assert ray.policy == "energy"
    np.testing.assert_array_equal(ray.guard, c + ray.alpha * h)
    d = (x + ray.guard) - x
    assert not np.array_equal(d, ray.guard)
    ec, ed, naive = _exact_energy(a, r, c, d)
    assert ed < ec < 0 and (ed - ec != naive) == bool(skew)
    cert = r3_mechanics.energy_certificate(sparse.csr_matrix(a), r, d, c)
    assert cert.against_zero and cert.against_anchor
    assert abs(Fraction(cert.value) - ed) <= Fraction(cert.bound)
    assert abs(Fraction(cert.anchor_value) - ec) <= Fraction(cert.anchor_bound)


def _problem(size=2.):
    a = sparse.diags([1., 10., 1.], format="csr")
    b = np.array([-.9, 1., size])
    c = np.array([0., 0., size])
    return a, b, np.zeros(3), b, c, b - a @ c, np.array([1., 1., 0.])


def test_exact_decrease_cannot_override_unresolved_full_energy():
    a, b, x, r, c, rc, h = _problem(1e8)
    ray = r32_ray.select_ray(a, b, x, r, c, rc, h)
    assert ray.reason == "ENERGY_SEARCH_EXHAUSTED"
    assert ray.alpha == 0. and ray.gain["accepted"]
    d = c + ray.alpha_energy * h
    ec, ed, _ = _exact_energy(a.toarray(), r, c, d)
    cert = r3_mechanics.energy_certificate(a, r, d, c)
    assert ed < ec and cert.value == cert.anchor_value and not cert.against_anchor


def test_energy_safe_but_below_minimum_gain_is_not_exhaustion():
    ray = r32_ray.select_ray(*_problem(), min_gain=.9)
    assert not ray.free_energy_ok and ray.alpha_energy > 0.
    assert ray.reason == ray.gain["reason"] == "NO_RESOLVED_RESIDUAL_GAIN"


def test_validate_remaining_at_surviving_anchor_and_keep_device_order():
    a = sparse.eye(2, format="csr")
    x = np.array([2.**52, 0.])
    c = np.array([.25, 1.])
    r = np.array([1., 2.])
    b = a @ x + r
    h = np.array([0., 1.])
    with pytest.raises(ValueError, match="remaining residual"):
        r32_ray.select_ray(a, b, x, r, c, r - a @ c, h)
    rc = r - a @ ((x + c) - x)
    rc[1] = np.nextafter(rc[1], 0.)
    ray = r32_ray.select_ray(a, b, x, r, c, rc, h)
    assert ray.alpha_r == rc[1]
    with pytest.raises(ValueError, match="Uncertified"):
        r32_ray.select_ray(a, b, x, r, -c, r + [0., 1.], h)


def test_zero_direction_wrong_sign_and_unrepresentable_step_are_distinct():
    a = sparse.eye(1, format="csr")
    x, b = np.zeros(1), np.ones(1)

    def choose(h, rc=b):
        return r32_ray.select_ray(a, rc, x, rc, x, rc, h).reason

    assert choose(x) == choose(b, x) == "INACTIVE_RAY"
    assert choose(-b) == "NONPOSITIVE_RESIDUAL_SLOPE"
    for reason in (choose(b * 1e-310), choose(b * 1e300, b * 1e-300)):
        assert reason == "UNRESOLVED_ARITHMETIC" and r32_ray.is_fatal_ray_reason(reason)


@pytest.mark.parametrize("failure", ["UNRESOLVED_ARITHMETIC", "NONFINITE_RESIDUAL", "INVALID_VECTOR",
                                     FloatingPointError, ValueError, RuntimeError])
def test_backoff_never_masks_errors(monkeypatch, failure):
    calls = []
    real = r32_ray.measure_seed_gain

    def broken(*args, **kwargs):
        calls.append(True)
        if len(calls) == 1:
            return real(*args, **kwargs)
        if isinstance(failure, str):
            return dict(reason=failure, accepted=False)
        raise failure("injected defect")

    monkeypatch.setattr(r32_ray, "measure_seed_gain", broken)
    if failure in (ValueError, RuntimeError):
        with pytest.raises(failure, match="defect"):
            r32_ray.select_ray(*_problem())
    else:
        ray = r32_ray.select_ray(*_problem())
        assert ray.reason == "UNRESOLVED_ARITHMETIC" and ray.gain is None
    assert len(calls) == 2


def test_reuse_is_local_and_each_comparison_matches_standalone(monkeypatch):
    a, b, x, r, c, rc, h = _problem()
    real = r32_ray._energy_comparison
    comparisons = []

    def prepare(matrix, residual, anchor, **kwargs):
        compare = real(matrix, residual, anchor, **kwargs)
        calls = []
        comparisons.append(calls)

        def checked(d):
            calls.append(d)
            result = compare(d)
            assert result == r3_mechanics.energy_certificate(matrix, residual, d, anchor)
            return result
        return checked

    monkeypatch.setattr(r32_ray, "_energy_comparison", prepare)
    for factor in (1., 2.):
        a.data[1] = factor * 10.
        assert r32_ray.select_ray(a, b, x, r, c, rc, h).policy == "energy"
    assert list(map(len, comparisons)) == [2, 2]
