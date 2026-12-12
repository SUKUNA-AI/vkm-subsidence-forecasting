"""CPU certification tests. Decimal oracle uses original binary inputs."""
from collections import Counter
from decimal import Decimal, localcontext
from fractions import Fraction
from importlib.util import find_spec
import math

import numpy as np
import pytest

from vkm_world.representations.world0 import scale_robust_residual as srr
from vkm_world.representations.world0.pse_block import normalize_residual

TINY = srr.TINY


def run(covector, inverse_root=None):
    covector = np.atleast_2d(np.asarray(covector, dtype=np.float64))
    if inverse_root is None:
        inverse_root = np.ones(covector.shape[1])
    return srr.normalize_numpy(covector, np.asarray(inverse_root, dtype=np.float64))


def test_isolated_minimal_subnormal_no_longer_stops_a_unit_order_row():
    covector = np.array([[1.02, 5.0, -3.7, 5e-324, 7.4e-316]])
    with pytest.raises(ValueError, match="FP64 precision"):
        normalize_residual(covector, np.ones(5))
    direction, amplitude, valid, bound = run(covector)
    assert valid.all() and bound[0] <= srr.RELATIVE_TOLERANCE
    exact = covector / np.linalg.norm(covector)
    assert np.linalg.norm(direction - exact) <= bound[0] * np.linalg.norm(exact)
    np.testing.assert_allclose(amplitude[0], np.linalg.norm(covector), rtol=4 * srr.EPS, atol=0.)


def test_wholly_subnormal_row_is_rescaled_exactly_but_judged_by_its_own_precision():
    # Unit weights keep the subnormal products exact; the conservative bound still
    # charges each subnormal entry with TINY, which is not negligible here.
    covector = np.array([[5e-324, -1e-323, 2e-323]])
    direction, amplitude, valid, bound = run(covector)
    assert not valid.any() and bound[0] > srr.RELATIVE_TOLERANCE
    assert np.isnan(direction).all() and np.isnan(amplitude).all()
    # The same pattern lifted into the normal range is valid and keeps its signs.
    direction, _, valid, _ = run(np.ldexp(covector, 1074))
    assert valid.all() and np.array_equal(np.sign(direction), np.sign(covector))
    np.testing.assert_allclose(direction[0], np.array([1., -2., 4.]) / np.sqrt(21.), rtol=4 * srr.EPS, atol=0.)


def test_zero_vector_is_valid_with_zero_amplitude_and_direction():
    direction, amplitude, valid, _ = run(np.zeros((2, 4)))
    assert valid.all() and np.all(direction == 0.) and np.all(amplitude == 0.)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_inputs_stay_invalid(bad):
    direction, amplitude, valid, _ = run([[1., bad, 2.], [1., 2., 3.]])
    assert valid.tolist() == [False, True]
    assert np.isnan(direction[0]).all() and np.isnan(amplitude[0])
    _, _, valid, _ = run([[1., 2.]], [1., bad])
    assert not valid.any()
    _, _, valid, _ = run([[1., 2.]], [1., 0.])
    assert not valid.any()


def test_overflowing_whitening_is_invalid_not_clipped():
    _, _, valid, _ = run([[1e300, 1.]], [1e10, 1.])
    assert not valid.any()


def test_significant_lost_component_is_rejected():
    # Every component underflows in whitening: nothing of the row survives.
    _, _, valid, bound = run([[1e-300, -1e-300]], [1e-30, 1e-30])
    assert not valid.any() and bound[0] == np.inf
    # A component lost in whitening while the survivors are equally tiny is significant.
    _, _, valid, bound = run([[1e-300, 3e-320]], [1e-20, 1e-6])
    assert not valid.any() and bound[0] > srr.RELATIVE_TOLERANCE


def test_small_but_normal_components_survive_with_full_precision():
    covector = np.array([[1., 1e-20, -1e-200]])
    direction, _, valid, _ = run(covector)
    assert valid.all()
    assert direction[0, 1] > 0 and direction[0, 2] < 0
    np.testing.assert_allclose(direction[0, 1:], [1e-20, -1e-200], rtol=4 * srr.EPS, atol=0.)


@pytest.mark.parametrize("power", [-1070, -600, -1, 0, 1, 600, 1000])
def test_power_of_two_scale_is_bitwise_invariant_and_sign_is_odd(power):
    rng = np.random.default_rng(power + 2000)
    covector = rng.standard_normal((3, 17))
    if power == -1070:
        assert not run(np.ldexp(covector, power))[2].any()
        covector = np.ldexp(covector, 100)  # same exponent shift, exact normal inputs
    base_direction, base_amplitude, valid, _ = run(covector)
    scaled = np.ldexp(covector, power)
    assert np.isfinite(scaled).all() and (np.abs(scaled) >= srr.SMALLEST_NORMAL).all()
    direction, amplitude, valid2, _ = run(scaled)
    assert valid.all() and valid2.all()
    assert np.array_equal(direction, base_direction)
    assert np.array_equal(amplitude, np.ldexp(base_amplitude, power))
    negative, _, _, _ = run(-scaled)
    assert np.array_equal(negative, -direction)


@pytest.mark.parametrize("scale", [1e-300, 3.7e-150, 0.3, 7.0, 1e150, 1e300])
def test_arbitrary_scale_keeps_direction_within_bound(scale):
    rng = np.random.default_rng(7)
    covector = rng.standard_normal((4, 33))
    base, _, _, _ = run(covector)
    direction, amplitude, valid, bound = run(covector * scale)
    assert valid.all()
    error = np.linalg.norm(direction - base, axis=1)
    assert np.all(error <= 2 * srr.RELATIVE_TOLERANCE)
    assert (amplitude > 0).all()
    np.testing.assert_allclose(amplitude, scale * np.linalg.norm(covector, axis=1),
                               rtol=64 * srr.EPS, atol=0.)


def test_rows_are_independent():
    rows = np.array([[1., 5e-324, 2.], [np.nan, 1., 1.], [0., 0., 0.], [1e-310, 2e-310, 0.]])
    batch = run(rows)
    for i, row in enumerate(rows):
        single = run(row[None])
        for left, right in zip(batch, single, strict=True):
            np.testing.assert_array_equal(left[i], right[0])


def test_torch_reference_matches_numpy_bitwise_on_cpu():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(11)
    rows = np.vstack([rng.standard_normal((5, 29)) * np.ldexp(1., rng.integers(-1000, 1000, (5, 1))),
                      np.r_[[1.02, 5e-324, -3.7], np.zeros(26)][None],
                      np.r_[[5e-324, -1e-323], np.zeros(27)][None],
                      np.zeros((1, 29)),
                      np.r_[[np.nan], np.ones(28)][None]])
    inverse_root = np.ldexp(1., rng.integers(-20, 20, 29)) * rng.uniform(.5, 1., 29)
    expected = srr.normalize_numpy(rows, inverse_root)
    got = srr.normalize_torch(torch.from_numpy(rows), torch.from_numpy(inverse_root))
    for left, right in zip(expected, got, strict=True):
        np.testing.assert_array_equal(left, right.numpy())


WIDTHS = (60, 61, 64, 1024, 10082, 146868, 262145)
MAX = np.finfo(np.float64).max
NORMAL = srr.SMALLEST_NORMAL


def _oracle(row, weights, got, *, lift=None, order=None):
    """Independent 160-digit scalar reference. No FP64 products or sums.

    Group identical input/output tuples for wide periodic tests only. A
    separate term is retained for every distinct computed component.
    """
    direction, amplitude, valid, bound = got
    assert valid and 0 <= bound <= srr.RELATIVE_TOLERANCE
    if order is not None:
        row = row[order]
    if lift is None:
        lift = np.ones_like(row)
    groups = Counter(zip(row, lift, weights, direction, strict=True))
    with localcontext() as ctx:
        ctx.prec = 160
        terms = [(Decimal(float(a)) * Decimal(float(b)) * Decimal(float(c)),
                  Decimal(float(d)), count) for (a, b, c, d), count in groups.items()]
        norm = sum(x * x * count for x, _, count in terms).sqrt()
        if not norm:
            assert amplitude == bound == 0 and not direction.any()
            return
        assert amplitude > 0
        amp_error = abs(Decimal(float(amplitude)) - norm) / norm
        dir_error = sum((x / norm - d) ** 2 * count for x, d, count in terms).sqrt()
        assert max(amp_error, dir_error) <= Decimal(float(bound))
        for x, d, _ in terms:
            if abs(x / norm) > Decimal(float(bound)):
                assert d * x > 0


def _parity(rows, weights, **mapping):
    got = srr.normalize_numpy(rows, weights, **mapping)
    if find_spec("torch") is None:  # standalone parity test records the skip
        return got
    import torch

    other = srr.normalize_torch(torch.from_numpy(rows), torch.from_numpy(weights),
                                **{k: torch.from_numpy(v) for k, v in mapping.items()})
    for a, b in zip(got, other, strict=True):
        np.testing.assert_array_equal(a.view(np.uint8), b.numpy().view(np.uint8))
    return got


@pytest.mark.parametrize("width", WIDTHS)
def test_wide_rows_depth_subnormals_and_work_map(width):
    # Dense normal, exact zero, mixed, all-subnormal, all lost in whitening,
    # small but normal, and subnormals amplified in whitening.
    basis = np.resize([1.13, -2.37, 0.81, -0.5, 0.1, 0.31, -1.7], width)
    tiny = np.resize([TINY, -2 * TINY, 3 * TINY], width)
    mixed = tiny.copy()
    mixed[width // 2] = 4.
    rows = np.stack([basis, np.zeros(width), mixed, tiny, tiny,
                     np.ldexp(basis, -980), tiny])
    weights = np.resize([.71, 2.37, .98, 1.], width)
    weights = np.tile(weights, (len(rows), 1))
    weights[4] = TINY
    weights[6] = 2.**100
    lift = np.resize([1., -.5, -1.3, .7, .125], width)
    order = np.arange(width - 1, -1, -1)
    got = _parity(rows, weights, lift=lift, order=order)
    direction, amplitude, valid, bound = got
    # Row 6 loses precision in the restriction. Its large weights do not
    # repair a lost significant component.
    assert valid.tolist() == [True, True, True, False, False, True, False]
    assert np.isnan(direction[~valid]).all() and np.isnan(amplitude[~valid]).all()
    assert (bound[~valid] > srr.RELATIVE_TOLERANCE).all()
    for i in np.flatnonzero(valid):
        _oracle(rows[i], weights[i], tuple(a[i] for a in got), lift=lift, order=order)
    assert 0 < bound[0] <= (width.bit_length() + 10) * srr.EPS
    # Direct covector API including subnormals with exact upward whitening.
    plain = _parity(rows, weights)
    assert plain[2].tolist() == [True, True, True, False, False, True, True]
    for i in np.flatnonzero(plain[2]):
        _oracle(rows[i], weights[i], tuple(a[i] for a in plain))
    negative = srr.normalize_numpy(-rows, weights, lift=lift, order=order)
    assert np.array_equal(negative[0][valid].view(np.uint64), (-direction[valid]).view(np.uint64))
    for positive, neg in zip(got[1:], negative[1:], strict=True):
        np.testing.assert_array_equal(positive, neg)


def test_virtual_work_uses_transpose_and_keeps_signed_lift():
    order = np.array([2, 0, 3, 1])
    lift = np.array([-2., 4., .5, -1.])
    weight = np.array([.5, .25, 4., 1.])
    force = np.array([3., 1., -2., 6.])
    motion = np.array([1., -2., 4., .5])
    matrix = np.zeros((4, 4))
    matrix[order, np.arange(4)] = lift
    exact = weight * (matrix.T @ force)
    work = force @ (matrix @ (weight * motion))
    assert work == exact @ motion != 0
    got = _parity(force[None], weight, lift=lift, order=order)
    _oracle(force, weight, tuple(a[0] for a in got), lift=lift, order=order)
    d, a, _, b = got
    assert abs(a[0] * (d[0] @ motion) - work) <= 3 * b[0] * a[0] * np.linalg.norm(motion)


@pytest.mark.parametrize("order", [[-1, 0], [1, 2], [1, 1], [1., 0.], [1], [[0, 1]]])
def test_bad_order_is_not_a_permutation(order):
    with pytest.raises(ValueError, match="permutation"):
        srr.normalize_numpy([[1., 2.]], [1., 1.], order=order, lift=[1., 1.])


@pytest.mark.parametrize("bad", [0., -0., np.inf, -np.inf, np.nan])
def test_invalid_lift_even_with_zero_source(bad):
    d, a, ok, b = srr.normalize_numpy([[0., 0.]], [1., 1.], lift=[bad, 1.])
    assert not ok.any() and np.isinf(b).all() and np.isnan(d).all() and np.isnan(a).all()


def test_amplified_restriction_loss_and_compensating_overflow():
    rows = np.array([[TINY, 1.], [TINY, 1.e-16], [MAX, 1.]])
    weights = np.array([[MAX, 1.], [MAX, 1.], [TINY, 1.]])
    # TINY * 0.5 rounds to zero. After multiplying by MAX its exact
    # contribution is negligible only for the first row.
    got = _parity(rows, weights, lift=np.array([.5, 1.]))
    assert got[2].tolist() == [True, False, True]
    _oracle(rows[0], weights[0], tuple(a[0] for a in got), lift=np.array([.5, 1.]))
    assert got[0][0, 0] == math.ldexp(float(MAX), -1075) > 0
    assert got[3][1] > srr.RELATIVE_TOLERANCE
    assert not _parity(rows[2:], weights[2:], lift=np.array([2., 1.]))[2].any()


def test_safe_scaling_extremes_and_signed_zero():
    rows = np.array([[MAX, -TINY], [MAX, MAX], [NORMAL, -TINY],
                     [1., -TINY], [1., -NORMAL], [2., -TINY],
                     [-0., 0.], [MAX, 1.], [TINY, TINY]])
    weights = np.ones_like(rows)
    weights[7, 0] = 2.
    weights[8] = MAX
    with np.errstate(all="raise"):
        got = _parity(rows, weights)
    d, a, ok, b = got
    assert ok.tolist() == [True, False, True, True, True, True, True, False, True]
    assert a[0] == MAX and a[2] == NORMAL
    assert d[2, 1] == -srr.EPS and d[3, 1] == -TINY and d[4, 1] == -NORMAL
    assert d[5, 1] == 0 and np.signbit(d[5, 1]) and np.signbit(d[6, 0])
    assert np.isinf(b[~ok]).all()
    for i in np.flatnonzero(ok):
        _oracle(rows[i], weights[i], tuple(a0[i] for a0 in got))


def test_decimal_dense_full_exponent_range():
    rng = np.random.default_rng(6926)
    width = 10082
    row = np.ldexp(rng.uniform(-1, 1, width), rng.integers(-1060, 980, width))
    weight = np.ldexp(rng.uniform(.5, 1., width), rng.integers(-15, 15, width))
    lift = np.ldexp(rng.uniform(-1., 1., width), rng.integers(-15, 15, width))
    order = rng.permutation(width)
    got = _parity(row[None], weight, order=order, lift=lift)
    _oracle(row, weight, tuple(a[0] for a in got), lift=lift, order=order)


def test_certificate_rounds_up_and_tolerance_is_strict():
    for exact in (Fraction(1, 2**1200), Fraction(1, 3), Fraction(2**1100 + 1, 2**1150)):
        result = srr._up(exact)
        assert Fraction(math.nextafter(result, -math.inf)) < exact <= Fraction(result)
    rows = np.array([[1., 2., TINY]])
    bound = run(rows)[3][0]
    assert srr.normalize_numpy(rows, 1., tolerance=bound)[2][0]
    assert not srr.normalize_numpy(rows, 1., tolerance=math.nextafter(bound, 0.))[2][0]
    for tolerance in (math.inf, np.nan, -1., 65 * srr.EPS):
        with pytest.raises(ValueError):
            srr.normalize_numpy(rows, 1., tolerance=tolerance)


def test_shape_and_weight_guards():
    with pytest.raises(ValueError):
        run(np.empty((1, 0)))
    with pytest.raises(ValueError):
        srr.normalize_numpy([1.], 1.)
    with pytest.raises(ValueError):
        srr.normalize_numpy([[1.]], 1., order=[0])
    with pytest.raises(ValueError):
        srr.normalize_numpy([[1.]], 1., lift=[1., 1.])
    assert not run([[0., 1.]], [-1., 1.])[2].any()
    assert run(np.empty((0, 3)))[0].shape == (0, 3)


def test_recover_representable_direction_after_underflow_in_whitening():
    rows = np.array([[1e-300, -TINY], [1e-300, TINY]])
    weights = np.array([1., .5])
    got = _parity(rows, weights)
    with localcontext() as ctx:
        ctx.prec = 100
        expected = float(Decimal(TINY) / 2 / Decimal(1e-300))
    assert 0 < expected < 1e-20
    np.testing.assert_allclose(got[0][:, 1], [-expected, expected], rtol=2 * srr.EPS, atol=0)
    for i, row in enumerate(rows):
        _oracle(row, weights, tuple(a[i] for a in got))


def test_tree_order_and_square_root_rounding():
    # 1+2^-53 is a tie. Combining the two small leaves first changes the result.
    leaves = np.array([[1., 0., 2.**-53, 2.**-53]])
    assert srr._tree_sum(leaves, np)[0] == 1.
    # sqrt(51/16) differed by one ulp between CPU backends on the initial run.
    row = np.array([[1., 1., 1., .25, .25, .25]])
    got = _parity(row, np.ones(6))
    assert got[1][0].hex() == "0x1.c90d29d2d43cep+0"


@pytest.mark.parametrize("scale", [2.**-950, 1., 2.**950])
def test_weighted_scale_and_sign_with_heterogeneous_lift(scale):
    row = np.array([[1., -3., .2, 1e-10]])
    order = np.array([3, 0, 1, 2])
    lift = np.array([-1.e5, .25, -.125, 3.])
    weights = np.array([1.e-5, .25, 2., .1])
    base = _parity(row, weights, order=order, lift=lift)
    got = _parity(-row * scale, weights, order=order, lift=lift)
    assert got[2][0] and base[2][0]
    np.testing.assert_array_equal(got[0], -base[0])
    np.testing.assert_array_equal(got[1], base[1] * scale)
    _oracle((-row * scale)[0], weights, tuple(a[0] for a in got), lift=lift, order=order)


def test_threshold_transition_for_many_roundings_and_direction_norm():
    # Keep one exactly normal survivor. Vary only the count of tiny
    # products rounded to zero. The guard must distinguish the two rows.
    rows = np.zeros((2, 4097))
    rows[:, 0] = NORMAL
    rows[0, 1:17] = TINY
    rows[1, 1:] = TINY
    weights = np.full(4097, .5)
    weights[0] = 1.
    got = _parity(rows, weights)
    assert got[2].tolist() == [True, False]
    assert 0 < got[3][0] <= srr.RELATIVE_TOLERANCE < got[3][1] < math.inf
    assert (got[0][0, 1:17] == srr.EPS / 2).all()
    _oracle(rows[0], weights, tuple(a[0] for a in got))


def test_scaled_sum_bound_against_decimal_when_squares_underflow():
    row = np.array([3., 1., -2., 2.**-530, -2.**-555, NORMAL, TINY])
    weights = np.ones_like(row)
    got = _parity(row[None], weights)
    _oracle(row, weights, tuple(a[0] for a in got))
    with localcontext() as ctx:
        ctx.prec = 200
        exact = sum(Decimal(float(x))**2 for x in row).sqrt()
        h = srr._norm_error(len(row))
        assert abs(Decimal(float(got[1][0])) / exact - 1) <= Decimal(h.numerator) / h.denominator
        length = sum(Decimal(float(x))**2 for x in got[0][0]).sqrt()
        assert abs(length - 1) <= Decimal(float(got[3][0]))


def test_reciprocal_lift_scales_and_no_sign_flush():
    # A signed lift and inverse root of opposite scales on a mixed row.
    row = np.array([1.02, -3.7, 5., -TINY, 7.4e-316, -1.e-200])
    lift = np.array([-1.e5, 1.e5, 1.e5, -1.e5, -1.e5, 1.e5])
    weights = np.full(6, 1.e-5)
    got = _parity(row[None], weights, lift=lift)
    _oracle(row, weights, tuple(a[0] for a in got), lift=lift)
    d = got[0][0]
    assert d[3] == 0 and not np.signbit(d[3]) and d[4] < 0 and d[5] < 0
    np.testing.assert_allclose(d[5], -1.e-200 / math.hypot(*row), rtol=4*srr.EPS, atol=0)


def test_combined_bound_against_exact_rational_at_one_ulp():
    # Width 4, peak 1, exact scaled norm 1/2, two potentially lost
    # products in whitening. Even ETA added to a normal bound must count.
    row = np.array([1., TINY, -TINY, 0.])
    weights = np.array([1., .25, .25, 1.])
    got = _parity(row[None], weights)
    u, eta = Fraction(1, 2**53), Fraction(1, 2**1074)
    h = (1 + 4 * eta) * (1 + u)**3 * (1 + u + 16 * eta) - 1
    r = (2 + u) * u + 2 * eta * (1 + u) * (1 + h)
    required = max((1 + u)**3 * (1 + r) / (1 - h) - 1 + 2 * eta,
                   (h + r) / (1 - r))
    bound = float(got[3][0])
    assert Fraction(math.nextafter(bound, 0.)) < required <= Fraction(bound)
