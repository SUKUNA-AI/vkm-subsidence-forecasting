import os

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
    assert amplitude[0] == pytest.approx(np.linalg.norm(covector), rel=4 * srr.EPS)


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
    assert direction[0] == pytest.approx(np.array([1., -2., 4.]) / np.sqrt(21.), rel=4 * srr.EPS)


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
    assert direction[0, 1] == pytest.approx(1e-20, rel=4 * srr.EPS)
    assert direction[0, 2] == pytest.approx(-1e-200, rel=4 * srr.EPS)


@pytest.mark.parametrize("power", [-1070, -600, -1, 0, 1, 600, 1000])
def test_power_of_two_scale_is_bitwise_invariant_and_sign_is_odd(power):
    rng = np.random.default_rng(power + 2000)
    covector = rng.standard_normal((3, 17))
    base_direction, base_amplitude, valid, _ = run(covector)
    scaled = np.ldexp(covector, power)
    if not np.isfinite(scaled).all() or np.any((covector != 0.) & (np.abs(scaled) < srr.SMALLEST_NORMAL)):
        pytest.skip("scale leaves the normal range")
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
    assert amplitude == pytest.approx(scale * np.linalg.norm(covector, axis=1), rel=64 * srr.EPS)


def test_rows_are_independent():
    rows = np.array([[1., 5e-324, 2.], [np.nan, 1., 1.], [0., 0., 0.], [1e-310, 2e-310, 0.]])
    batch = run(rows)
    for i, row in enumerate(rows):
        single = run(row[None])
        for left, right in zip(batch, single, strict=True):
            np.testing.assert_array_equal(left[i], right[0])


def test_torch_reference_matches_numpy_bitwise_on_cpu_and_cuda():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(11)
    rows = np.vstack([rng.standard_normal((5, 29)) * np.ldexp(1., rng.integers(-1000, 1000, (5, 1))),
                      np.r_[[1.02, 5e-324, -3.7], np.zeros(26)][None],
                      np.r_[[5e-324, -1e-323], np.zeros(27)][None],
                      np.zeros((1, 29)),
                      np.r_[[np.nan], np.ones(28)][None]])
    inverse_root = np.ldexp(1., rng.integers(-20, 20, 29)) * rng.uniform(.5, 1., 29)
    expected = srr.normalize_numpy(rows, inverse_root)
    # CUDA only on request, under the shared GPU lease (AMHF_TEST_CUDA=1).
    use_cuda = os.environ.get("AMHF_TEST_CUDA") == "1" and torch.cuda.is_available()
    devices = ["cpu"] + (["cuda"] if use_cuda else [])
    for device in devices:
        got = srr.normalize_torch(torch.tensor(rows, device=device), torch.tensor(inverse_root, device=device))
        for left, right in zip(expected, got, strict=True):
            np.testing.assert_array_equal(left, right.cpu().numpy())
