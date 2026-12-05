import numpy as np
import pytest
from scipy.sparse import csr_matrix

from vkm_world.representations.world0.correction_contract import assess_correction, guarded_correction


@pytest.mark.parametrize("scale", [np.nextafter(0., 1.), 1.e-300, 1.e-14, 1., 1.e300])
def test_original_relative_gate_does_not_turn_nonzero_load_into_noop(scale):
    a = csr_matrix(np.eye(2))
    rhs = np.array([scale, -scale])
    bad = assess_correction(a, rhs, np.zeros(2))
    assert bad.relative_residual == 1.
    assert bad.mixed_residual < 1.e-10 if scale < 1.e-10 else bad.mixed_residual == 1.
    assert not bad.passed
    assert assess_correction(a, rhs, rhs).passed
    assert assess_correction(a, rhs, rhs, reference=rhs, energy_relative_tolerance=1.e-10).passed


@pytest.mark.parametrize("scale", [1.e-200, 1.e200])
def test_complement_descent_and_energy_are_scale_covariant(scale):
    a = csr_matrix(np.eye(2))
    ref = scale * np.ones(2)
    result = guarded_correction(a, ref, [scale, 0.], [0., 2 * scale], reference=ref,
                                energy_relative_tolerance=1.e-10)
    assert result.alpha == .5
    assert result.selected.route == "SCALED_COMPLEMENT"
    assert result.raw.assessment.relative_energy_error == pytest.approx(np.sqrt(.5))
    assert result.selected.assessment.relative_energy_error == 0.


def test_zero_rhs_never_calls_candidate_or_factor():
    def forbidden(*args):
        pytest.fail("No solve for an exactly zero correction residual")

    zero = np.zeros(2)
    result = guarded_correction(csr_matrix(np.eye(2)), zero, zero, np.ones(2),
                                iterative_solve=forbidden, exact_solve=forbidden)
    assert result.selected.route == "ZERO_NO_OP"
    assert np.array_equal(result.selected.direction, zero)


def test_scales_only_complement_and_rechecks_independent_goals():
    a = csr_matrix(np.diag([2., 4.]))
    rhs = np.array([2., 4.])
    base = np.array([1., 0.])
    port = np.array([[1.], [0.]])
    result = guarded_correction(
        a, rhs, base, np.array([0., 2.]), protected_basis=port,
        goal_rows=np.array([[1., -1.]]), reference=np.ones(2),
        goal_absolute_tolerance=1.e-12, energy_relative_tolerance=1.e-12,
    )
    assert not result.raw.assessment.passed
    assert result.alpha == .5
    assert result.selected.route == "SCALED_COMPLEMENT"
    assert result.selected.assessment.protected_residual == 0.
    assert result.selected.assessment.relative_energy_error == 0.
    assert np.array_equal(result.selected.direction, np.ones(2))


def test_original_goal_or_protected_work_can_reject_small_relative_residual():
    a = csr_matrix(np.eye(2))
    rhs = np.array([1.e8, 0.])
    x = np.array([1.e8, .001])
    base = assess_correction(a, rhs, x)
    assert base.passed
    protected = assess_correction(a, rhs, x, protected_basis=np.array([[0.], [1.]]),
                                  protected_tolerance=1.e-13)
    assert protected.reason == "PROTECTED_MOMENT_LIMIT"
    goal = assess_correction(a, rhs, x, goal_rows=np.array([[0., 1.]]), reference=rhs,
                             goal_absolute_tolerance=1.e-6)
    assert goal.reason == "GOAL_LIMIT"
    with pytest.raises(ValueError, match="independently solved reference"):
        assess_correction(a, rhs, x, goal_absolute_tolerance=1.e-6)


def test_raw_iterative_residual_solve_and_full_fallback_are_distinct():
    a = csr_matrix(np.diag([2., 4.]))
    rhs = np.array([2., 4.])
    base = np.zeros(2)
    learned = np.array([1., 0.])
    factor_calls = []

    def exact(b):
        factor_calls.append(b.copy())
        return b / a.diagonal()

    warm = guarded_correction(a, rhs, base, learned,
                              iterative_solve=lambda b, seed: b / a.diagonal(), exact_solve=exact)
    assert warm.selected.route == "WARM_ITERATIVE"
    assert not factor_calls
    residual_solve = guarded_correction(a, rhs, base, learned, exact_solve=exact)
    assert residual_solve.selected.route == "EXACT_RESIDUAL_SOLVE"
    np.testing.assert_array_equal(factor_calls.pop(), [0., 4.])
    fallback = guarded_correction(a, rhs, base, -learned, exact_solve=exact)
    assert fallback.selected.route == "FULL_EXACT_FALLBACK"
    np.testing.assert_array_equal(factor_calls.pop(), rhs)
    direct = guarded_correction(a, rhs, base, None, exact_solve=exact)
    assert direct.selected.route == "AUTHORITATIVE_DIRECT"
    cold = guarded_correction(a, rhs, base, -learned, iterative_solve=lambda b, seed: b / a.diagonal())
    assert cold.selected.route == "COLD_ITERATIVE"
    held = guarded_correction(a, rhs, base, -learned, exact_solve=lambda b: b)
    assert held.selected is None and not held.fallback.assessment.passed


@pytest.mark.parametrize("candidate", [[1.], [np.nan, 0.]])
def test_malformed_proposal_keeps_exact_authority(candidate):
    rhs = np.ones(2)
    result = guarded_correction(csr_matrix(np.eye(2)), rhs, np.zeros(2), candidate,
                                exact_solve=lambda b: b)
    assert result.raw.error and result.raw.route == "RAW_REJECTED"
    assert result.selected.route == "FULL_EXACT_FALLBACK"
