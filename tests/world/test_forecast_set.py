import numpy as np
import pytest

from vkm_world.uncertainty.forecast_set import bounded_support, observation_equations


def test_eliminated_large_datum_does_not_make_small_variance_exact():
    equations = observation_equations(
        np.eye(2), [91.0, 2.0], np.diag([1e16, 1.0]), nuisance=[[1.0], [0.0]]
    )
    assert equations.exact_matrix.shape == (0, 2)
    np.testing.assert_allclose(abs(equations.matrix), [[0.0, 1.0]])
    np.testing.assert_allclose(abs(equations.values), [2.0])
    with pytest.raises(ValueError, match="indefinite"):
        observation_equations(np.eye(2), [91.,2.], np.diag([1e16,-1.]), nuisance=[[1.],[0.]])


def test_supported_and_deterministic_directions_survive():
    equations = observation_equations(np.eye(3), [2., 3., 11.], np.diag([4., 0., 0.]),
                                      nuisance=[[0.], [0.], [1.]])
    np.testing.assert_allclose(abs(equations.exact_matrix), [[0., 1., 0.]])
    np.testing.assert_allclose(abs(equations.matrix), [[.5, 0., 0.]])
    with pytest.raises(ValueError, match="indefinite"):
        observation_equations(np.eye(2), [0., 0.], [[1., 2.], [2., 1.]])


@pytest.mark.parametrize("scale", [1e-12, 1., 1e12])
def test_primal_and_dual_invariant_to_units(scale):
    s = bounded_support([1e-15, 2e-15], [[scale, scale]], [.75*scale], [(0.,1.)]*2,
                        exact_matrix=[[scale, 0.]], exact_rhs=[.25*scale])
    np.testing.assert_allclose(s.parameters, [.25, .5], rtol=0, atol=1e-9)
    assert s.value == pytest.approx(1.25e-15, rel=1e-10, abs=0)
    assert s.dual_upper == pytest.approx(s.value, rel=1e-10, abs=0)


def test_inconsistent_constant_row_is_infeasible_even_in_small_units():
    assert bounded_support([1.], [[0.]], [-1e-20], [[0.,1.]]) is None
