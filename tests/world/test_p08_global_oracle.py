import numpy as np
import pytest
from scipy import sparse

from scripts.amhf_p08.constrained_seed_modes import screen
from scripts.amhf_p08.global_recycle import Balanced, batched_pcg, normalized_coarse, verify_spd_action
from scripts.amhf_p08.oracle_precision import add_split, stable_relative
from scripts.amhf_p08.owned_patch_geneo import factored_finite_pencil


def test_split_accumulates_a_sub_ulp_update():
    hi = np.array([1e16])
    lo = np.zeros(1)
    hi, lo = add_split(hi, lo, np.ones(1))
    np.testing.assert_array_equal(hi, [1e16])
    np.testing.assert_array_equal(lo, [1.])
    hi, lo = add_split(hi, lo, np.array([-1e16]))
    np.testing.assert_array_equal(hi + lo, [1.])


def test_relative_norm_retains_tiny_nonzero_and_zero_branch():
    b = np.array([[1e-300, 0., 1e300], [0., 0., 0.]])
    r = np.array([[1e-310, 0., 1e290], [0., 0., 0.]])
    np.testing.assert_allclose(stable_relative(r, b), [1e-10, 0., 1e-10], rtol=2e-12, atol=0.)


def test_balanced_reuse_rank_reveal_and_independent_duplicate_rhs():
    matrix = sparse.csr_matrix([[4., 1., 0.], [1., 3., 1.], [0., 1., 2.]])
    w = 1. / np.sqrt(matrix.diagonal())
    scaled = matrix.multiply(w[:, None]).multiply(w[None, :]).tocsr()
    coarse, status = normalized_coarse(scaled, np.array([[1., 1., 0.], [0., 1e-12, 0.], [0., 0., 1.]]))
    assert status["rank"] == 2
    action = Balanced(scaled, coarse, lambda rr: rr)
    assert verify_spd_action(scaled, action.apply)["minimum_sample_work"] > 0.
    b = np.column_stack(([1., 2., 3.], [1., 2., 3.], [0., 0., 0.]))
    answer, _, reason, _ = batched_pcg(matrix, scaled, w, b, action.apply, 12, 1e-12)
    assert reason == ["ORIGINAL_TARGET", "ORIGINAL_TARGET", "ZERO_RHS"]
    np.testing.assert_allclose(matrix @ answer, b, atol=1e-12)
    np.testing.assert_array_equal(answer[:, 0], answer[:, 1])


def test_affine_screen_holds_indefinite_or_zero_rank_subspace():
    indefinite = sparse.csr_matrix([[1., 2.], [2., 1.]])
    with pytest.raises(ValueError, match="unresolved"):
        screen(indefinite, np.array([[1.], [-1.]]), .02, 1e-10)
    with pytest.raises(ValueError, match="independent"):
        screen(sparse.eye(2), np.zeros((2, 1)), .02, 1e-10)


def test_energy_factor_keeps_rigid_null_of_original_pencil():
    a = np.array([[1., -1.], [-1., 1.]])
    result, error = factored_finite_pencil(a, np.eye(2), np.ones(2) * .5, cutoff=.6)
    assert error < 1e-14 and result.overlap_rank == 2
    assert result.common_nullity == 0
    assert len(result.eigenvalues) == 1 and result.eigenvalues[0] < 1e-12
    assert result.relative_residuals[0] < 1e-12
