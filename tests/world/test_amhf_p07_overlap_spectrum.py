"""Dense overlap pencil controls independent of the global solver."""

import numpy as np
from numpy.testing import assert_allclose
import pytest

from vkm_world.representations.world0.overlap_spectrum import local_overlap_spectrum


def test_finite_pencil_performs_neumann_harmonic_extension():
    a = np.array([[1., -1., 0.], [-1., 3., -2.], [0., -2., 2.]])
    weights = np.array([0., .5, 0.])
    result = local_overlap_spectrum(a, a, weights, cutoff=.1)
    assert result.overlap_rank == 1
    assert_allclose(result.eigenvalues, [0.0], atol=2e-15)
    assert_allclose(a @ result.functions, 0.0, atol=2e-15)
    b = weights[:, None] * a * weights[None, :]
    assert_allclose(result.functions.T @ b @ result.functions, np.eye(1))
    assert np.max(result.relative_residuals) < 1e-14


def test_common_null_is_removed_and_bad_psd_form_rejected():
    a = np.diag([3., 0., 1.])
    result = local_overlap_spectrum(a, np.diag([2., 0., 0.]), [1., 0., 0.], cutoff=2.)
    assert result.common_nullity == 1
    assert_allclose(result.eigenvalues, [1.5])
    with pytest.raises(ValueError, match="indefinite"):
        local_overlap_spectrum(a, -np.eye(3), [1., 1., 1.], cutoff=2.)


def test_coarse_cutoff_is_side_sensitive():
    a = np.diag([.01, 1., 10.])
    result = local_overlap_spectrum(a, np.eye(3), np.ones(3), cutoff=.1)
    assert_allclose(result.eigenvalues, [.01])
    assert_allclose(np.abs(result.functions[:, 0]), [1., 0., 0.])


def test_empty_overlap_does_not_hide_bad_local_energy_or_common_null():
    overlap = np.zeros((2, 2))
    with pytest.raises(ValueError, match="indefinite"):
        local_overlap_spectrum(np.diag([-1., 1.]), overlap, np.ones(2), cutoff=.6)
    empty = local_overlap_spectrum(np.diag([0., 1.]), overlap, np.ones(2), cutoff=.6)
    assert empty.overlap_rank == 0
    assert empty.common_nullity == 1
    assert empty.functions.shape == (2, 0)
