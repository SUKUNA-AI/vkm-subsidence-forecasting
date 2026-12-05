import numpy as np
import pytest

from vkm_world.representations.world0.affine_scan import affine_prefix_states, maxwell_be_affine


def test_affine_inclusive_prefix_composes_in_time_order():
    a = np.array([[2.],[3.],[.5]])
    b = np.array([[1.],[5.],[2.]])
    state = affine_prefix_states(a,b,np.array([1.]))
    np.testing.assert_array_equal(state[:,0],[3.,14.,9.])


def test_explicit_reset_and_identity_keep_exact_sign_bits():
    a = np.array([[1.,1.],[0.,.5],[1.,1.],[1.,.5]])
    b = np.array([[0.,0.],[-0.,.125],[0.,0.],[0.,.125]])
    state = affine_prefix_states(a,b,np.array([-0.,.25]))
    assert np.signbit(state[:,0]).all()
    np.testing.assert_array_equal(state[:,1],[.25,.25,.25,.25])


def test_be_coefficients_require_finite_fp64_known_endpoints():
    h = np.array([[0.],[1e-14],[1e4]])
    a,b = maxwell_be_affine(h,np.array([[.4],[.4],[.4]]))
    checkpoint = affine_prefix_states(a,b,np.array([-.8]))
    assert checkpoint[0,0] == -.8
    expected = (checkpoint[-2,0]+1e4*.4)/(1+1e4)
    np.testing.assert_allclose(checkpoint[-1,0],expected,atol=2e-15,rtol=0.)
    with pytest.raises(ValueError,match="FP64"):
        maxwell_be_affine(h.astype("float32"),h)
