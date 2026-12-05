import numpy as np
import pytest

from vkm_world.observations.profile_discrepancy import fit_profile_trend


def test_common_epoch_and_station_offsets_do_not_change_trend():
    time = [1992, 1995, 2004]
    positions = [0., 1., 3., 4.]
    model = np.zeros((3, 4))
    observed = np.array([0., 3., 12.])[:, None] * np.array([-0.002, -0.001, 0.001, 0.002])
    baseline = fit_profile_trend(time, positions, observed, model, shrinkage=.25)
    offsets = np.array([1., 2., 3.])[:, None] + np.array([0.6, 0.8, 0.9, 1.1])
    same = fit_profile_trend(time, positions, observed + offsets, model, shrinkage=.25)
    np.testing.assert_allclose(baseline.increment(2007, 2004), same.increment(2007, 2004), atol=1e-14)
    np.testing.assert_allclose(baseline.increment(2007, 2004), observed[-1] / 5.)


def test_digitization_envelope_accounts_for_shared_reference_and_is_attainable():
    dev = [1992, 1995, 2004]
    location = [0., 1., 3., 4.]
    observed = np.zeros((3, 4))
    widths = np.arange(1., 13.).reshape(3, 4) * .001
    baseline = fit_profile_trend(dev, location, observed, observed, shrinkage=.25)
    row_sensitivity = baseline.epoch_weights_per_year[:, None] * (baseline.basis @ baseline.basis.T)[2]
    perturbed = widths * np.sign(row_sensitivity)
    trend = fit_profile_trend(dev, location, perturbed, observed, shrinkage=.25)
    bound = baseline.digitization_increment_envelope(2010, 2004, widths)
    assert trend.increment(2010, 2004)[2] == pytest.approx(bound[2], abs=1e-15)
    assert np.max(np.abs(trend.increment(2010, 2004)) - bound) < 1e-15
