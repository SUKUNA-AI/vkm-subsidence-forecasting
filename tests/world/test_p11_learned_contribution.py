from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

from vkm_world.representations.world0.forecast_learning import (
    LocalCorrectionReach, PhysicalPseAction, PseBinding, measure_seed_gain,
)
from vkm_world.representations.world0.step_context import StepContext


@pytest.mark.parametrize("scale", [1., 1e-310, 1e300])
def test_gain_is_relative_to_the_actual_rhs(scale):
    a = sparse.eye(2, format="csr")
    rhs = np.array([scale, -scale])
    proposal = measure_seed_gain(a, rhs, np.zeros(2), rhs / 2., min_gain=0.1)
    assert proposal["accepted"]
    assert proposal["base"] == pytest.approx(1.)
    assert proposal["candidate"] == pytest.approx(.5)
    assert proposal["relative_gain"] == pytest.approx(.5)


def test_zero_rhs_and_numerically_identical_seed_do_not_show_contribution():
    a = sparse.eye(1, format="csr")
    assert measure_seed_gain(a, np.zeros(1), np.ones(1), np.zeros(1),
                             min_gain=.1)["reason"] == "ZERO_RHS"
    original = np.array([1.])
    assert measure_seed_gain(a, original, original, original + 1e-20,
                             min_gain=.1)["reason"] == "UNCHANGED_SEED"


def test_unresolved_roundoff_does_not_count_as_learned_gain():
    a = sparse.eye(1, format="csr")
    rhs = np.ones(1)
    radii = [np.array([np.nextafter(1., 0.)]), np.ones(1)]
    row = measure_seed_gain(a, rhs, *radii, min_gain=.1)
    assert row["relative_gain"] == 1.
    assert not row["accepted"] and row["reason"] == "GAIN_BELOW_ROUNDOFF"


def test_native_rows_outside_lift_and_protected_span_bound_the_residual():
    a = sparse.csr_matrix([[2., 1., 0.], [1., 2., 0.], [0., 0., 1.]])
    lift = sparse.csr_matrix([[1.], [0.], [0.]])
    protected = sparse.csr_matrix([[0.], [1.], [0.]])
    reach = LocalCorrectionReach(SimpleNamespace(matrix=a, lift=lift, protected=protected))
    rhs = np.array([3., 3., 6.])
    achievable = np.array([1., 1., 0.])
    bound = reach(rhs, np.zeros(3))
    assert bound["untouched_rows"] == 1
    assert bound["untouched_relative_residual"] == pytest.approx(
        np.linalg.norm(rhs - a @ achievable) / np.linalg.norm(rhs))


def test_exact_warm_result_does_not_hide_a_seed_that_worsened_the_residual():
    a = sparse.diags([1., 100.], format="csr")
    rhs = np.array([1., 0.])
    model = SimpleNamespace(schema=SimpleNamespace(residual_conditioned=True))
    time_seen = []

    def propose(_, __, ___, *, operator_sha256, global_action, time_step_s):
        assert operator_sha256 == "a" * 64
        time_seen.append(time_step_s)
        return SimpleNamespace(global_seed=np.zeros(2), protected_bypass=np.zeros(2),
                               learned_complement=np.array([.5, .01]))

    model.propose = propose
    carrier = SimpleNamespace(binding=SimpleNamespace(decoder=SimpleNamespace(matrix=a, protected=None)))
    bind = PseBinding(model, carrier, "a" * 64, lambda context: context.parent_fields["Q"])
    context = StepContext("HALF2", 7, 9, "b" * 64, "a" * 64, 1,
                          {"U": np.zeros(2), "Q": np.ones(2), "D": np.ones(2)})
    action = PhysicalPseAction(bind, iterate=lambda load, initial: load / a.diagonal(),
                               compare_corrector=True)
    np.testing.assert_array_equal(action(rhs, context), rhs)
    row, = action.witnesses
    assert time_seen == [2]
    assert row["selected"]["route"] == "WARM_ITERATIVE"
    assert row["seed_gain"]["relative_gain"] < 0
    assert row["matched_deterministic_corrector"]["passed"]
    assert not row["learned_linear"]
