import numpy as np
import pytest
from scipy.sparse import csr_matrix

from scripts.amhf_p12.hp_difficulty import oracle_metrics, evaluate_action, choose_probes


def test_exact_amplitude_and_span_oracle():
    a = csr_matrix(np.diag([2., 4.]))
    r = np.array([1., 1.])
    out = oracle_metrics(a, r, np.array([1., 0.]), np.array([0., .5]))
    assert out['raw_algebraic_stage_ratio'] == pytest.approx(1.)
    assert out['diagnostic_cone_stage_ratio'] == pytest.approx(0., abs=1e-14)
    assert out['diagnostic_span_stage_ratio'] == pytest.approx(0., abs=1e-14)
    assert out['resolved_rank'] == 2
    assert out['action_amplitude_ratio'] == pytest.approx(2.)
    assert out['residual_action_cosine'] == pytest.approx(1.)


def test_negative_direction_and_zero_modes():
    a = np.eye(2)
    r = np.array([1., 0.])
    out = oracle_metrics(a, r, -r, np.zeros(2))
    assert out['raw_algebraic_stage_ratio'] == pytest.approx(2.)
    assert out['diagnostic_cone_stage_ratio'] == pytest.approx(1.)
    assert out['diagnostic_span_stage_ratio'] == pytest.approx(0.)
    assert out['resolved_rank'] == 1
    zero = oracle_metrics(a, r, np.zeros(2), np.zeros(2))
    assert zero['resolved_rank'] == 0
    assert zero['residual_action_cosine'] is None
    with pytest.raises(ValueError):
        oracle_metrics(a, np.zeros(2), r, r)


def test_evaluate_outgoing_distinguishes_guard_rejection_and_goal():
    a = np.diag([2., 4.])
    b, d = np.array([2., 4.]), np.ones(2)
    x, f, c = np.array([.5, 0.]), np.array([.5, 0.]), np.array([0., 1.])
    out = evaluate_action(a, b, d, x, f, c, np.eye(2), lambda: (None, {'reason':'REJECTED'}))
    assert out['raw_stage_ratio'] == pytest.approx(0.)
    assert out['guarded_stage_ratio'] == pytest.approx(1.)
    assert out['guard_accepted'] is False
    assert out['raw_goal_abs'] == [0., 0.]
    assert out['guarded_goal_abs'] == [.5, 1.]
    assert out['guarded_parent_ratio'] == pytest.approx(np.sqrt(17./20.))
    accepted = evaluate_action(a, b, d, x, f, c, np.eye(2), lambda: (d, {'reason':'IMPROVED'}))
    assert accepted['guarded_stage_ratio'] == pytest.approx(0.)
    with pytest.raises(ValueError):
        evaluate_action(a, b, d+.1, x, f, c, np.eye(2), lambda: (d, {'reason':'IMPROVED'}))


def test_probe_plan_distinct_parents_and_protected_rejection():
    class Family:
        carrier = 'B16'
        def supervised_indices(self):
            return range(12)
        def sample_metadata(self, i):
            return dict(split='train', carrier=self.carrier, stage='model_1' if i%2 else 4,
                        origin='accepted_predictor' if i<4 else 'distributed', parent_id=f'p{i//2}',
                        eligible_for_training=True, readback={'rhs_norm':2.},
                        stage_certificate=dict(resolved=True, original_closure_stage_relative=0., stage_rhs_norm=.1))
    family = Family()
    selected, report = choose_probes(family, 8, 3)
    assert len(selected) == 6 == len({i//2 for i in selected})
    assert report['shortfall'] == 2
    assert choose_probes(family, 8, 3) == (selected, report)
    family.carrier = 'B20'
    with pytest.raises(ValueError):
        choose_probes(family, 8, 3)
