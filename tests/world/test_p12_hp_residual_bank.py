import numpy as np
import pytest
from scipy import sparse

from scripts.amhf_p12.hp_hard_bank import _selected_parents
from scripts.amhf_p12.hp_predictors import _archived_factor_sets
from scripts.amhf_p12.hp_residuals import _action_transition, _qualified_target, _train_only


def test_rejected_raw_action_cannot_advance_native_iterate():
    matrix = sparse.diags([2., 4.], format="csr")
    rhs = np.array([4., 8.])
    start = np.zeros(2)
    teacher = np.array([2., 2.])
    protected = np.zeros((2, 0))

    rejected, proof = _action_transition(matrix, rhs, start, teacher, protected,
                                         np.array([-1., 0.]), np.array([0., -1.]))
    assert rejected is None
    assert proof["reason"] == "UNCHANGED_SEED"
    np.testing.assert_array_equal(start, [0., 0.])

    candidate, proof = _action_transition(matrix, rhs, start, teacher, protected,
                                          np.array([1., 0.]), np.array([0., 1.]))
    np.testing.assert_allclose(candidate, teacher, atol=1e-14)
    assert proof["gain"]["accepted"]


def test_independent_stage_target_is_distinct_from_parent_delta():
    matrix = sparse.diags([1., 2.], format="csr")
    rhs = np.array([1., 1.])
    iterate = np.array([1. - 1e-9, 0.5])
    residual = rhs - matrix @ iterate
    parent_teacher = np.array([1. - 1e-14, 0.5])

    target, delta = _qualified_target(matrix, rhs, residual, parent_teacher, iterate, None)
    assert target is None
    assert delta["closure_stage_relative"] >= 1e-10
    target, proof = _qualified_target(matrix, rhs, residual, parent_teacher, iterate,
                                      lambda v: v / matrix.diagonal())
    assert proof["target_route"] == "independent_fp64_solve"
    assert proof["closure_stage_relative"] == 0.
    np.testing.assert_array_equal(matrix @ target, residual)


@pytest.mark.parametrize("name", ["B08", "B20", "B23"])
def test_protected_families_cannot_generate_frozen_stages(name):
    with pytest.raises(ValueError, match="TRAIN"):
        _train_only(dict(family=name, split="train", clock_s=1))


def test_train_sampler_covers_rare_origins_reproducibly():
    class Family:
        record = {"parent_tasks": 11}

        @staticmethod
        def sample_metadata(index):
            return dict(split="train", layer="CORE", origin="predictor" if index == 10 else "distributed")

    first = _selected_parents(Family(), 51, 4)
    assert first == _selected_parents(Family(), 51, 4)
    assert len(set(first)) == 4 and 10 in first[:2]


def test_archive_rejects_named_factors_for_mixed_durations(tmp_path):
    with pytest.raises(ValueError, match="uniform"):
        _archived_factor_sets(dict(factors={"FULL": {}, "HALF": {}}),
                              [{"clock_s": 200, "parent_clock_s": 0},
                               {"clock_s": 500, "parent_clock_s": 200}],
                              "B13", tmp_path)


def test_train_sampler_skips_prior_stable_ids_and_accepts_explicit_extended_contexts():
    class Family:
        record = {"parent_tasks": 4}

        @staticmethod
        def sample_metadata(index):
            return dict(split="train", layer="CORE" if index == 0 else "EXTENDED",
                        parent_id=f"{index:064x}", origin="distributed")

    with pytest.raises(ValueError, match="selected source layers"):
        _selected_parents(Family(), 51, 4)
    surviving = _selected_parents(Family(), 51, 4, layers=("CORE", "EXTENDED"), excluded={"0" * 64})
    assert sorted(surviving) == [1, 2, 3]
