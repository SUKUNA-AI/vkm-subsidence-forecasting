from collections import Counter
from hashlib import sha256
import json

import pytest

from scripts.amhf_p12.sampling import REVISION, STAGE_REVISION, WEIGHTS, load_teacher_admission, stratified_epoch


def test_stratified_prefix_is_balanced_and_complete():
    labels = [kind for label in ("physical_residual", "force_space", "spectral_motion",
                                "manufactured", "hard_boundary") for kind in [label] * 100]
    schedule, state = stratified_epoch([labels, labels], 12, 4, 2, 1, burst_updates=5)
    assert schedule == stratified_epoch([labels, labels], 12, 4, 2, 1, burst_updates=5)[0]
    assert schedule != stratified_epoch([labels, labels], 12, 5, 2, 1, burst_updates=5)[0]
    assert state["revision"] == REVISION
    for group in range(2):
        ids = [index for update in schedule for owner, batch in update if owner == group for index in batch]
        assert sorted(ids) == list(range(len(labels)))
        counts = Counter(index // 100 for index in ids[:100])
        assert [counts[index] for index in range(len(WEIGHTS))] == list(WEIGHTS.values())
    for update in schedule:
        assert len({group for group, _ in update}) == 1


def test_unknown_strata_and_empty_group_fail_closed():
    with pytest.raises(ValueError, match="Unknown native task stratum"):
        stratified_epoch([["unbound"]], 12, 4, 2, 1)
    with pytest.raises(ValueError, match="operator groups"):
        stratified_epoch([[]], 12, 4, 2, 1)


def test_stage_load_strata_visit_each_residual_and_balance_the_prefix():
    stages = ("protected", "global", "local", 0, 4, 12, 24, 48)
    labels = [(stage, kind) for kind in ("accepted_predictor", "prescribed_force", "spectral_motion")
              for _ in range(21) for stage in stages]
    indices = [index for index in range(len(labels)) if index // len(stages) % 4 != 0]
    eligible = [labels[index] for index in indices]
    options = dict(burst_updates=3, eligible_indices=[indices], revision=STAGE_REVISION)
    updates, state = stratified_epoch([eligible], 12, 4, 2, 1, **options)
    assert (updates, state) == stratified_epoch([eligible], 12, 4, 2, 1, **options)
    actual = [index for update in updates for _, batch in update for index in batch]
    assert sorted(actual) == indices
    assert Counter(labels[index][0] for index in actual[:16]) == dict.fromkeys(stages, 2)
    assert state["stage_load_per_operator"][0]["protected"] == {
        "mechanical": 15, "force": 16, "spectral": 16,
    }


def test_strict_teacher_mask_and_original_indices_are_bound(tmp_path):
    rows = [{"family": "B06", "dt_s": 1, "matrix_digest": "operator", "total_parents": 3,
             "strict_parent_indices": [0, 2]}]
    path = tmp_path / "teacher.json"
    path.write_text(json.dumps({"threshold": 1e-10, "comparison": "strictly_less_than",
                               "bank": {"sha256": "bank"}, "results": rows}), encoding="utf-8")
    expected = sha256(path.read_bytes()).hexdigest()
    assert load_teacher_admission(path, expected, "bank") == {("B06", 1, "operator"): (3, {0, 2})}
    with pytest.raises(ValueError, match="matching bank"):
        load_teacher_admission(path, expected, "other")
    order, _ = stratified_epoch([["force_space", "physical_residual"]], 12, 4, 2, 1,
                                eligible_indices=[[123, 771]])
    assert set(order[0][0][1]) == {123, 771}
