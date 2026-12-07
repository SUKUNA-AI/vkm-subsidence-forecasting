from collections import Counter

import pytest

from scripts.amhf_p12.sampling import REVISION, WEIGHTS, stratified_epoch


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
