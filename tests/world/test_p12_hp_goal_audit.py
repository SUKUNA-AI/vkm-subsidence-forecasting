from copy import deepcopy

from scripts.amhf_p12.hp_coverage import save_atomic
from scripts.amhf_p12.hp_goal_audit import audit
from scripts.amhf_p12.hp_goal_replay import SCHEMA, scan_family
from test_p12_hp_goal_replay import Family


def test_goal_audit_repeat_and_previous_format(tmp_path):
    operator = scan_family(Family(), 2)
    document = dict(schema=SCHEMA, status='FOCUS_INDEX_ONLY', bank={'sha256': 'a'*64},
                    per_lane=2, operators=[operator], total_selected=operator['selected'])
    current, repeat, previous = tmp_path/'current.json', tmp_path/'repeat.json', tmp_path/'previous.json'
    save_atomic(current, document)
    save_atomic(repeat, document)
    old = deepcopy(document)
    del old['operators'][0]['materialized_score_distributions']
    del old['operators'][0]['selected_parent_count']
    save_atomic(previous, old)
    result = audit(current, repeat, previous)
    assert result['summary']['selected'] == 2
    assert result['summary']['materialized_classical'] == 1
    assert result['summary']['materialized_learned'] == 1
    assert result['summary']['full_materialized_distributions']
    assert result['repeat']['status'] == 'BYTE_IDENTICAL'
    assert result['previous_format_selection_unchanged']


def test_goal_audit_rejects_unexpected_current_hash(tmp_path):
    import hashlib
    import pytest

    operator = scan_family(Family(), 2)
    document = dict(schema=SCHEMA, status='FOCUS_INDEX_ONLY', bank={'sha256': 'a'*64},
                    per_lane=2, operators=[operator], total_selected=operator['selected'])
    current = tmp_path/'current.json'
    save_atomic(current, document)
    digest = hashlib.sha256(current.read_bytes()).hexdigest()

    assert audit(current, expected_sha256=digest)['goal_index']['sha256'] == digest
    with pytest.raises(ValueError, match='expected SHA-256'):
        audit(current, expected_sha256='0'*64)
