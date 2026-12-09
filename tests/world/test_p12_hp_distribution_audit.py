import pytest

from scripts.amhf_p12 import hp_distribution_audit as audit
from test_p12_hp_focus_window import inputs, build, make_goal_index


def test_abcd_distribution_audit_has_equal_budget_and_exact_focused_resume(inputs, tmp_path, monkeypatch):
    monkeypatch.setattr(audit, 'matches_selected_checkpoint', lambda digest: True)
    goal, goal_sha = make_goal_index(inputs, tmp_path/'goal.json', 'distribution')
    manifest, checkpoint, _ = inputs
    pinned = build(inputs, focus_recipes=24, goal_replay=goal, goal_replay_sha256=goal_sha)
    result = audit.build_comparison(manifest, checkpoint, goal, goal_sha, budget=24, seed=7,
                                    batch_size=2, accumulation=1, pinned_plan=pinned)
    assert result['focused_goal_reproducibility'] == 'EXACT_RECIPE_ORDER_MATCH'
    assert result['optimizer_updates'] == 0
    assert result['difficulty_aware'].startswith('NOT_RUN')
    assert result['full_bank_recipes'] == 90
    for name, variant in result['variants'].items():
        assert variant['presentations'] == variant['unique_recipes'] == 24
        assert variant['repeats'] == 0
        assert variant['effective_parent_count'] <= variant['unique_parents']
        assert set(variant['local_windows']) == {'64', '256', '512'}
        assert sum(window['presentations'] for window in variant['local_windows']['64']) == 24
        for category in ('origins', 'stages', 'operators', 'lineages', 'rare_strata'):
            for row in variant[category].values():
                assert isinstance(row['count'], int)
                assert row['fraction'] is not None
    assert result['variants']['A_natural']['unique_parents'] < 30
    assert result['variants']['D_focused_goal']['max_presentations_per_parent'] <= 2


def test_distribution_audit_rejects_incomplete_accumulation_budget(inputs, tmp_path, monkeypatch):
    monkeypatch.setattr(audit, 'matches_selected_checkpoint', lambda digest: True)
    goal, goal_sha = make_goal_index(inputs, tmp_path/'goal.json', 'distribution')
    manifest, checkpoint, _ = inputs
    with pytest.raises(ValueError, match='complete physical accumulation'):
        audit.build_comparison(manifest, checkpoint, goal, goal_sha, budget=25, batch_size=2, accumulation=2)
