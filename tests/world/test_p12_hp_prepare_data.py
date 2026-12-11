from copy import deepcopy
import pytest
from scripts.amhf_p12.hp_prepare_data import audit_plan
from test_p12_hp_focus_window import inputs, build


def test_audit_full_plan_windows_and_effective_parents(inputs):
    plan = build(inputs, focus_recipes=24)
    audit = audit_plan(plan, 3)
    assert audit['unique_recipes'] == 24
    assert sum(w['planned_presentations'] for w in audit['windows']) == 24
    assert audit['windows'][-1]['cumulative_unique_recipes'] == 24
    assert audit['max_recipes_per_parent'] <= 2
    assert audit['effective_parent_count'] <= audit['unique_parents']
    assert audit['full_bank_recipes'] == 90
    assert audit['optimizer_updates'] == 0
    first = audit['windows'][0]
    assert first['update_count'] == 3
    assert first['full_update_size'] == 2
    assert sum(first['presentations_per_update'].values()) == 3
    assert first['planned_presentations'] == sum(
        int(size) * count for size, count in first['presentations_per_update'].items())


def test_audit_rejects_partial_and_tampered_plans(inputs):
    partial = build(inputs, focus_recipes=24, updates=1)
    with pytest.raises(ValueError):
        audit_plan(partial, 3)
    plan = build(inputs, focus_recipes=24)
    changed = deepcopy(plan)
    changed['window'][0][0]['recipes'][0]['carrier'] = 'B08'
    with pytest.raises(ValueError):
        audit_plan(changed, 3)
    changed = deepcopy(plan)
    changed['window'][0][0]['recipes'][0]['focus_assignment'] = 'foreign'
    with pytest.raises(ValueError):
        audit_plan(changed, 3)


def test_prepare_writes_one_pinned_plan_and_refuses_overwrite(inputs, tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from scripts.amhf_p12 import hp_prepare_data as prep
    manifest, checkpoint, _ = inputs
    monkeypatch.setattr(prep, 'matches_selected_checkpoint', lambda digest: True)
    from scripts.amhf_p12 import native_bank as bank
    def put(path, data):
        with path.open('x') as out:
            json.dump(data, out, allow_nan=False)
    monkeypatch.setattr(bank, 'put', put, raising=False)
    args = SimpleNamespace(bank=manifest, checkpoint=checkpoint, output=tmp_path/'prepared',
                           bank_sha256=bank.pin(manifest)['sha256'], goal_index=None,
                           goal_index_sha256=None, with_goal=False, goal_per_lane=16,
                           focus_recipes=24, parent_cap=2, window_updates=3, batch_size=2,
                           accumulation=1, seed=7)
    result = prep.prepare(args)
    assert result['status'] == 'PLAN_READY_NOT_TRAINING_READY'
    assert result['selected_recipes'] == 24
    assert result['model_difficulty'] == 'NOT_MEASURED_BY_PREPARATION'
    assert result['training_plan'] == bank.pin(args.output/'TRAINING_PLAN.json')
    assert result == bank.read(args.output/'PREPARED.json')
    with pytest.raises(FileExistsError):
        prep.prepare(args)


def test_prepare_resumes_interrupted_bundle_and_audits_all_window_sizes(inputs, tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from scripts.amhf_p12 import hp_prepare_data as prep
    from scripts.amhf_p12 import native_bank as bank
    manifest, checkpoint, _ = inputs
    monkeypatch.setattr(prep, 'matches_selected_checkpoint', lambda digest: True)
    args = SimpleNamespace(bank=manifest, checkpoint=checkpoint, output=tmp_path/'resumed',
                           bank_sha256=bank.pin(manifest)['sha256'], goal_index=None,
                           goal_index_sha256=None, with_goal=False, goal_per_lane=16,
                           focus_recipes=24, parent_cap=2, window_updates=3, batch_size=2,
                           accumulation=1, seed=7, coverage_ledger=None, coverage_ledger_sha256=None)
    original = prep.build_window
    calls = 0
    def interrupted(*a, **kw):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError('synthetic interruption')
        return original(*a, **kw)
    monkeypatch.setattr(prep, 'build_window', interrupted)
    with pytest.raises(RuntimeError, match='synthetic interruption'):
        prep.prepare(args)
    assert (args.output/'PROGRAM.json').exists()
    assert not (args.output/'PREPARED.json').exists()
    result = prep.prepare(args)
    assert result['status'] == 'PLAN_READY_NOT_TRAINING_READY'
    assert result['actual_presentations_committed'] == 0
    assert result['coverage_ledger']['sha256']
    audit = json.loads((args.output/'WINDOW_AUDIT.json').read_text())
    assert set(audit['alternative_window_audits']) == {'64', '128', '256', '512'}
    ledger = json.loads((args.output/'COVERAGE_LEDGER.json').read_text())
    assert ledger['committed']['presentations'] == 0
    with pytest.raises(FileExistsError):
        prep.prepare(args)


def test_prepare_binds_a_pinned_recipe_exclusion_and_audits_the_trimmed_plan(inputs, tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from scripts.amhf_p12 import hp_prepare_data as prep
    from scripts.amhf_p12 import native_bank as bank
    from test_p12_hp_focus_window import flatten
    manifest, checkpoint, _ = inputs
    monkeypatch.setattr(prep, 'matches_selected_checkpoint', lambda digest: True)
    victim = flatten(build(inputs, focus_recipes=24))[5][2]['recipe_id']
    exclusion = tmp_path / 'EXCLUSION.json'
    exclusion.write_text(json.dumps(dict(schema=prep.EXCLUSION_SCHEMA,
                                         recipes=[dict(recipe_id=victim, reason='FAILS_DEVICE_PACKING')])))

    def arguments(output, **extra):
        values = dict(bank=manifest, checkpoint=checkpoint, output=output,
                      bank_sha256=bank.pin(manifest)['sha256'], goal_index=None, goal_index_sha256=None,
                      with_goal=False, goal_per_lane=16, focus_recipes=24, parent_cap=2, window_updates=3,
                      batch_size=2, accumulation=1, seed=7)
        values.update(extra)
        return SimpleNamespace(**values)

    pin = bank.pin(exclusion)
    result = prep.prepare(arguments(tmp_path / 'trimmed', exclude_recipes=exclusion,
                                    exclude_recipes_sha256=pin['sha256']))
    assert result['status'] == 'PLAN_READY_NOT_TRAINING_READY'
    assert result['selected_recipes'] == 23 and result['recipe_exclusion'] == pin
    plan = bank.read(tmp_path / 'trimmed' / 'TRAINING_PLAN.json')
    assert victim not in {row['recipe_id'] for _, _, row in flatten(plan)}
    assert plan['focus_request']['post_selection_exclusion'] == dict(sha256=pin['sha256'], recipe_ids=[victim])
    assert bank.read(tmp_path / 'trimmed' / 'PROGRAM.json')['recipe_exclusion'] == pin
    with pytest.raises(ValueError):
        prep.prepare(arguments(tmp_path / 'wrong', exclude_recipes=exclusion, exclude_recipes_sha256='0' * 64))
    with pytest.raises(ValueError):
        prep.prepare(arguments(tmp_path / 'half', exclude_recipes=exclusion, exclude_recipes_sha256=None))
    exclusion.write_text(json.dumps(dict(schema=prep.EXCLUSION_SCHEMA, recipes=[dict(recipe_id=victim, reason='')])))
    with pytest.raises(ValueError):
        prep.prepare(arguments(tmp_path / 'unreasoned', exclude_recipes=exclusion,
                               exclude_recipes_sha256=bank.pin(exclusion)['sha256']))
