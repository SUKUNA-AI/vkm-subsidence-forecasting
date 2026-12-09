from collections import Counter
from copy import deepcopy
import json
from random import Random

import pytest

from scripts.amhf_p12 import hp_coverage as coverage
from scripts.amhf_p12.hp_focus import FocusRecipe, select_focus
from test_p12_hp_focus_window import inputs, build


def test_planning_does_not_commit_and_exact_resume_is_idempotent(inputs, tmp_path):
    plan = build(inputs, focus_recipes=24)
    ledger = coverage.new_ledger(plan)
    assert ledger["planned"]["scheduled_presentations"] == 24
    assert ledger["committed"]["presentations"] == 0
    assert ledger["progress"]["update_offset"] == 0

    first, receipt = coverage.commit_completed(ledger, plan, update_start=0, update_end=2,
                                                commit_id="window-0")
    assert ledger["committed"]["presentations"] == 0
    assert receipt["presentations"] == 4
    assert first["committed"]["unique_recipe_count"] == 4
    assert first["committed"]["repeats"] == 0
    assert first["progress"]["cursor"]["update_offset"] == 2
    retry, receipt = coverage.commit_completed(first, plan, update_start=0, update_end=2,
                                                commit_id="window-0")
    assert retry is first
    assert receipt["status"] == "IDEMPOTENT_RETRY"
    with pytest.raises(ValueError, match="different payload"):
        coverage.commit_completed(first, plan, update_start=0, update_end=1, commit_id="window-0")
    with pytest.raises(ValueError, match="exact uncommitted"):
        coverage.commit_completed(first, plan, update_start=0, update_end=2, commit_id="other")

    path = tmp_path/"COVERAGE_LEDGER.json"
    coverage.save_atomic(path, first)
    restored = coverage.load(path)
    final, _ = coverage.commit_completed(restored, plan, update_start=2,
                                          update_end=len(plan["window"]), commit_id="window-1")
    assert final["committed"]["unique_recipe_count"] == 24
    assert final["committed"]["presentations"] == 24
    assert final["progress"]["cursor"] == plan["coverage"]["next_cursor"]
    assert final["committed"]["effective_parent_count"] <= len(final["committed"]["parents"])
    assert set(final["committed"]["categories"]) == {"operators", "origins", "stages", "rare_strata"}


def test_commit_atomic_reloads_and_preserves_old_snapshot_on_failure(inputs, tmp_path, monkeypatch):
    plan = build(inputs, focus_recipes=24)
    path = tmp_path/"ledger.json"
    first, receipt = coverage.commit_completed_atomic(path, plan, update_start=0, update_end=1,
                                                       commit_id="one")
    assert receipt["status"] == "COMMITTED"
    original = path.read_bytes()
    again, receipt = coverage.commit_completed_atomic(path, plan, update_start=0, update_end=1,
                                                       commit_id="one")
    assert receipt["status"] == "IDEMPOTENT_RETRY"
    assert again == first and path.read_bytes() == original
    monkeypatch.setattr(coverage.os, "replace", lambda *args: (_ for _ in ()).throw(OSError("interrupted")))
    with pytest.raises(OSError, match="interrupted"):
        coverage.commit_completed_atomic(path, plan, update_start=1, update_end=2, commit_id="two")
    assert path.read_bytes() == original
    assert coverage.load(path)["progress"]["update_offset"] == 1


def test_actual_presentations_must_match_plan(inputs):
    plan = build(inputs, focus_recipes=24)
    ledger = coverage.new_ledger(plan)
    changed = deepcopy(plan["window"][:1])
    changed[0][0]["recipes"][0]["recipe_id"] = "foreign"
    with pytest.raises(ValueError, match="Actual presentations differ"):
        coverage.commit_actual(ledger, plan, update_start=0, actual_updates=changed, commit_id="bad")


def test_changed_plan_bank_policy_and_missing_metadata_are_rejected(inputs):
    plan = build(inputs, focus_recipes=24)
    ledger = coverage.new_ledger(plan)
    changed = deepcopy(plan)
    changed["bank"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="plan identity"):
        coverage.commit_completed(ledger, changed, update_start=0, update_end=1, commit_id="bad")
    with pytest.raises(ValueError, match="changed bank or policy"):
        coverage.new_ledger(plan, previous=dict(ledger, policy=dict(ledger["policy"], revision="other")))
    for key in ("recipe_id", "parent_id", "operator_id", "origin", "stage_id"):
        changed = deepcopy(plan)
        del changed["window"][0][0]["recipes"][0][key]
        with pytest.raises(ValueError, match="missing required"):
            coverage.new_ledger(changed)
    changed = deepcopy(plan)
    changed["window"][0][0]["recipes"][0]["carrier"] = "B08"
    with pytest.raises(ValueError, match="protected"):
        coverage.new_ledger(changed)


def test_commit_counters_match_reference_under_partitioned_random_commits(inputs):
    plan = build(inputs, focus_recipes=24)
    rows = [row for update in plan["window"] for batch in update for row in batch["recipes"]]
    rng = Random(712)
    ledger = coverage.new_ledger(plan)
    offset = 0
    serial = 0
    while offset < len(plan["window"]):
        end = min(len(plan["window"]), offset + rng.randint(1, 3))
        ledger, _ = coverage.commit_completed(ledger, plan, update_start=offset, update_end=end,
                                               commit_id=f"commit-{serial}")
        serial += 1
        offset = end
    actual = ledger["committed"]
    assert actual["presentations"] == len(rows)
    assert actual["unique_recipe_count"] == len({row["recipe_id"] for row in rows})
    assert actual["parents"] == dict(Counter(row["parent_id"] for row in rows))
    assert actual["repeats"] == len(rows) - actual["unique_recipe_count"]
    expected = len(rows) ** 2 / sum(n*n for n in actual["parents"].values())
    assert actual["effective_parent_count"] == pytest.approx(expected)
    assert len(ledger["commits"]) == serial


def focused_rows():
    return [FocusRecipe(0, i, f"p{i//2}", ("predictor",) if i < 6 else (), recipe_id=f"r{i}")
            for i in range(12)]


def test_focus_prefers_unseen_and_supports_full_no_repeat_across_cycles():
    rows = focused_rows()
    seen = set()
    parents = Counter()
    selected_all = []
    for cycle in range(4):
        pref = dict(recipe_ids=frozenset(seen), parent_counts=parents, max_recipe_repeats=0,
                    parent_presentation_cap=None, deficit_policy=coverage.DEFICIT_POLICY)
        selected, report = select_focus(rows, 3, seed=4, cycle=cycle, parent_cap=1, coverage=pref)
        assert len(selected) == 3
        chosen = [row for row in rows if (row.group, row.index) in selected]
        assert not seen & {row.recipe_id for row in chosen}
        seen.update(row.recipe_id for row in chosen)
        parents.update(row.parent_id for row in chosen)
        selected_all.extend(chosen)
        assert report["cross_cycle"]["selected_previously_seen_recipes"] == 0
    assert len(selected_all) == len({row.recipe_id for row in selected_all}) == len(rows)
    pref = dict(recipe_ids=frozenset(seen), parent_counts=parents, max_recipe_repeats=0,
                parent_presentation_cap=None, deficit_policy=coverage.DEFICIT_POLICY)
    selected, report = select_focus(rows, 3, seed=4, cycle=4, parent_cap=1, coverage=pref)
    assert not selected
    assert report["shortfall"] == 3
    assert report["cross_cycle"]["exhausted_unseen_recipes"] == len(rows)


def test_focus_cross_cycle_parent_cap_has_explicit_deficit_not_repeats():
    rows = focused_rows()
    pref = dict(recipe_ids=frozenset(), parent_counts={row.parent_id: 2 for row in rows},
                max_recipe_repeats=0, parent_presentation_cap=2,
                deficit_policy=coverage.DEFICIT_POLICY)
    selected, report = select_focus(rows, 4, seed=1, parent_cap=2, coverage=pref)
    assert not selected
    assert report["shortfall"] == 4
    assert report["cross_cycle"]["parent_presentation_cap"] == 2


def test_ledger_size_is_bound_by_ids_and_commits_not_presentation_log(inputs):
    plan = build(inputs, focus_recipes=24)
    ledger = coverage.new_ledger(plan)
    for offset in range(len(plan["window"])):
        ledger, _ = coverage.commit_completed(ledger, plan, update_start=offset, update_end=offset+1,
                                               commit_id=f"c{offset}")
    encoded = json.dumps(ledger)
    assert len(ledger["commits"]) == len(plan["window"])
    assert len(ledger["committed"]["unique_recipes"]) == 24
    assert "presentations_log" not in ledger
    assert len(encoded) < 200_000


def test_partial_window_commit_preserves_global_sampler_cursor(inputs):
    whole = build(inputs, focus_recipes=24)
    first = build(inputs, focus_recipes=24, updates=2)
    resumed = build(inputs, focus_recipes=24, previous=first)
    ledger = coverage.new_ledger(resumed)
    assert ledger['progress']['update_offset'] == 0
    assert ledger['progress']['cursor'] == first['coverage']['next_cursor']
    committed, _ = coverage.commit_completed(ledger, resumed, update_start=0,
                                              update_end=len(resumed['window']), commit_id='resumed')
    assert committed['progress']['cursor'] == whole['coverage']['next_cursor']
