from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from random import Random

import pytest

from scripts.amhf_p12 import hp_coverage as coverage
from scripts.amhf_p12.hp_focus import FocusRecipe, select_focus
from test_p12_hp_focus_window import inputs, build


def _simulate(ledger, plan, *, update_start, update_end, commit_id):
    actual = deepcopy(plan["window"][update_start:update_end])
    return coverage.commit_actual(ledger, plan, update_start=update_start, actual_updates=actual,
                                  commit_id=commit_id)


def _checkpoint_fixture(tmp_path, plan, *, update_start, update_end, commit_id, mutate=None):
    """Small real torch archive of synthetic checkpoint fields; performs zero updates."""
    import torch

    checkpoint = tmp_path / "last.pt"
    plan_path = tmp_path / "TRAINING_PLAN.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    plan_sha = sha256(plan_path.read_bytes()).hexdigest()
    actual = deepcopy(plan["window"][update_start:update_end])
    boundary = coverage.actual_boundary(plan, update_start=update_start, actual_updates=actual,
                                        commit_id=commit_id)
    prefix = [recipe for update in plan["window"][:update_end] for batch in update for recipe in batch["recipes"]]
    data = dict(model={"weight": torch.zeros(1)}, optimizer={}, scheduler={}, rng={},
                run_config=dict(hp_plan_sha256=plan_sha, bank_sha256=plan["bank"]["sha256"],
                                hp_schedule_sha256=plan["coverage"]["schedule_sha256"]),
                hp_plan_cursor=dict(schema=coverage.CURSOR_SCHEMA, plan_sha256=plan_sha,
                                    next_update=update_end, presentations=len(prefix),
                                    unique_parents=len({row["parent_id"] for row in prefix}),
                                    terminal=update_end == len(plan["window"])),
                cursor=dict(completed_steps=plan["coverage"]["offset"] + update_end),
                hp_coverage_boundary=boundary, hp_coverage_actual_updates=deepcopy(actual))
    if mutate is not None:
        mutate(data)
    torch.save(data, checkpoint)
    return dict(update_start=update_start, update_end=update_end, actual_updates=actual, commit_id=commit_id,
                checkpoint_path=checkpoint, checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest(),
                plan_path=plan_path)


def test_planning_does_not_commit_and_exact_resume_is_idempotent(inputs, tmp_path):
    plan = build(inputs, focus_recipes=24)
    ledger = coverage.new_ledger(plan)
    assert ledger["planned"]["scheduled_presentations"] == 24
    assert ledger["committed"]["presentations"] == 0
    assert ledger["progress"]["update_offset"] == 0

    first, receipt = _simulate(ledger, plan, update_start=0, update_end=2,
                                                commit_id="window-0")
    assert ledger["committed"]["presentations"] == 0
    assert receipt["presentations"] == 4
    assert first["committed"]["unique_recipe_count"] == 4
    assert first["committed"]["repeats"] == 0
    assert first["progress"]["cursor"]["update_offset"] == 2
    retry, receipt = _simulate(first, plan, update_start=0, update_end=2,
                                                commit_id="window-0")
    assert retry is first
    assert receipt["status"] == "IDEMPOTENT_RETRY"
    with pytest.raises(ValueError, match="different payload"):
        _simulate(first, plan, update_start=0, update_end=1, commit_id="window-0")
    with pytest.raises(ValueError, match="exact uncommitted"):
        _simulate(first, plan, update_start=0, update_end=2, commit_id="other")

    path = tmp_path/"COVERAGE_LEDGER.json"
    with pytest.raises(ValueError, match="durable checkpoint"):
        coverage.save_atomic(path, first)
    assert not path.exists()
    restored = json.loads(json.dumps(first))
    final, _ = _simulate(restored, plan, update_start=2,
                                          update_end=len(plan["window"]), commit_id="window-1")
    assert final["committed"]["unique_recipe_count"] == 24
    assert final["committed"]["presentations"] == 24
    assert final["progress"]["cursor"] == plan["coverage"]["next_cursor"]
    assert final["committed"]["effective_parent_count"] <= len(final["committed"]["parents"])
    assert set(final["committed"]["categories"]) == {"operators", "origins", "stages", "rare_strata"}


def test_commit_atomic_reloads_and_preserves_old_snapshot_on_failure(inputs, tmp_path, monkeypatch):
    plan = build(inputs, focus_recipes=24)
    path = tmp_path/"ledger.json"
    first_boundary = _checkpoint_fixture(tmp_path, plan, update_start=0, update_end=1, commit_id="one")
    first, receipt = coverage.commit_completed_atomic(path, plan, **first_boundary)
    assert receipt["status"] == "COMMITTED"
    assert receipt["checkpoint_sha256"] == first_boundary["checkpoint_sha256"]
    original = path.read_bytes()
    again, receipt = coverage.commit_completed_atomic(path, plan, **first_boundary)
    assert receipt["status"] == "IDEMPOTENT_RETRY"
    assert again == first and path.read_bytes() == original
    next_boundary = _checkpoint_fixture(tmp_path, plan, update_start=1, update_end=2, commit_id="two")
    with monkeypatch.context() as interrupted:
        interrupted.setattr(coverage.os, "replace", lambda *args: (_ for _ in ()).throw(OSError("interrupted")))
        with pytest.raises(OSError, match="interrupted"):
            coverage.commit_completed_atomic(path, plan, **next_boundary)
    assert path.read_bytes() == original
    assert coverage.load(path)["progress"]["update_offset"] == 1
    final, _ = coverage.commit_completed_atomic(path, plan, **next_boundary)
    assert final["progress"]["update_offset"] == 2


@pytest.mark.parametrize("target,field,value", [
    ("recipe", "recipe_id", "foreign"), ("recipe", "stage_id", "alien"),
    ("recipe", "carrier", "B17"), ("recipe", "operator_sha256", "0" * 64),
    ("recipe", "lineage", "foreign"), ("recipe", "dt_s", 1.0),
    ("recipe", "state_sha256", "0" * 64), ("recipe", "stage", True),
    ("batch", "loader_group", 138), ("batch", "indices", [102, 103]),
    ("batch", "indices", [True, 103]), ("batch", "indices", [102.0, 103]),
])
def test_actual_presentations_must_match_exact_batches_and_metadata(inputs, target, field, value):
    plan = build(inputs, focus_recipes=24)
    ledger = coverage.new_ledger(plan)
    changed = deepcopy(plan["window"][:1])
    batch = changed[0][0]
    row = batch if target == "batch" else batch["recipes"][0]
    row[field] = value
    with pytest.raises(ValueError):
        coverage.commit_actual(ledger, plan, update_start=0, actual_updates=changed, commit_id="bad")


def test_changed_plan_bank_policy_and_missing_metadata_are_rejected(inputs):
    plan = build(inputs, focus_recipes=24)
    ledger = coverage.new_ledger(plan)
    changed = deepcopy(plan)
    changed["bank"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="plan identity"):
        _simulate(ledger, changed, update_start=0, update_end=1, commit_id="bad")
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
        ledger, _ = _simulate(ledger, plan, update_start=offset, update_end=end,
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
        ledger, _ = _simulate(ledger, plan, update_start=offset, update_end=offset+1,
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
    committed, _ = _simulate(ledger, resumed, update_start=0,
                                              update_end=len(resumed['window']), commit_id='resumed')
    assert committed['progress']['cursor'] == whole['coverage']['next_cursor']


def test_strict_identity_includes_full_metadata_counts_offset_and_cursor(inputs):
    whole = build(inputs, focus_recipes=24)
    new = deepcopy(whole)
    new["bank"]["path"] = "different/absolute/path.json"
    assert coverage.plan_identity(new) == coverage.plan_identity(whole)
    mutations = (
        lambda new: new["window"][0][0]["recipes"][0].update(stage_id="different"),
        lambda new: new["coverage"].update(base_seen=10_000),
        lambda new: new["window"][0][0].update(loader_group=55),
    )
    for mutate in mutations:
        new = deepcopy(whole)
        mutate(new)
        assert coverage.plan_identity(new) != coverage.plan_identity(whole)
    new = deepcopy(whole)
    new["scheduled_presentations"] += 1
    with pytest.raises(ValueError, match="presentation count"):
        coverage.plan_identity(new)

    initial = build(inputs, focus_recipes=24, updates=2)
    continued = build(inputs, focus_recipes=24, previous=initial)
    changed = deepcopy(continued)
    changed["incoming_cursor"]["update_offset"] += 1
    with pytest.raises(ValueError, match="incoming or terminal cursor"):
        coverage.plan_identity(changed)
    changed["coverage"]["offset"] += 1
    changed["coverage"]["next_cursor"]["update_offset"] += 1
    assert coverage.plan_identity(changed) != coverage.plan_identity(continued)


def test_empty_legacy_planned_ledger_is_readable_without_migration(inputs, tmp_path):
    plan = build(inputs, focus_recipes=24)
    v2 = coverage.new_ledger(plan)
    old = deepcopy(v2)
    legacy_identity = coverage._legacy_plan_identity(plan)
    del old["identity_revision"]
    old["plan_identity"] = old["planned"]["identity"] = old["plans"][-1]["identity"] = legacy_identity
    source_path = tmp_path / "COVERAGE_LEDGER.json"
    coverage.save_atomic(source_path, old)
    pinned_bytes = source_path.read_bytes()
    restored = coverage.load(source_path)
    assert restored == old and coverage.preferences(restored)["recipe_ids"] == frozenset()
    assert coverage.rebind_empty_ledger(restored, plan) == v2
    assert source_path.read_bytes() == pinned_bytes
    altered = deepcopy(plan)
    altered["window"][0][0]["recipes"][0]["origin"] = "foreign"
    with pytest.raises(ValueError, match="supplied plan"):
        coverage.rebind_empty_ledger(restored, altered)
    simulated, _ = _simulate(v2, plan, update_start=0, update_end=1, commit_id="explicit")
    del simulated["identity_revision"]
    with pytest.raises(ValueError, match="legacy empty"):
        coverage.rebind_empty_ledger(simulated, plan)


@pytest.mark.parametrize("mutate", [
    lambda checkpoint: checkpoint.pop("hp_coverage_boundary"),
    lambda checkpoint: checkpoint["hp_coverage_boundary"].update(payload_sha256="0" * 64),
    lambda checkpoint: checkpoint["hp_coverage_actual_updates"][0][0]["indices"].reverse(),
    lambda checkpoint: checkpoint["cursor"].update(completed_steps=2),
    lambda checkpoint: checkpoint["hp_plan_cursor"].update(next_update=True),
    lambda checkpoint: checkpoint["run_config"].update(hp_plan_sha256="f" * 64),
])
def test_atomic_projection_requires_exact_checkpoint_attestation(inputs, tmp_path, mutate):
    plan = build(inputs, focus_recipes=24)
    output = tmp_path / "runtime-ledger.json"
    boundary = _checkpoint_fixture(tmp_path, plan, update_start=0, update_end=1,
                                    commit_id="one", mutate=mutate)
    with pytest.raises(ValueError, match="exact coverage boundary"):
        coverage.commit_completed_atomic(output, plan, **boundary)
    assert not output.exists()


def test_not_possible_to_project_into_prepared_or_from_wrong_checkpoint_sha(inputs, tmp_path):
    plan = build(inputs, focus_recipes=24)
    options = _checkpoint_fixture(tmp_path, plan, update_start=0, update_end=1, commit_id="one")
    pinned = tmp_path / "COVERAGE_LEDGER.json"
    coverage.save_atomic(pinned, coverage.new_ledger(plan))
    original = pinned.read_bytes()
    with pytest.raises(ValueError, match="separate runtime"):
        coverage.commit_completed_atomic(pinned, plan, **options)
    with pytest.raises(ValueError, match="checkpoint SHA-256"):
        coverage.commit_completed_atomic(tmp_path / "runtime-ledger.json", plan,
                                         **{**options, "checkpoint_sha256": "0"*64})
    assert pinned.read_bytes() == original


def test_repeated_commit_id_cannot_be_rebound_to_another_checkpoint(inputs, tmp_path):
    plan = build(inputs, focus_recipes=24)
    output = tmp_path / "runtime-ledger.json"
    first = _checkpoint_fixture(tmp_path, plan, update_start=0, update_end=1, commit_id="one")
    coverage.commit_completed_atomic(output, plan, **first)
    saved = output.read_bytes()
    second = _checkpoint_fixture(tmp_path, plan, update_start=0, update_end=1, commit_id="one",
                                 mutate=lambda checkpoint: checkpoint["rng"].update(synthetic=1))
    with pytest.raises(ValueError, match="different payload or checkpoint"):
        coverage.commit_completed_atomic(output, plan, **second)
    assert output.read_bytes() == saved
