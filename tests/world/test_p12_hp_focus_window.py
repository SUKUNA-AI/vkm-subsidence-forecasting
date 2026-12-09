from collections import Counter
import json

import pytest

from scripts.amhf_p12 import hp_training_window as window
from scripts.amhf_p12.hp_goal_replay import SCHEMA


class Family:
    hp_data = object()

    def __init__(self, group):
        self.group = group
        self.record = dict(split="train", family="B16", operator_id=f"{group+1:064x}")

    def supervised_indices(self):
        return range(10, 40)

    def sample_metadata(self, i):
        prefix = f"{self.group}:"
        return dict(split="train", carrier="B16", operator_sha256=self.record["operator_id"],
                    lineage=f"lineage-{self.group}", dt_s=1, origin="accepted_predictor" if i < 16 else "distributed",
                    parent_id=prefix+str(i//3), recipe_id=prefix+str(i), stage_id=prefix+"s"+str(i),
                    stage="model_1" if i % 3 == 0 else 48, layer="HARD" if i % 3 == 0 else "CORE",
                    complexity="test", direction="test", eligible_for_training=True,
                    readback={"rhs_norm": .5 if i < 20 else 2.},
                    stage_certificate=dict(resolved=True, original_closure_stage_relative=1e-12,
                                           stage_rhs_norm=.1 if i % 2 == 0 else 2.))


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    manifest, checkpoint = tmp_path/"bank.json", tmp_path/"checkpoint.pt"
    manifest.write_text(json.dumps({"schema":window.bank.HP_SCHEMA}))
    checkpoint.write_bytes(b"synthetic checkpoint")
    families = [Family(i) for i in range(3)]
    monkeypatch.setattr(window.bank, "load_family", lambda *a, **k: iter(families))
    monkeypatch.setattr(window, "matches_selected_checkpoint", lambda digest: True)
    return manifest, checkpoint, families


def make_goal_index(inputs, path, extra):
    manifest, _, families = inputs
    entries = []
    for family in families:
        row = family.sample_metadata(11)
        row.update(recipe_index=11, original_closure_stage_relative=1e-12)
        entries.append(dict(operator_id=family.record["operator_id"], selected=1, selected_rows=[row]))
    path.write_text(json.dumps(dict(schema=SCHEMA, status="FOCUS_INDEX_ONLY", bank=window.bank.pin(manifest),
                                    operators=entries, total_selected=3, note=extra)))
    return path, window.bank.pin(path)["sha256"]


def build(inputs, **kwargs):
    manifest, checkpoint, _ = inputs
    options = dict(updates=100, seed=7, batch_size=2, accumulation=1)
    options.update(kwargs)
    return window.build_window(manifest, checkpoint, **options)


def flatten(result):
    return [(batch["loader_group"], i, row) for update in result["window"] for batch in update
            for i, row in zip(batch["indices"], batch["recipes"], strict=True)]


def test_focus_window_resume_and_scope(inputs):
    whole = build(inputs, focus_recipes=24)
    first = build(inputs, focus_recipes=24, updates=2)
    second = build(inputs, focus_recipes=24, previous=first)
    assert first["window"] + second["window"] == whole["window"]
    assert whole["coverage"]["population_scope"] == "FOCUSED_SUBSET"
    assert whole["coverage"]["base_population"] == 24
    assert whole["focus"]["full_bank_recipes"] == 90
    rows = flatten(whole)
    assert len(rows) == len({(g, i) for g, i, _ in rows}) == 24
    assert max(Counter(row["parent_id"] for _, _, row in rows).values()) <= 2
    assert sum(whole["focus"]["window_quota_assigned"].values()) == 24
    assert all(row["recipe_id"] == f"{g}:{i}" for g, i, row in rows)
    assert build(inputs)["coverage"]["population_scope"] == "FULL_BANK"
    with pytest.raises(ValueError):
        build(inputs, focus_recipes=24, cycle=1, previous=first)


def test_focus_filters_empty_groups_without_renumbering_loader(inputs):
    result = build(inputs, focus_recipes=1)
    rows = flatten(result)
    assert len(rows) == 1
    assert rows[0][2]["recipe_id"] == f"{rows[0][0]}:{rows[0][1]}"


def test_goal_index_is_bound_to_resume_and_focus_not_double_weighted(inputs, tmp_path):
    one, sha1 = make_goal_index(inputs, tmp_path/"one.json", "one")
    two, sha2 = make_goal_index(inputs, tmp_path/"two.json", "two")
    first = build(inputs, focus_recipes=24, updates=2, goal_replay=one, goal_replay_sha256=sha1)
    assert first["focus"]["supply"]["goal"]["recipes"] == 3
    with pytest.raises(ValueError):
        build(inputs, focus_recipes=24, previous=first, goal_replay=two, goal_replay_sha256=sha2)
    with pytest.raises(ValueError):
        build(inputs, focus_recipes=24, goal_replay=one, goal_replay_sha256=sha1, replay_percent=10)
    replay = build(inputs, goal_replay=one, goal_replay_sha256=sha1, replay_percent=10)
    assert replay["coverage"]["base_population"] == 90


def test_committed_coverage_drives_next_cycle_without_plan_side_effects(inputs, tmp_path):
    import hashlib
    from scripts.amhf_p12 import hp_coverage as coverage
    from test_p12_hp_coverage import _checkpoint_fixture
    first = build(inputs, focus_recipes=24)
    boundary = _checkpoint_fixture(tmp_path, first, update_start=0,
                                   update_end=len(first["window"]), commit_id="cycle-0")
    path = tmp_path/"ledger.json"
    ledger, _ = coverage.commit_completed_atomic(path, first, **boundary)
    before = path.read_bytes()
    second = build(inputs, focus_recipes=24, cycle=1, coverage_ledger=path,
                   coverage_ledger_sha256=hashlib.sha256(before).hexdigest())
    first_ids = {row["recipe_id"] for update in first["window"] for batch in update for row in batch["recipes"]}
    second_ids = {row["recipe_id"] for update in second["window"] for batch in update for row in batch["recipes"]}
    assert first_ids.isdisjoint(second_ids)
    assert second["focus"]["cross_cycle"]["selected_previously_seen_recipes"] == 0
    assert second["focus"]["cross_cycle"]["selected_new_recipes"] == 24
    assert path.read_bytes() == before
    carried = coverage.new_ledger(second, previous=ledger)
    assert carried["committed"] == ledger["committed"]
    assert carried["planned"]["unique_recipes"] == 24
    assert carried["progress"]["update_offset"] == 0
