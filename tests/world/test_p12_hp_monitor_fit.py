from copy import deepcopy
from hashlib import sha256
import json
from types import SimpleNamespace

import pytest

from scripts.amhf_p12 import hp_prepare_data as prep
from scripts.amhf_p12 import hp_training_window as window
from scripts.amhf_p12.hp_goal_replay import SCHEMA as GOAL_SCHEMA


class FixtureFamily:
    def __init__(self, record):
        self.record = record
        self.parents = [f"{record['family']}/{index}" for index in range(3)]
        self.hp_data = SimpleNamespace(
            parent_by_id={parent: i for i, parent in enumerate(self.parents)},
            parents=[(dict(parent_id=parent), None) for parent in self.parents],
            recipe=lambda index: ((index - 3) // 2, None, None),
        )

    def supervised_indices(self):
        return range(3, 9)

    def sample_metadata(self, index):
        name = self.record["family"]
        parent = self.parents[(index - 3) // 2]
        return dict(split="train", carrier=name, lineage=name, operator_sha256=self.record["operator_id"], dt_s=1,
                    parent_id=parent, recipe_id=f"{name}/r{index}", stage_id=f"{name}/s{index}",
                    stage=48, layer="CORE", origin="goal" if index == 5 else "distributed",
                    complexity="test", direction="test", readback={"rhs_norm": 1.},
                    eligible_for_training=True, stage_certificate=dict(
                        resolved=True, original_closure_stage_relative=1e-12, stage_rhs_norm=1.))


@pytest.fixture
def monitored(tmp_path, monkeypatch):
    source, checkpoint, monitor = (tmp_path / name for name in ("source.json", "selected.pt", "monitor.json"))
    records = [dict(operator_id=f"{i:064x}", family=name, split="train", parent_tasks=3, tasks=9)
               for i, name in enumerate(("B16", "B17"), start=1)]
    source.write_text(json.dumps(dict(schema=window.bank.HP_SCHEMA, status="DATA_ONLY", no_field_targets=True,
                                      parent_tasks=6, supervised_recipes=12, families=records)))
    checkpoint.write_bytes(b"fixture")
    bank_sha = window.bank.pin(source)["sha256"]
    excluded = dict(operator_id=records[0]["operator_id"], parent_id="B16/0")
    artifact = dict(schema=window.MONITOR_SCHEMA, status="PINNED_FIT_ALL_LINKS_METADATA", snapshot_sha256=bank_sha,
                    source_split="train", source_view="combined", monitor_seed=11, model_seed=12, sampler_seed=13,
                    monitor_count=1, monitor_recipes=[dict(excluded, carrier="B16")],
                    fit_excluded_parents=[excluded], fit_parent_count=5, fit_eligible_stage_count=10, fit_operator_links=2,
                    fit_bindings=[dict(operator_id=row["operator_id"], fit_parents=i, fit_eligible_stages=2*i)
                                  for i, row in enumerate(records, start=2)])
    monitor.write_text(json.dumps(artifact))
    for module in (window, prep):
        monkeypatch.setattr(module, "matches_selected_checkpoint", lambda digest: True)
    monkeypatch.setattr(window.bank, "validate_split", lambda document: None)
    monkeypatch.setattr(window, "_MetadataFamily", lambda root, record: FixtureFamily(record))

    def unexpected_native_load(*args, **kwargs):
        pytest.fail("The monitored fit adapter must use shard metadata only")

    monkeypatch.setattr(window.bank, "load_family", unexpected_native_load)
    return SimpleNamespace(source=source, checkpoint=checkpoint, monitor=monitor, artifact=artifact,
                           records=records, bank_sha=bank_sha, monitor_sha=sha256(monitor.read_bytes()).hexdigest())


def build(inputs, **options):
    return window.build_window(inputs.source, inputs.checkpoint, updates=10, seed=13, batch_size=2, accumulation=1,
                               focus_recipes=10, monitor=inputs.monitor, monitor_sha256=inputs.monitor_sha, **options)


def all_rows(plan):
    return [row for update in plan["window"] for batch in update for row in batch["recipes"]]


def test_exclude_every_stage_keep_full_bank_denominators_and_goal_mask(monitored):
    plan = build(monitored)
    rows = all_rows(plan)
    assert len(rows) == 10 and all(row["parent_id"] != "B16/0" for row in rows)
    assert all(not row["goal_qualified"] and "goal" not in row["focus_tags"] for row in rows)
    audit = prep.audit_plan(plan, 3)
    assert audit["full_bank_recipes"] == 12 and audit["full_bank_parents"] == 6
    assert audit["fit_eligibility"] == dict(parents=5, recipes=10, operator_links=2)
    assert audit["first_4096"] == dict(presentations=10, operator_links=2, unique_parents=5, passes=False)
    tampered = deepcopy(plan)
    all_rows(tampered)[0].update(monitored.artifact["fit_excluded_parents"][0])
    with pytest.raises(ValueError):
        prep.audit_plan(tampered, 3)


def test_existing_goal_index_cannot_reintroduce_withheld_parent(monitored, tmp_path):
    entries = []
    for group, record in enumerate(monitored.records):
        index = 3 if group == 0 else 5
        stage = FixtureFamily(record).sample_metadata(index)
        stage.update(recipe_index=index, original_closure_stage_relative=1e-12)
        entries.append(dict(operator_id=record["operator_id"], selected=1, selected_rows=[stage]))
    goal = tmp_path / "goal.json"
    goal.write_text(json.dumps(dict(schema=GOAL_SCHEMA, status="FOCUS_INDEX_ONLY", total_selected=2,
                                    bank={"sha256": monitored.bank_sha}, operators=entries)))
    plan = build(monitored, goal_replay=goal, goal_replay_sha256=sha256(goal.read_bytes()).hexdigest())
    assert {row["recipe_id"] for row in all_rows(plan) if row["goal_qualified"]} == {"B17/r5"}
    prep.audit_plan(plan, 3)


def test_monitor_pin_change_and_goal_mining_fail_before_preparation(monitored, tmp_path):
    args = SimpleNamespace(bank=monitored.source, checkpoint=monitored.checkpoint, output=tmp_path / "output",
                           bank_sha256=monitored.bank_sha, seed=13, monitor=monitored.monitor,
                           monitor_sha256=monitored.monitor_sha, with_goal=True)
    with pytest.raises(ValueError, match="existing pinned goal index"):
        prep.prepare(args)
    assert not args.output.exists()
    monitored.monitor.write_text("{}")
    with pytest.raises(ValueError, match="Monitor artifact SHA-256 changed"):
        build(monitored)
