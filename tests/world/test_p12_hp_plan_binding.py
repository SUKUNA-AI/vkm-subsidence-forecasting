import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.amhf_p12 import hp_plan_binding as binding, hp_prepare_data, native_bank as bank
from test_p12_hp_focus_window import inputs
from test_p12_hp_focus_window import make_goal_index


def _write(path, document):
    path.write_text(json.dumps(document, allow_nan=False), encoding="utf-8")
    return bank.pin(path)


@pytest.fixture
def prepared(inputs, tmp_path, monkeypatch):
    manifest, checkpoint, families = inputs
    goal_index = tmp_path / "goal.json"
    for group, family in enumerate(families):
        family.record.update(group=bank.FAMILY_GROUP["B16"], tasks=40, parent_tasks=10,
                             original_tasks=0, clock_s=0, dt_s=1, solver_stages=bank.SOLVER_STAGES,
                             state={"sha256": f"{group+11:064x}"},
                             matrix={"matrix_digest": family.record["operator_id"]})
        # The synthetic fixture deliberately includes unselected roots.
        old_sample = family.sample_metadata
        def stage(index, read=old_sample, number=group):
            return dict(read(index), parent_id=f"{number}:{index % 10}", state_sha256=f"{number+11:064x}")
        family.sample_metadata = stage
        family.hp_data = SimpleNamespace(recipe=lambda index: (None, {"vector_row": index}, None))
    manifest_doc = dict(schema=bank.HP_SCHEMA, status="DATA_ONLY", no_field_targets=True,
                        families=[family.record for family in families])
    source = _write(manifest, manifest_doc)
    # Round-trip normalizes tuples in the mocked native records like load_family.
    for family, record in zip(families, bank.read(manifest)["families"], strict=True):
        family.record = record
    incumbent = bank.pin(checkpoint)["sha256"]
    for module in (hp_prepare_data, binding):
        monkeypatch.setattr(module, "matches_selected_checkpoint", lambda digest: digest == incumbent)
    # Rebuild the goal index against the actual manifest and stage metadata.
    goal_index, goal_sha256 = make_goal_index(inputs, goal_index, "synthetic")
    args = SimpleNamespace(bank=manifest, checkpoint=checkpoint, output=tmp_path / "prepared",
                           bank_sha256=source["sha256"], goal_index=goal_index, goal_index_sha256=goal_sha256,
                           with_goal=False, goal_per_lane=16, focus_recipes=23, parent_cap=2,
                           window_updates=2, batch_size=2, accumulation=2, seed=7)
    result = hp_prepare_data.prepare(args)
    return args.output / "PREPARED.json", result, families, manifest


def _load(case, **overrides):
    path, receipt, families, manifest = case
    kw = dict(bank_sha256=receipt["bank"]["sha256"], incumbent_sha256=receipt["checkpoint"]["sha256"],
              batch_size=2, accumulation=2, resolve_family=families.__getitem__, bank_path=manifest)
    kw.update(overrides)
    return binding.load_hp_plan(path, bank.pin(path)["sha256"], **kw)


def _amend_plan(case, edit):
    prepared_path, receipt, families, manifest = case
    plan_path = Path(receipt["training_plan"]["path"])
    audit_path = Path(receipt["window_audit"]["path"])
    plan = bank.read(plan_path)
    edit(plan)
    receipt["training_plan"] = _write(plan_path, plan)
    receipt["window_audit"] = _write(audit_path, hp_prepare_data.audit_plan(plan, 2))
    _write(prepared_path, receipt)
    return prepared_path, receipt, families, manifest


def test_bind_and_restore_completed_prefix(prepared):
    plan = _load(prepared)
    audit = bank.read(Path(prepared[1]["window_audit"]["path"]))
    assert len(plan.order) == audit["windows"][-1]["update_end"]
    assert plan.coverage_at(0)["presentations"] == 0
    assert plan.coverage_at(0)["planned_presentations"] == 23
    assert plan.coverage_at(0)["full_bank_recipes"] == 90
    assert plan.coverage_at(0)["full_bank_parents"] == 30
    assert all(10 <= index < 40 for update in plan.order for _, ids in update for index in ids)
    assert any(len(ids) == 1 for update in plan.order for _, ids in update)
    # In-memory advancement cannot change the prior durable checkpoint.
    before = plan.cursor(1)
    after = plan.advance(before)
    assert plan.restore_cursor(before.as_dict()) == before
    assert plan.restore_cursor(after.as_dict()) == after
    assert after.presentations - before.presentations == sum(len(ids) for _, ids in plan.order[1])
    terminal = plan.cursor(len(plan.order))
    assert terminal.terminal and terminal.presentations == 23
    assert plan.coverage_at(terminal.next_update)["unique_parents"] == audit["unique_parents"]
    with pytest.raises(ValueError, match="exhausted"):
        plan.advance(terminal)
    for delta in (dict(plan_sha256="b" * 64), dict(presentations=1), dict(next_update=True),
                  dict(terminal=1), dict(next_update=len(plan.order) + 1)):
        with pytest.raises(ValueError):
            plan.restore_cursor({**terminal.as_dict(), **delta})


@pytest.mark.parametrize("reference", ["training_plan", "window_audit", "goal_index"])
def test_reject_changed_reference_bytes(prepared, reference):
    path = Path(prepared[1][reference]["path"])
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256 differs"):
        _load(prepared)


def test_reject_unpinned_receipt_and_different_runtime_contract(prepared):
    path, receipt, families, _ = prepared
    with pytest.raises(ValueError, match="PREPARED SHA-256"):
        binding.load_hp_plan(path, "0" * 64, bank_sha256=receipt["bank"]["sha256"],
                             incumbent_sha256=receipt["checkpoint"]["sha256"], batch_size=2,
                             accumulation=2, resolve_family=families.__getitem__)
    with pytest.raises(ValueError, match="exact bank"):
        _load(prepared, bank_sha256="0" * 64)
    with pytest.raises(ValueError, match="frozen selected"):
        _load(prepared, incumbent_sha256="0" * 64)
    with pytest.raises(ValueError, match="trainer settings"):
        _load(prepared, accumulation=1)


@pytest.mark.parametrize(("field", "message"), [
    ("index", "ineligible recipe index"),
    ("state_sha256", "native loader identity"),
    ("stage", "native loader identity"),
])
def test_reject_resealed_plan_that_disagrees_with_native_stage(prepared, field, message):
    def edit(plan):
        batch = plan["window"][0][0]
        if field == "index":
            batch["indices"][0] = 0
        elif field == "stage":
            batch["recipes"][0][field] = "model_8"
        else:
            batch["recipes"][0][field] = "9" * 64
    with pytest.raises(ValueError, match=message):
        _load(_amend_plan(prepared, edit))


def test_reject_different_native_group_and_missing_hard_iterate(prepared):
    _, _, families, _ = prepared
    with pytest.raises(ValueError, match="exact TRAIN manifest"):
        _load(prepared, resolve_family=lambda group: families[(group + 1) % len(families)])
    for family in families:
        family.hp_data = SimpleNamespace(recipe=lambda index: (None, {}, None))
    with pytest.raises(ValueError, match="no saved iterate"):
        _load(prepared)


def test_reject_resealed_audit_that_disagrees_with_plan(prepared):
    path, receipt, _, _ = prepared
    audit_path = Path(receipt["window_audit"]["path"])
    audit = bank.read(audit_path)
    audit["windows"][0]["planned_presentations"] += 1
    receipt["window_audit"] = _write(audit_path, audit)
    _write(path, receipt)
    with pytest.raises(ValueError, match="pinned audit"):
        _load(prepared)


def test_bind_and_check_alternative_window_audits(prepared):
    path, receipt, _, _ = prepared
    plan_path = Path(receipt["training_plan"]["path"])
    audit_path = Path(receipt["window_audit"]["path"])
    plan = bank.read(plan_path)
    config = plan["focus"].setdefault("quota_config", {"revision": "hp-focus-r1-quotas/1"})
    receipt["training_plan"] = _write(plan_path, plan)

    def at_size(size):
        summary = hp_prepare_data.audit_plan(plan, size)
        summary.setdefault("quota_config", config)
        return summary

    audit = {**at_size(2), "alternative_window_audits": {str(s): at_size(s) for s in (64, 256, 512)}}
    receipt["window_audit"] = _write(audit_path, audit)
    _write(path, receipt)
    assert _load(prepared).coverage_at(0)["planned_presentations"] == 23

    audit["alternative_window_audits"]["256"]["unique_parents"] += 1
    receipt["window_audit"] = _write(audit_path, audit)
    _write(path, receipt)
    with pytest.raises(ValueError, match="pinned audit"):
        _load(prepared)


def test_native_update_rejects_resealed_oversize_microbatch(prepared):
    def edit(plan):
        left, right = next(update for update in plan["window"] if len(update) == 2)
        left["indices"].extend(right["indices"])
        left["recipes"].extend(right["recipes"])
        right["indices"] = []
        right["recipes"] = []
    with pytest.raises(ValueError, match="fit its batch size"):
        _load(_amend_plan(prepared, edit))
