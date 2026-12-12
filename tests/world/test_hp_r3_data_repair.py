"""Synthetic-only repair tests. No disk bank, device or optimizer."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.amhf_p12 import hp_plan_binding, hp_r3_data as data, hp_r3_data_sampling as sampling
from scripts.amhf_p12 import hp_r3_repair_plan as repair


def digest(s):
    return sha256(s.encode()).hexdigest()


def stage(group, parent, index, value):
    name = f"op{group}-{parent}-{value}"
    return dict(dict.fromkeys(data.LINK_KEYS, None), operator_id=digest(f"op{group}"), loader=group, idx=index,
                parent_id=digest(f"p{group}-{parent}"), stage=value, stage_id=digest("s" + name),
                recipe_id=digest(name), carrier="B19" if group < 22 else "B14", operator_sha256=digest(f"m{group}"), parent_index=parent,
                state_sha256=digest(f"state{group}"), lineage=f"group{group}", origin="synthetic",
                complexity="test", direction="test", dt_s=1, layer="CORE", focus_tags=[])


def test_partial_pilot_direct_reserve_and_other_operator_deficit(monkeypatch):
    monkeypatch.setattr(sampling, "PILOT", 2)
    a, b = stage(0, 0, 0, 0), stage(0, 1, 1, 0)
    duplicate_parent = stage(0, 1, 2, 4)
    other_operator = stage(1, 2, 2, 4)
    bad = {a["recipe_id"]}
    candidates = [stage(0, 2, 3, "model_1"), duplicate_parent, other_operator]
    with pytest.raises(ValueError, match="Reserve deficit"):
        repair._replace([a, b], candidates, bad)
    reserve = stage(0, 0, 4, 4)
    rows, moves = repair._replace([a, b], candidates + [reserve], bad)
    assert rows == [reserve, b] and not moves


def test_cap_and_multiple_rejections(monkeypatch):
    monkeypatch.setattr(sampling, "PILOT", 2)
    monkeypatch.setattr(sampling, "CAP", 2)
    rows = [stage(0, i % 2, i, 0 if i < 2 else 4) for i in range(4)]
    reserves = [stage(0, p, p+5, 12) for p in (0, 1, 2)]
    bad = {rows[0]["recipe_id"], rows[2]["recipe_id"]}
    patched, moves = repair._replace(rows, rows + reserves, bad)
    assert not moves
    assert not {r["recipe_id"] for r in patched} & bad
    assert len({r["recipe_id"] for r in patched}) == 4
    assert max(Counter(r["parent_id"] for r in patched).values()) == 2


def test_defect_pins_and_reasons(tmp_path):
    parent = digest("plan")
    row = dict(recipe_id=digest("r"), reason="closure")
    for i, recipes in enumerate(([], [row, row], [dict(row, reason=" ")], [dict(row, recipe_id="x")], [row])):
        pin = data._write(tmp_path, f"list{i}", dict(schema=repair.DEFECTS, prepared_sha256=parent, recipes=recipes))
        if i < 4:
            with pytest.raises(ValueError):
                repair._defects(pin, parent)
    with pytest.raises(ValueError, match="PREPARED"):
        repair._defects(pin, digest("another"))
    with pytest.raises(ValueError, match="SHA-256"):
        repair._defects(dict(pin, sha256=digest("another")), parent)


def test_monitor_no_parent_or_model_fallback():
    held = [stage(0, 1, 0, 0), stage(0, 2, 1, 4), stage(0, 1, 2, "model_1")]
    with pytest.raises(ValueError, match="Monitor deficit"):
        repair._monitor_changes(dict(monitor_recipes=held[:1]), held, {held[0]["recipe_id"]})


class SyntheticFamily:
    def __init__(self, record, rows):
        self.record = record
        self.rows = {r["idx"]: r for r in rows}
        self.hp_data = SimpleNamespace(recipe=lambda index: (self.rows[index]["parent_index"], {}, None))

    def supervised_indices(self):
        return self.rows.keys()

    def sample_metadata(self, i):
        return dict(self.rows[i], split="train", eligible_for_training=True,
                    stage_certificate=dict(resolved=True, original_closure_stage_relative=0.0))


@pytest.fixture
def prepared(tmp_path, monkeypatch, request):
    pytest.importorskip("torch")
    monkeypatch.setattr(sampling, "PILOT", 22 * 8)
    monkeypatch.setattr(sampling, "LIMIT", 22 * 24)
    inner, fit, outer, held, selected, failed = [], [], [], [], [], []
    families, records = {}, []
    for g in range(30):
        n = 14 if g < 20 else 8 if g < 22 else 1
        rows = []
        for p in range(n):
            stages = (0, 4, 12, 24, 48, "model_1")
            if g == 0 and getattr(request, "param", None) == "scarce":
                stages = (0, 4, 12, "model_1")
            for value in stages:
                row = stage(g, p, n + len(rows), value)
                rows.append(row)
                if g >= 22:
                    outer.append(row)
                    continue
                inner.append(row)
                if g < 20 and p >= 8:
                    held.append(row)
                    if value == 0:
                        selected.append(row)
                elif value != "model_1":
                    fit.append(row)
        if g < 2:
            failed.append(stage(g, 0, n + len(rows), "local"))
            rows.append(failed[-1])
        op = rows[0]["operator_id"]
        record = dict(operator_id=op, group=f"group{g}", family=rows[0]["carrier"], dt_s=1,
                      parent_tasks=n, tasks=n + len(rows), split="train")
        records.append(record)
        families[op] = SyntheticFamily(record, rows)

    monkeypatch.setattr(data, "_MetadataFamily", lambda root, rec: families[rec["operator_id"]])
    monkeypatch.setattr(data.bank, "validate_split", lambda source: None)
    monkeypatch.setattr(data, "_read_split", lambda *args: (outer, inner, failed, []))
    src = dict(families=records, schema=data.bank.HP_SCHEMA, status="DATA_ONLY", no_field_targets=True,
               selected_layers=["CORE", "EXTENDED", "HARD"], parent_tasks=sum(r["parent_tasks"] for r in records),
               supervised_recipes=sum(r["tasks"]-r["parent_tasks"] for r in records))
    output = tmp_path / "source"
    output.mkdir()
    def write(name, obj):
        return data._write(output, name, obj)

    bank = write("bank", src)
    checkpoint = write("toy", {})
    monkeypatch.setattr(hp_plan_binding, "matches_selected_checkpoint", lambda d: d == checkpoint["sha256"])
    inputs = dict(bank=bank, checkpoint=checkpoint, monitor=write("prev", {}), metadata=write("metadata", {}),
                  recipe_exclusion=write("excluded", dict(recipes=failed)))
    monitor = write("monitor", data._monitor(records, bank["sha256"], selected, fit, outer + held,
                                             {r["recipe_id"] for r in failed}, 5, 6, 7))
    updates = sampling.schedule(fit, 5)
    report = sampling.audit_schedule(fit, updates)
    plan = data._plan(updates, report, inputs, src, monitor, data._counts(fit), dict(seed=5, monitor_seed=6, model_seed=7))
    audit = data.audit_plan(plan, 128)
    audit["alternative_window_audits"] = {str(n): data.audit_plan(plan, n) for n in data.AUDIT_WINDOWS if n != 128}
    return write("PREPARED", dict(schema=data.SCHEMA, status="PLAN_READY_NOT_TRAINING_READY", seed=5,
                 revision=sampling.REVISION, bank=bank, checkpoint=checkpoint, program=write("program", dict(inputs=inputs)),
                 recipe_exclusion=inputs["recipe_exclusion"], monitor=monitor, goal_index=None,
                 training_plan=write("plan", plan), window_audit=write("audit", audit),
                 split_audit=write("split", dict(report, overlaps={})), selected_recipes=sampling.LIMIT,
                 selected_parents=audit["unique_parents"], quota_deficits=audit["quota_deficits"],
                 coverage_ledger=write("ledger", data.hp_coverage.new_ledger(plan)),
                 optimizer_updates=0, actual_presentations_committed=0))


def read(pin):
    return repair._read(pin, "synthetic")


def flatten(plan):
    return [(b["loader_group"], i, r) for u in plan["window"] for b in u
            for i, r in zip(b["indices"], b["recipes"], strict=True)]


def run(tmp_path, source, rejected, name="result"):
    defects = data._write(tmp_path, name + "-defects", dict(schema=repair.DEFECTS, prepared_sha256=source["sha256"],
                          recipes=[dict(recipe_id=rid, reason="synthetic closure") for rid in rejected]))
    return read(repair.repair(prepared=source["path"], prepared_sha256=source["sha256"],
                              defects=defects["path"], defects_sha256=defects["sha256"], output=tmp_path / name))


def test_end_to_end_tail_promotion_exact_local_delta_and_second_pass(prepared, tmp_path):
    original = read(prepared)
    before = flatten(read(original["training_plan"]))
    banned = {before[i][2]["recipe_id"] for i in (0, 1, -1)}
    old_bytes = {p: p.read_bytes() for p in (tmp_path / "source").iterdir()}
    verified = run(tmp_path, prepared, banned)
    result = read(verified["prepared"])
    delta = read(result["repair"])
    after = flatten(read(result["training_plan"]))
    assert all(p.read_bytes() == value for p, value in old_bytes.items())
    assert result["monitor"] == original["monitor"]
    assert verified["requires_rescreen"] and verified["actual_commits"] == 0
    assert delta["moved_from_tail"] == 2 and delta["reserve_count"] == 3
    assert len(delta["train_changes"]) == 5
    assert {i for i in range(len(after)) if before[i] != after[i]} == {x["slot"] for x in delta["train_changes"]}
    assert [r[0] for r in before] == [r[0] for r in after]
    assert len({r["parent_id"] for _, _, r in after[:sampling.PILOT]}) == sampling.PILOT
    assert not banned & {r["recipe_id"] for _, _, r in after}
    for change in delta["train_changes"]:
        donor = change["donor_slot"]
        if donor is not None:
            assert donor >= sampling.PILOT and change["new_id"] == before[donor][2]["recipe_id"]
    next_bad = after[0][2]["recipe_id"]
    second = run(tmp_path, verified["prepared"], [next_bad], "second")
    assert (banned | {next_bad}) <= set(read(second["repair"])["quarantined_ids"])
    assert not read(read(second["prepared"])["coverage_ledger"])["commits"]


def test_monitor_only_one_stage_same_parent(prepared, tmp_path):
    source = read(prepared)
    monitor = read(source["monitor"])
    old = monitor["monitor_recipes"][1]
    result = read(run(tmp_path, prepared, [old["recipe_id"]])["prepared"])
    assert read(result["training_plan"])["window"] == read(source["training_plan"])["window"]
    changed = read(result["monitor"])
    replacement = changed["monitor_recipes"][1]
    assert old["parent_id"] == replacement["parent_id"] and old["recipe_id"] != replacement["recipe_id"]
    changed["monitor_recipes"][1] = old
    assert changed == monitor


def test_unknown_id_and_existing_output_rejected(prepared, tmp_path):
    with pytest.raises(ValueError, match="outside"):
        run(tmp_path, prepared, [digest("foreign")])
    assert not (tmp_path / "result").exists()
    with pytest.raises(FileExistsError):
        repair.repair(prepared=prepared["path"], prepared_sha256=prepared["sha256"],
                      defects=Path("unused"), defects_sha256="", output=tmp_path)



@pytest.mark.parametrize("prepared", ["scarce"], indirect=True)
def test_operator_deficit_does_not_publish_partial_plan(prepared, tmp_path):
    source = read(prepared)
    before = flatten(read(source["training_plan"]))
    rid = next(r["recipe_id"] for g, _, r in before[:sampling.PILOT] if g == 0)
    with pytest.raises(ValueError, match="Reserve deficit for loader 0"):
        run(tmp_path, prepared, [rid])
    assert not (tmp_path / "result").exists()


def test_source_sha_mismatch_stops_before_any_output(prepared, tmp_path):
    with pytest.raises(ValueError, match="source PREPARED SHA-256"):
        run(tmp_path, dict(prepared, sha256=digest("wrong")), [digest("unused")])
    assert not (tmp_path / "result").exists()
