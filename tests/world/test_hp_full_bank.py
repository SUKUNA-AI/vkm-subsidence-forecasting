import json

import pytest

from scripts.amhf_p12 import hp_full_bank as bank


def recipes(group, count, stages):
    return [
        dict(loader=group, lineage=f"lineage-{group % 2}", idx=parent * stages + stage,
             parent_id=f"{group}/{parent}", recipe_id=f"{group}/{parent}/{stage}",
             origin="classic" if parent % 2 else "spectral", stage=stage,
             complexity="rhs", direction="benchmark")
        for parent in range(count) for stage in range(stages)
    ]


def test_full_capacity_no_repeats_and_parent_rounds():
    rows = recipes(0, 17, 3) + recipes(1, 16, 2) + recipes(2, 2, 2)
    scheduled, omitted = bank.schedule(rows, 31, [])
    assert (scheduled, omitted) == bank.schedule(list(reversed(rows)), 31, [])
    assert len(scheduled) == 10
    assert len(omitted) == 7
    assert len({r["recipe_id"] for u in scheduled for r in u}) == 80
    assert all(len(u) == 8 and len({r["loader"] for r in u}) == 1 for u in scheduled)
    assert len({r["parent_id"] for u in scheduled[:4] for r in u}) == 32
    assert {r["parent_id"] for u in scheduled for r in u} == {
        r["parent_id"] for r in rows if r["loader"] != 2
    }


def test_calibration_keeps_native_order_and_readback_binds_parents(tmp_path):
    rows = recipes(0, 17, 2) + recipes(2, 16, 3)
    prefix = [list(reversed(rows[::2][:8]))]
    schedule, omitted = bank.schedule(rows, 31, prefix)
    assert schedule[0] == prefix[0]
    assert len(omitted) == 2

    path = tmp_path / "BANK.json"
    document = dict(schema=bank.SCHEMA, updates=bank._encode(schedule))
    path.write_text(json.dumps(document), encoding="utf-8")
    decoded = bank.load(path)
    assert all(len(update) == 4 and all(len(micro["indices"]) == 2 for micro in update) for update in decoded)
    assert [
        (batch["loader"], index, recipe, parent)
        for update in decoded for batch in update
        for index, recipe, parent in zip(batch["indices"], batch["recipes"], batch["parents"], strict=True)
    ] == [(r["loader"], r["idx"], r["recipe_id"], r["parent_id"]) for u in schedule for r in u]

    document["updates"][1][2][0] = document["updates"][0][2][0]
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="repeated"):
        bank.load(path)


def test_invalid_prefix_does_not_spend_parent_capacity():
    rows = recipes(0, 16, 2)
    with pytest.raises(ValueError, match="calibration prefix"):
        bank.schedule(rows, 31, [[rows[0]] * 8])
    with pytest.raises(ValueError, match="calibration prefix"):
        bank.schedule(rows, 31, [rows[:7] + [dict(rows[7], parent_id="foreign")]])
