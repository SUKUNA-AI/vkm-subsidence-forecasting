"""Small synthetic complete audits for capacity-limited R3 rebuilds."""
from collections import Counter
import json
from pathlib import Path

import pytest

from scripts.amhf_p12 import hp_r3_data as data, hp_r3_data_rebuild as builder
from scripts.amhf_p12 import hp_r3_data_refill as refill, hp_r3_data_sampling as sampling
from test_hp_r3_data_repair import prepared, stage, read, flatten, digest


def audit_files(root, inputs, rows, bounds):
    eligible = Counter()
    path = root / "audit.jsonl"
    with path.open("x", encoding="utf-8") as f:
        for r in rows:
            value = bounds[r["recipe_id"]]
            eligible[r["parent_id"]] += value < 1e-10
            f.write(json.dumps([r["recipe_id"], value, r["parent_id"], str(r["stage"]),
                                r["carrier"], r["dt_s"], r["idx"]]) + "\n")
    pin = data.bank.pin(path)
    data._write(root, "PROGRAM", dict(limit=1e-10, bank=inputs["bank"], rows=inputs["metadata"], output=path.name))
    data._write(root, "RESULT", dict(rows=len(rows), bad=sum(x >= 1e-10 for x in bounds.values()),
                                    hash=pin["sha256"], capped_before_monitor=sum(min(v, 5) for v in eligible.values())))
    return pin


def run(root, source, pin, screens):
    return read(builder.rebuild(prepared=source["path"], prepared_sha256=source["sha256"],
                                parent_audit=pin["path"], parent_audit_sha256=pin["sha256"],
                                rejections=[(p["path"], p["sha256"]) for p in screens], output=root))


def test_dynamic_rebuild_full_binding_and_cumulative_rescreen(prepared, tmp_path):
    old = read(prepared)
    inputs = read(old["program"])["inputs"]
    native = [r for r in data._read_split()[1] if builder._eligible(r)]
    original = flatten(read(old["training_plan"]))
    monitor = read(old["monitor"])["monitor_recipes"]
    bad_pilot, bad_monitor = original[0][2], monitor[1]
    # Keep exactly two eligible stages per parent, favor a specified replacement.
    bounds, winners = {}, {}
    for parent in {r["parent_id"] for r in native}:
        pool = [r for r in native if r["parent_id"] == parent]
        chosen = next(r for r in [x[2] for x in original[:sampling.PILOT]] + monitor if r["parent_id"] == parent)
        rest = [r for r in pool if r["recipe_id"] != chosen["recipe_id"]]
        for r in pool:
            bounds[r["recipe_id"]] = 1e-10
        bounds[rest[0]["recipe_id"]] = 5e-12
        if parent in {bad_pilot["parent_id"], bad_monitor["parent_id"]}:
            bounds[rest[1]["recipe_id"]] = 2e-14
            winners[parent] = rest[1]["recipe_id"]
        else:
            bounds[chosen["recipe_id"]] = 3e-12
    pin = audit_files(tmp_path, inputs, native, bounds)
    second_bad = original[1][2]["recipe_id"]
    screen = data._write(tmp_path, "rejections", dict(plan_sha256=old["training_plan"]["sha256"],
                         rows=[dict(recipe_id=r, reason="stage residual") for r in [second_bad, bad_pilot["recipe_id"]]]))
    verify = run(tmp_path / "new", prepared, pin, [screen])
    result = read(verify["prepared"])
    filters = read(result["parent_filter"])
    rows = flatten(read(result["training_plan"]))
    assert len(rows) == 22 * 16 - 8 < sampling.LIMIT
    assert len(rows) == len({r["recipe_id"] for _, _, r in rows}) == result["scheduled_updates"] * 8
    assert result["fit_eligibility"]["recipes"] == 2 * 22 * 8 - 1
    assert filters["overlap"] == 1 and filters["screen_rejected"] == 2
    assert not {r["recipe_id"] for _, _, r in rows} & set(filters["rejected_ids"])
    assert rows[2:sampling.PILOT] == original[2:sampling.PILOT]
    assert rows[0][2]["recipe_id"] == winners[bad_pilot["parent_id"]]
    new_mon = read(result["monitor"])["monitor_recipes"]
    assert new_mon[1]["recipe_id"] == winners[bad_monitor["parent_id"]]
    assert new_mon[:1] + new_mon[2:] == monitor[:1] + monitor[2:]
    assert verify["requires_rescreen"] and verify["actual_commits"] == 0
    assert not read(result["coverage_ledger"])["commits"]
    extra = data._write(tmp_path, "more", dict(plan_sha256=result["training_plan"]["sha256"],
                        rows=[dict(recipe_id=rows[3][2]["recipe_id"], reason="new defect")]))
    again = run(tmp_path / "again", verify["prepared"], pin, [extra])
    assert set(filters["rejected_ids"]) < set(read(again["parent_filter"])["rejected_ids"])
    assert read(again["prepared"])["r3_prefix"]["passes"]


@pytest.mark.parametrize("failure", ["missing", "duplicate", "identity", "nonfinite", "negative", "wrong_hash"])
def test_parent_audit_requires_exact_coverage(tmp_path, failure):
    rows = [stage(0, i, i, 4) for i in range(2)]
    inputs = dict(bank=dict(sha256=digest("b")), metadata=dict(sha256=digest("m")))
    values = {r["recipe_id"]: 1e-11 for r in rows}
    if failure == "nonfinite":
        values[rows[0]["recipe_id"]] = float("nan")
    if failure == "negative":
        values[rows[0]["recipe_id"]] = -1
    source = rows[:1] if failure == "missing" else rows + rows[:1] if failure == "duplicate" else rows
    pin = audit_files(tmp_path, inputs, source, values)
    if failure == "identity":
        rows[1]["idx"] += 1
    if failure == "wrong_hash":
        pin["sha256"] = digest("wrong")
    with pytest.raises(ValueError):
        builder.parent_bounds(pin, inputs, rows)


def test_wrong_screen_plan_or_foreign_stage(tmp_path):
    pin = data._write(tmp_path, "screen", dict(plan_sha256=digest("plan"),
                      rows=[dict(recipe_id=digest("r"), reason="stage")]))
    with pytest.raises(ValueError, match="lineage"):
        builder._screen([pin], {digest("other")}, {digest("r")})
    with pytest.raises(ValueError, match="Foreign"):
        builder._screen([pin], {digest("plan")}, set())


def test_exhausted_monitor_parent_avoids_pilot_and_closes_alias():
    rows = [dict(stage(0, i, i, 0), relative_upper=i * 1e-13) for i in range(5)]
    rows[2]["descriptor"] = rows[4]["descriptor"] = "alias"
    allowed = {r["recipe_id"]: r for r in rows[1:]}
    selected, closed = refill.monitor_slots([rows[0]], [rows[1]], rows, allowed)
    assert selected == [rows[3]]
    selected, closed = refill.monitor_slots([rows[0]], [rows[1], rows[3]], rows, allowed)
    assert selected == [rows[2]] and closed == {rows[2]["parent_id"], rows[4]["parent_id"]}
    with pytest.raises(ValueError, match="Monitor deficit"):
        refill.monitor_slots([rows[0]], [], rows, {})


def test_pilot_shortage_reallocates_minimum_whole_groups(monkeypatch):
    monkeypatch.setattr(sampling, "PILOT", 24)
    rows = [dict(stage(g, i, i, 0), relative_upper=1e-12) for g in range(2) for i in range(16)]
    prefix = rows[:24]
    usable = rows[6:]
    updates, report = refill.schedule(usable, prefix, 1)
    assert updates[1:] == [prefix[8:16], prefix[16:24]]
    assert report["prefix"]["passes"] and report["full"]["presentations"] == 24
    with pytest.raises(ValueError, match="pilot"):
        refill.schedule(rows[9:], prefix, 1)
