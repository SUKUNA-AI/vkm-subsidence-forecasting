"""Synthetic TRAIN metadata only. No private pins, vectors, model or device."""
from collections import Counter

import pytest

from scripts.amhf_p12 import hp_r3_data as data, hp_r3_data_sampling as sampling


def rows_for(loader, parents, stages=(0, 4, 12, 24, 48, "local")):
    for p in range(parents):
        for i, stage in enumerate(stages):
            yield dict(loader=loader, idx=parents + p * len(stages) + i, carrier=f"family{loader // 2}",
                       parent_id=f"p{loader}-{p}", recipe_id=f"r{loader}-{p}-{i}", stage=stage,
                       focus_tags=["predictor"] if p % 3 == 0 else [])


def test_parent_rounds_cap_alignment_fairness_and_reproducibility(monkeypatch):
    monkeypatch.setattr(sampling, "PILOT", 128)
    rows = [r for g, n in enumerate((80, 80, 80, 2)) for r in rows_for(g, n)]
    updates = sampling.schedule(rows, 42)
    assert updates == sampling.schedule(rows[::-1], 42)
    report = sampling.audit_schedule(rows, updates)
    assert report["prefix"]["family_counts"] == {"family0": 64, "family1": 64}
    assert report["prefix"]["operator_counts"] == {0: 32, 1: 32, 2: 64}
    assert report["full"]["operator_links"] == 4
    assert report["full"]["unique_recipes"] == 1208
    assert report["full"]["max_per_parent"] == 5
    assert report["alignment_loss"] == 2
    assert report["full"]["switches"] < len(updates) // 2
    assert sampling.quotas(updates)["quota_deficits"]["hard"] > 0
    updates[1] = updates[0]
    with pytest.raises(ValueError, match="prefix"):
        sampling.audit_schedule(rows, updates)


def test_reject_short_pilot_and_mixed_groups():
    rows = list(rows_for(0, 8)) + list(rows_for(1, 8))
    with pytest.raises(ValueError, match="pilot"):
        sampling.schedule(rows, 1)
    with pytest.raises(ValueError, match="single-operator"):
        sampling.audit_schedule(rows, [rows[:4] + rows[-4:]])


def test_monitor_excludes_failed_parents_and_model_stages():
    rows = [dict.fromkeys(data.LINK_KEYS, "") | r | {"operator_id": f"op{g}"}
            for g in range(20) for r in rows_for(g, 15, (0, "model_1"))]
    failed = [rows[0], rows[-2]]
    selected, held, rest = data._monitor_selection(rows, failed, 54)
    assert Counter(r["loader"] for r in selected) == {i: 6 for i in range(20)}
    assert all(r["stage"] == 0 for r in selected)
    assert len(held) == 240
    assert not {r["parent_id"] for r in held} & {r["parent_id"] for r in rest + failed}
    for r in rows:
        r["rhs_sha256"] = "shared"
    with pytest.raises(ValueError, match="alias"):
        data._monitor_selection(rows, failed, 54)


def test_closure_is_transitive_without_empty_key_edges():
    rows = [dict.fromkeys(data.LINK_KEYS, None) | dict(operator_id=str(i)) for i in range(4)]
    rows[0]["teacher_sha256"] = rows[1]["teacher_sha256"] = "shared"
    rows[1]["descriptor"] = rows[2]["descriptor"] = "alias"
    assert data.components(rows) == {"0": "0", "1": "0", "2": "0", "3": "3"}
    assert len(data.intersect(rows[:3], rows[3:])) == 12
    assert not any(data.intersect(rows[:3], rows[3:]).values())


def test_native_window_roundtrip_and_pilot_quota(monkeypatch, tmp_path):
    """Check R3 JSON, ledger and audit together on complete small TRAIN updates."""
    import json
    from scripts.amhf_p12 import hp_coverage
    from scripts.amhf_p12.hp_plan_binding import IDENTITY_FIELDS

    monkeypatch.setattr(sampling, "PILOT", 32)
    monkeypatch.setattr(sampling, "LIMIT", 96)
    rows = [dict.fromkeys(IDENTITY_FIELDS, "synthetic") | r | dict(
        operator_id=f"op{g}", stage_id=r["recipe_id"], dt_s=1)
        for g in (0, 1) for r in rows_for(g, 20)]
    seeds = dict(seed=5, model_seed=6, monitor_seed=7)
    bank = dict(sha256="a" * 64)
    eligibility = data._counts(rows)
    monitor = data._write(tmp_path, "monitor", dict(
        schema=data.MONITOR_SCHEMA, status="PINNED_FIT_ALL_LINKS_METADATA", source_split="train",
        source_view="combined", snapshot_sha256=bank["sha256"], sampler_seed=5, model_seed=6, monitor_seed=7,
        fit_parent_count=40, fit_eligible_stage_count=len(rows), fit_operator_links=2,
        fit_excluded_parents=[dict(operator_id="op0", parent_id="held")],
        monitor_recipes=[dict(operator_id="op0", parent_id="held", carrier="family0")], monitor_count=1))
    updates = sampling.schedule(rows, 5)
    plan = data._plan(updates, sampling.audit_schedule(rows, updates),
                      dict(bank=bank, checkpoint=dict(sha256="b" * 64)),
                      dict(supervised_recipes=len(rows), parent_tasks=40), monitor, eligibility, seeds)
    restored = json.loads(json.dumps(plan))
    audit = data.audit_plan(restored, 4)
    assert audit["unique_recipes"] == 96
    assert sum(audit["quota_assigned"].values()) == 96
    assert all(w["full_updates"] == 4 for w in audit["windows"])
    for u in restored["window"]:
        assert len(u) == 4 and len({b["loader_group"] for b in u}) == 1
        assert all(len(b["indices"]) == len(b["recipes"]) == 2 for b in u)
    ledger = hp_coverage.new_ledger(restored)
    assert ledger["plan_identity"] == hp_coverage.plan_identity(plan)
    assert not ledger["commits"]
    for start, end in ((0, 4), (4, 12)):
        ledger, receipt = hp_coverage.commit_actual(
            ledger, restored, update_start=start, actual_updates=restored["window"][start:end],
            commit_id=f"toy-{start}")
        assert receipt["status"] == "SIMULATED_ACTUAL" and not receipt["repeats"]
    assert ledger["progress"]["cursor"] == plan["coverage"]["next_cursor"]
    target = next(u for u in restored["window"] if u[0]["loader_group"] == 0)
    target[0]["recipes"][0]["parent_id"] = "held"
    with pytest.raises(ValueError, match="monitor exclusion"):
        data.audit_plan(restored, 4)
