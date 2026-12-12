"""Synthetic tests for the sibling audit module. No private inputs needed."""
import pytest
from scripts.amhf_b08_cpu import audit_plan_cpu as audit


def batch(text):
    return dict(loader_group=0, indices=[ord(k) for k in text],
                recipes=[dict(recipe_id=k, carrier="T", dt_s=1) for k in text])


def test_delete_and_compact_without_reordering():
    old = audit.flatten([[batch("ab"), batch("cd")], [batch("e")]])
    new = audit.flatten([[batch("a"), batch("cd")], [batch("e")]])
    delta, rows = audit.compare(old, new, {"b"}, 0)
    assert rows[1]["deleted"] and rows[1]["c_position"] is None
    assert delta["survivors"]["raw_moved"] == 3
    assert delta["survivors"]["filtered_moved"] == delta["pair_inversions"] == 0
    assert delta["survivors"]["batch_raw_peers"] == 1
    assert delta["survivors"]["batch_filtered_peers"] == 0
    assert delta["step_nested_changed"] == 0


def test_reorder_same_peers():
    old = audit.flatten([[batch("ab")]])
    new = audit.flatten([[batch("ba")]])
    diff, _ = audit.compare(old, new, set(), 1)
    assert diff["survivors"]["batch_filtered_order"] == 2
    assert diff["survivors"]["batch_filtered_peers"] == 0
    assert diff["pair_inversions"] == 1 and diff["step_nested_changed"] == 1


def test_regroup_same_order():
    old = audit.flatten([[batch("a"), batch("bc")], [batch("de")]])
    new = audit.flatten([[batch("ab"), batch("c")], [batch("de")]])
    diff, _ = audit.compare(old, new, set(), 1)
    assert diff["step_nested_changed"] == 1
    assert diff["survivors"]["batch_filtered_peers"] == 3
    assert diff["survivors"]["step_filtered_peers"] == 0


def test_fail_closed():
    with pytest.raises(ValueError):
        audit.flatten([[batch("aa")]])
    with pytest.raises(ValueError):
        audit.compare(audit.flatten([[batch("a")]]), audit.flatten([[batch("b")]]), {"a"}, 0)
    denied = batch("a")
    denied["recipes"][0]["carrier"] = sorted(audit.DENY)[0]
    with pytest.raises(ValueError):
        audit.flatten([[denied]])


def row(name):
    return {k: name for k in audit.LINK_KEYS}


@pytest.mark.parametrize("shared", audit.LINK_KEYS[1:])
def test_transitive_closure(shared):
    a, b, c, d = map(row, "abcd")
    b[shared] = a[shared]
    c["lineage" if shared != "lineage" else "parent_id"] = b["lineage" if shared != "lineage" else "parent_id"]
    comp = audit.components([c, d, b, a])
    assert comp["a"] == comp["b"] == comp["c"] != comp["d"]


def test_quarantine_and_exclusion():
    data = {k: row(k) for k in "abcde"}
    data["b"]["operator_sha256"] = "a"
    data["c"]["lineage"] = "m"
    _, train, check, dev = audit.split(data, [row("m")], {"e"})
    assert len(train) == 2 and len(check) == len(dev) == 1
    assert data["c"]["strict"] == "quarantine" and data["e"]["strict"] == "excluded_precision"
    data["d"]["state_sha256"] = "m"
    with pytest.raises(ValueError):
        audit.split(data, [row("m")], {"e"})


def test_commit_corruption():
    group = [batch("ab")]
    plan = dict(window=[group], coverage=dict(schedule_sha256="schedule"))
    identity = audit.digest(dict(identity_revision=2, plan=plan))
    edge = dict(commit_id="pin:0:1", update_start=0, update_end=1, plan_identity=identity)
    boundary = dict(edge, schema="vkm.amhf.hp-coverage-boundary/1")
    commit = dict(edge, cursor=dict(schedule_sha256="schedule", update_offset=1),
                  checkpoint_plan_sha256="pin", status="COMMITTED", new_recipes=2, presentations=2,
                  payload_sha256=audit.digest(dict(boundary=boundary, actual_updates=[group])))
    ledger = dict(plan_identity=identity, commits=[commit])
    assert audit.verify_commits(plan, "pin", ledger, 1) == identity
    commit["payload_sha256"] = "altered"
    with pytest.raises(ValueError):
        audit.verify_commits(plan, "pin", ledger, 1)


def test_norm_threshold_and_goal():
    assert audit.tags(dict(origin="goal", rhs_norm=1), 1, False) == []
    assert audit.tags(dict(origin="interface", rhs_norm=0.1), 0.2, True) == [
        "small_parent", "small_stage", "hard", "interface_krylov"]
