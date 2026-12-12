"""Repair pinned DATA-R1 slots, never re-sample a window or certify mechanics.

Use --prepared PATH --prepared-sha256 SHA --defects PATH --defects-sha256 SHA
--output NEW_DIRECTORY. Defects JSON: {"schema":"amhf.r3.recipe-defects/1",
"prepared_sha256":"...", "recipes":[{"recipe_id":"...", "reason":"..."}]}.
Only a successful VERIFY.json completes a CPU preparation. Re-screen the result.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

from scripts.amhf_p12 import hp_coverage, hp_r3_data as data, hp_r3_data_sampling as sampling
from scripts.amhf_p12 import native_bank as bank
from scripts.amhf_p12.hp_plan_binding import IDENTITY_FIELDS, _read_pinned
from scripts.amhf_p12.hp_prepare_data import AUDIT_WINDOWS, audit_plan

DEFECTS = "amhf.r3.recipe-defects/1"
REVISION = "amhf.r3.plan-repair/1"


def _read(pin, label):
    return _read_pinned(pin["path"], pin["sha256"], label)


def _defects(pin, prepared_sha256):
    doc = _read(pin, "defects")
    if (doc.get("schema") != DEFECTS or doc.get("prepared_sha256") != prepared_sha256
            or not isinstance(doc.get("recipes"), list) or not doc["recipes"]):
        raise ValueError("Expected nonempty R3 defects bound to the exact PREPARED SHA-256")
    reasons = {}
    for item in doc["recipes"]:
        if (not isinstance(item, dict) or not isinstance(item.get("recipe_id"), str)
                or not re.fullmatch("[0-9a-f]{64}", item["recipe_id"]) or item["recipe_id"] in reasons
                or not isinstance(item.get("reason"), str) or not item["reason"].strip()):
            raise ValueError("Each defect needs a unique recipe SHA-256 and a reason")
        reasons[item["recipe_id"]] = item["reason"]
    return reasons


def _groups(rows):
    return [rows[i:i+sampling.WIDTH] for i in range(0, len(rows), sampling.WIDTH)]


def _slots(plan, fit):
    eligible = {r["recipe_id"]: r for r in fit}
    rows = []
    for update in plan["window"]:
        for batch in update:
            for index, recipe in zip(batch["indices"], batch["recipes"], strict=True):
                row = eligible.get(recipe["recipe_id"])
                if (row is None or row["idx"] != index or row["loader"] != batch["loader_group"]
                        or row["focus_tags"] != recipe["focus_tags"]):
                    raise ValueError("Input slot is not in the native R3 fit population")
                rows.append(row)
    if len(rows) != sampling.LIMIT:
        raise ValueError("Only a complete R3 schedule can be repaired")
    sampling.audit_schedule(fit, _groups(rows))
    return rows


def _key(row):
    return row["loader"], row["operator_id"]


def _eligible(row):
    return (row["stage"] in bank.SOLVER_STAGES and type(row["stage"]) in (str, int)
            and row["carrier"] not in data.PROTECTED_TRAIN_CARRIERS)


def _replace(rows, fit, banned):
    """Move good tail rows first. Moving one does not spend a parent-cap slot."""
    pilot = sampling.PILOT
    holes = {i for i, r in enumerate(rows) if r["recipe_id"] in banned}
    survivors = [r for i, r in enumerate(rows) if i not in holes]
    counts = Counter(r["parent_id"] for r in survivors)
    seen = {r["parent_id"] for i, r in enumerate(rows[:pilot]) if i not in holes}
    original = {r["recipe_id"] for r in rows}
    reserve, tail = defaultdict(list), defaultdict(list)
    for row in fit:
        if _eligible(row) and row["recipe_id"] not in original and row["recipe_id"] not in banned:
            reserve[_key(row)].append(row)
    for i in range(pilot, len(rows)):
        if i not in holes and _eligible(rows[i]):
            tail[_key(rows[i])].append(i)

    patched = list(rows)
    moved = {}
    for i in sorted(holes):
        if i >= pilot:
            break
        old = rows[i]
        donor = min((j for j in tail[_key(old)] if rows[j]["parent_id"] not in seen),
                    key=lambda j: (rows[j]["parent_id"] != old["parent_id"],
                                   rows[j]["stage"] != old["stage"], j), default=None)
        if donor is not None:
            moved[i] = donor
            patched[i] = rows[donor]
            seen.add(patched[i]["parent_id"])

    # Pilot holes without a donor have first claim on still-unseen reserve parents.
    # Donor moves merely transfer a presentation, so only fresh reserve rows count.
    used = set()
    for i in sorted(holes.difference(moved).union(moved.values())):
        old = rows[i]
        start = i - i % sampling.WIDTH
        mates = {patched[j]["parent_id"] for j in range(start, min(start + sampling.WIDTH, len(rows))) if j != i}
        pair = {patched[j]["parent_id"] for j in range(i - i % sampling.BATCH,
                                                      min(i - i % sampling.BATCH + sampling.BATCH, len(rows)))
                if j != i}
        available = (r for r in reserve[_key(old)] if r["recipe_id"] not in used
                     and counts[r["parent_id"]] < sampling.CAP and (i >= pilot or r["parent_id"] not in seen))
        row = min(available, key=lambda r: (r["parent_id"] in pair, r["parent_id"] in mates,
                                           r["parent_id"] != old["parent_id"], counts[r["parent_id"]],
                                           r["stage"] != old["stage"], r["idx"]), default=None)
        if row is None:
            raise ValueError(f"Reserve deficit for loader {old['loader']} at slot {i}, pilot={i < pilot}")
        patched[i] = row
        counts[row["parent_id"]] += 1
        used.add(row["recipe_id"])
        if i < pilot:
            seen.add(row["parent_id"])
    if (len(used) != len(holes) or len(seen) != pilot
            or any(r["recipe_id"] in banned for r in patched)):
        raise ValueError("Incomplete R3 replacement")
    return patched, moved


def _monitor_changes(monitor, held, banned):
    changes = []
    for i, old in enumerate(monitor["monitor_recipes"]):
        if old["recipe_id"] not in banned:
            continue
        candidate = min((r for r in held if _eligible(r) and r["operator_id"] == old["operator_id"]
                         and r["parent_id"] == old["parent_id"] and r["recipe_id"] not in banned),
                        key=lambda r: sampling.rank(monitor["monitor_seed"], r["recipe_id"]), default=None)
        if candidate is None:
            raise ValueError(f"Monitor deficit at row {i} within the same operator and held parent")
        new = dict(old, **{k: candidate[k] for k in IDENTITY_FIELDS},
                   recipe_index=candidate["idx"], parent_index=candidate["parent_index"])
        monitor["monitor_recipes"][i] = new
        changes.append(dict(row=i, operator_id=old["operator_id"], parent_id=old["parent_id"],
                            old_id=old["recipe_id"], new_id=new["recipe_id"], recipe_index=new["recipe_index"]))
    return changes


def _patch_window(plan, before, after, moved):
    """Only replace affected indices and records. Never relabel other quota assignments."""
    changes = []
    assigned, tags = Counter(), Counter()
    for i, (old, row) in enumerate(zip(before, after, strict=True)):
        step, offset = divmod(i, sampling.WIDTH)
        micro, lane = divmod(offset, sampling.BATCH)
        batch = plan["window"][step][micro]
        recipe = batch["recipes"][lane]
        if old["recipe_id"] != row["recipe_id"]:
            if _key(old) != _key(row):
                raise ValueError("Repair cannot move an operator boundary")
            assignment = recipe["focus_assignment"]
            if assignment not in row["focus_tags"]:
                assignment = "base"
            recipe = dict({k: row[k] for k in (*IDENTITY_FIELDS, "operator_id", "focus_tags")},
                          goal_qualified=False, focus_assignment=assignment)
            batch["indices"][lane] = row["idx"]
            batch["recipes"][lane] = recipe
            changes.append(dict(slot=i, update=step, micro=micro, lane=lane, loader_group=row["loader"],
                                old_id=old["recipe_id"], new_id=row["recipe_id"], old_index=old["idx"],
                                new_index=row["idx"], donor_slot=moved.get(i)))
        assigned[recipe["focus_assignment"]] += 1
        tags.update(recipe["focus_tags"])
    focus = plan["focus"]
    targets = focus["quota_requested"]
    focus.update(quota_assigned={k: assigned[k] for k in targets}, tag_counts=dict(tags),
                 quota_deficits={k: max(0, n-assigned[k]) for k, n in targets.items()},
                 selected_parents=len({r["parent_id"] for r in after}),
                 max_selected_per_parent=max(Counter(r["parent_id"] for r in after).values()))
    return changes



def _population(inputs, families, monitor):
    previous = _read(inputs["monitor"], "R2C monitor")
    quarantine = _read(inputs["recipe_exclusion"], "R2C exclusions")
    failed = {r["recipe_id"] for r in quarantine["recipes"]}
    outer, inner, rejected, prior = data._read_split(inputs["metadata"]["path"], families, previous, failed)
    roots = {r["parent_id"] for r in monitor["monitor_recipes"]}
    held = [r for r in inner if r["parent_id"] in roots]
    fit = [r for r in inner if r["parent_id"] not in roots and _eligible(r)]
    excluded = {(r["operator_id"], r["parent_id"]) for r in monitor["fit_excluded_parents"]}
    if (excluded != {(r["operator_id"], r["parent_id"]) for r in outer + prior + held}
            or set(monitor["excluded_recipe_ids"]) != failed
            or any(data.intersect(outer, inner + rejected + prior).values())
            or any(data.intersect(held, fit, data.LINK_KEYS[5:]).values())):
        raise ValueError("R3 outer, previous or monitor split changed")
    return fit, held, outer, prior, failed


def _repin(plan, monitor_pin, repair_pin):
    plan["monitor"] = monitor_pin
    plan["repair"] = repair_pin
    coverage = plan["coverage"]
    digest = sha256(json.dumps([REVISION, coverage["schedule_sha256"], repair_pin["sha256"],
                                monitor_pin["sha256"]], separators=(",", ":")).encode()).hexdigest()
    coverage["schedule_sha256"] = coverage["next_cursor"]["schedule_sha256"] = digest


def _validate_pins(pins):
    for name, pin in pins.items():
        if bank.pin(Path(pin["path"])) != pin:
            raise ValueError("Changed repair input " + name)


def repair(*, prepared, prepared_sha256, defects, defects_sha256, output):
    """Emit new immutable plan files after validating all deficits in memory."""
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    old_pin = dict(path=str(Path(prepared).resolve()), sha256=prepared_sha256)
    defect_pin = dict(path=str(Path(defects).resolve()), sha256=defects_sha256)
    old = _read(old_pin, "source PREPARED")
    reasons = _defects(defect_pin, prepared_sha256)
    if (old.get("revision") != sampling.REVISION or old["status"] != "PLAN_READY_NOT_TRAINING_READY"
            or old["selected_recipes"] != sampling.LIMIT or old["actual_presentations_committed"] != 0):
        raise ValueError("Repair requires a full uncommitted R3 preparation")
    program = _read(old["program"], "R3 program")
    inputs = program["inputs"]
    pins = dict(inputs, prepared=old_pin, defects=defect_pin)
    pins.update({f"r3_{k}": old[k] for k in ("program", "training_plan", "window_audit", "monitor",
                                             "coverage_ledger", "split_audit", "repair") if k in old})
    if any(old[k] != inputs[k] for k in ("bank", "checkpoint", "recipe_exclusion")):
        raise ValueError("R3 inputs differ from the original DATA-R1 binding")
    _validate_pins(pins)
    records = data._records(_read(old["bank"], "R3 bank"))
    families = [data._MetadataFamily(Path(old["bank"]["path"]).parent, r) for r in records]
    data.verify(old_pin, families, output / "source-check")
    plan = _read(old["training_plan"], "R3 plan")
    monitor = _read(old["monitor"], "R3 monitor")
    split = _read(old["split_audit"], "split audit")
    if plan["monitor"] != old["monitor"] or plan.get("repair") != old.get("repair"):
        raise ValueError("Source plan references differ from PREPARED")
    fit, held, outer, prior, failed = _population(inputs, families, monitor)
    before = _slots(plan, fit)
    monitor_ids = {r["recipe_id"] for r in monitor["monitor_recipes"]}
    present = monitor_ids | {r["recipe_id"] for r in before}
    if not reasons.keys() <= present:
        raise ValueError("Defects name recipes outside this exact plan and monitor")
    if "repair" in old:
        failed.update(_read(old["repair"], "previous repair")["quarantined_ids"])
    if failed & present:
        raise ValueError("An existing quarantine is violated by the source plan")
    banned = failed.union(reasons)
    patched, moved = _replace(before, fit, banned)
    monitor_changes = _monitor_changes(monitor, held, banned)
    available = [r for r in fit if r["recipe_id"] not in banned]
    report = sampling.audit_schedule(available, _groups(patched))
    changes = _patch_window(plan, before, patched, moved)
    expected = reasons.keys() | {before[j]["recipe_id"] for j in moved.values()}
    if ({r["old_id"] for r in changes + monitor_changes} != expected
            or any(r["new_id"] in banned for r in changes + monitor_changes)):
        raise ValueError("Unexpected repair delta")
    split.update(report)
    split["overlaps"].update(outer_plan=data.intersect(outer, patched), monitor_plan=data.intersect(held, patched),
                             previous_monitor_plan=data.intersect(prior, patched))
    split.update(excluded_recipe_ids=sorted(banned), repair_available=data._counts(available))
    # Fit eligibility in the original monitor describes the fixed parent split.
    # Per-screen quarantine is separate, preserving that monitor's exact bytes.
    _validate_pins(pins)
    output.mkdir(parents=True, exist_ok=False)
    monitor_pin = data._write(output, "MONITOR", monitor) if monitor_changes else old["monitor"]
    receipt = dict(schema=REVISION, source_prepared=old_pin, defects=defect_pin, reasons=reasons,
                   quarantined_ids=sorted(banned), monitor=monitor_pin, monitor_changes=monitor_changes,
                   train_changes=changes, index_base=0, moved_from_tail=len(moved),
                   reserve_count=len(changes)-len(moved), optimizer_updates=0,
                   screening="NOT_RUN", requires_rescreen=True)
    repair_pin = data._write(output, "REPAIR", receipt)
    _repin(plan, monitor_pin, repair_pin)
    audit = audit_plan(plan, 128)
    audit["alternative_window_audits"] = {str(n): audit_plan(plan, n) for n in AUDIT_WINDOWS if n != 128}
    ledger = hp_coverage.new_ledger(plan)
    result = dict(old, repair=repair_pin, monitor=monitor_pin, selected_parents=audit["unique_parents"],
                  first_4096=audit["first_4096"], r3_prefix=report["prefix"], quota_deficits=audit["quota_deficits"],
                  training_plan=data._write(output, "TRAINING_PLAN", plan),
                  coverage_ledger=data._write(output, "COVERAGE_LEDGER", ledger),
                  split_audit=data._write(output, "SPLIT_AUDIT", split),
                  window_audit=data._write(output, "WINDOW_AUDIT", audit))
    pin = data._write(output, "PREPARED", result)
    del plan, fit, before, patched, available, held, prior
    verification = data.verify(pin, families, output / "runtime")
    _validate_pins(pins)
    return data._write(output, "VERIFY", dict(verification, repair=repair_pin, requires_rescreen=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared", "defects", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("prepared", "defects"):
        parser.add_argument("--" + name + "-sha256", required=True)
    print(json.dumps(repair(**vars(parser.parse_args()))))
