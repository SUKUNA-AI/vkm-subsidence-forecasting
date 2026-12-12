"""Build a fresh, capacity-limited R3 plan after complete parent and stage checks.

Provide pinned PREPARED and parent audit.jsonl, plus one or more
--rejections PATH SHA256 pairs. Only VERIFY.json completes CPU preparation.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path

from scripts.amhf_p12 import hp_coverage, hp_r3_data as data, hp_r3_data_refill as refill
from scripts.amhf_p12 import hp_r3_data_sampling as sampling, native_bank as bank
from scripts.amhf_p12.hp_r3_repair_plan import _eligible, _read, _validate_pins
from scripts.amhf_p12.hp_storage import STRICT_LIMIT


def _pin(path, digest):
    return dict(path=str(Path(path).resolve()), sha256=digest)


def parent_bounds(pin, inputs, rows):
    """Check the complete parents.py export, not just the previous selection."""
    path = Path(pin["path"])
    program = bank.pin(path.with_name("PROGRAM.json"))
    result = bank.pin(path.with_name("RESULT.json"))
    audit = _read(program, "parent program")
    receipt = _read(result, "parent result")
    if (audit["limit"] != STRICT_LIMIT or audit["bank"]["sha256"] != inputs["bank"]["sha256"]
            or audit["rows"]["sha256"] != inputs["metadata"]["sha256"]
            or audit["output"] != path.name or receipt["hash"] != pin["sha256"] or bank.pin(path) != pin):
        raise ValueError("Parent audit hash, threshold or source mismatch")
    expected = {r["recipe_id"]: r for r in rows}
    bounds, counts = {}, Counter()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            rid, upper, pid, stage, carrier, dt, idx = json.loads(line)
            row = expected.get(rid)
            if (not row or rid in bounds or type(upper) not in (float, int)
                    or not math.isfinite(upper) or upper < 0 or type(idx) is not int or type(dt) is not int
                    or (pid, stage, carrier, dt, idx) != (row["parent_id"], str(row["stage"]), row["carrier"],
                                                         row["dt_s"], row["idx"])):
                raise ValueError("Invalid, duplicate or unbound parent audit row")
            bounds[rid] = upper
            counts[pid] += upper < STRICT_LIMIT
    if (len(rows) != len(expected) or bounds.keys() != expected.keys() or receipt["rows"] != len(rows)
            or receipt["bad"] != sum(v >= STRICT_LIMIT for v in bounds.values())
            or receipt["capped_before_monitor"] != sum(min(n, sampling.CAP) for n in counts.values())):
        raise ValueError("Incomplete parent audit or inconsistent parent totals")
    return bounds, dict(audit=pin, program=program, result=result)


def _screen(pins, accepted_plans, known):
    rejected = set()
    if not pins:
        raise ValueError("A pinned stage screen is required")
    for pin in pins:
        doc = _read(pin, "screen rejections")
        if doc.get("plan_sha256") not in accepted_plans or not isinstance(doc.get("rows"), list):
            raise ValueError("Stage screen does not bind this plan lineage")
        for r in doc["rows"]:
            if (not isinstance(r, dict) or r.get("recipe_id") not in known
                    or not isinstance(r.get("reason"), str) or not r["reason"].strip()):
                raise ValueError("Foreign or unexplained screen rejection")
            rejected.add(r["recipe_id"])
    return rejected


def _population(inputs, families):
    previous = _read(inputs["monitor"], "R2C monitor")
    failed = {r["recipe_id"] for r in _read(inputs["recipe_exclusion"], "R2C exclusions")["recipes"]}
    outer, inner, quarantine, prior = data._read_split(inputs["metadata"]["path"], families, previous, failed)
    if any(data.intersect(outer, inner + quarantine + prior).values()):
        raise ValueError("Outer closure overlaps development")
    return outer, inner, quarantine, prior, failed


def _prefix(plan):
    return [dict(recipe, idx=idx, loader=batch["loader_group"])
            for update in plan["window"][:sampling.PILOT // sampling.WIDTH] for batch in update
            for recipe, idx in zip(batch["recipes"], batch["indices"], strict=True)]


def _changes(before, after):
    return [dict(slot=i, old_id=old["recipe_id"], new_id=row["recipe_id"], relative_upper=row["relative_upper"],
                 same_parent=old["parent_id"] == row["parent_id"], same_operator=old["operator_id"] == row["operator_id"])
            for i, (old, row) in enumerate(zip(before, after, strict=True)) if old["recipe_id"] != row["recipe_id"]]


def _retain_assignments(plan, prefix):
    assigned = Counter()
    for i, row in enumerate(r for u in plan["window"] for b in u for r in b["recipes"]):
        if i < len(prefix) and row["recipe_id"] == prefix[i]["recipe_id"]:
            row["focus_assignment"] = prefix[i]["focus_assignment"]
        assigned[row["focus_assignment"]] += 1
    focus = plan["focus"]
    targets = focus["quota_requested"]
    focus.update(quota_assigned={k: assigned[k] for k in targets},
                 quota_deficits={k: max(0, n-assigned[k]) for k, n in targets.items()})


def _capacity(rows):
    by_parent = Counter(r["parent_id"] for r in rows)
    return dict(**data._counts(rows), capped=sum(min(n, sampling.CAP) for n in by_parent.values()))


def rebuild(*, prepared, prepared_sha256, parent_audit, parent_audit_sha256, rejections, output):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    old_pin = _pin(prepared, prepared_sha256)
    old = _read(old_pin, "source PREPARED")
    program = _read(old["program"], "R3 program")
    inputs = program["inputs"]
    if (old["revision"] != sampling.REVISION or old["actual_presentations_committed"] != 0
            or any(old[k] != inputs[k] for k in ("checkpoint", "bank", "recipe_exclusion"))):
        raise ValueError("Expected uncommitted DATA-R1 preparation")
    source = _read(old["bank"], "R3 bank")
    records = data._records(source)
    pins = dict(inputs, prepared=old_pin, program=old["program"], source_plan=old["training_plan"],
                source_monitor=old["monitor"])
    _validate_pins(pins)
    audit_pin = _pin(parent_audit, parent_audit_sha256)
    screens = [_pin(path, digest) for path, digest in rejections]
    _validate_pins(dict(parent_audit=audit_pin, **{f"screen{i}": p for i, p in enumerate(screens)}))
    plan = _read(old["training_plan"], "source plan")
    monitor = _read(old["monitor"], "source monitor")
    if old["monitor"] != plan["monitor"] or old.get("parent_filter") != monitor.get("parent_filter"):
        raise ValueError("Source monitor or parent filter mismatch")
    prefix = _prefix(plan)
    seeds = {k: plan[k] for k in ("seed", "monitor_seed", "model_seed")}
    del plan
    lineage = {old["training_plan"]["sha256"]}
    inherited = set()
    if "parent_filter" in old:
        prior_filter = _read(old["parent_filter"], "previous parent filter")
        if prior_filter["parent_audit"]["audit"]["sha256"] != parent_audit_sha256:
            raise ValueError("Changed parent audit in a cumulative re-screen")
        lineage.update(prior_filter["plan_lineage"])
        inherited.update(prior_filter["rejected_ids"])
    if "repair" in old:
        inherited.update(_read(old["repair"], "prior repair")["quarantined_ids"])
    families = [data._MetadataFamily(Path(old["bank"]["path"]).parent, r) for r in records]
    data.verify(old_pin, families, output / "source-check")
    outer, inner, quarantine, prior, failed = _population(inputs, families)
    native = [r for r in inner if _eligible(r)]
    bounds, audit_pins = parent_bounds(audit_pin, inputs, native)
    parent_rejected = {rid for rid, v in bounds.items() if v >= STRICT_LIMIT}
    screen_rejected = _screen(screens, lineage, bounds)
    rejected = (inherited - failed) | parent_rejected | screen_rejected
    if not rejected <= bounds.keys():
        raise ValueError("Unknown inherited rejection")
    allowed = {r["recipe_id"]: dict(r, relative_upper=bounds[r["recipe_id"]])
               for r in native if r["recipe_id"] not in rejected}
    old_rows = monitor["monitor_recipes"]
    selected, closed = refill.monitor_slots(old_rows, prefix, inner, allowed)
    held = [r for r in inner if r["parent_id"] in closed]
    fit = [r for r in allowed.values() if r["parent_id"] not in closed]
    updates, report = refill.schedule(fit, prefix, seeds["seed"])
    planned = [r for u in updates for r in u]
    overlaps = dict(outer_all=data.intersect(outer, inner + prior + quarantine),
                    outer_plan=data.intersect(outer, planned), outer_monitor=data.intersect(outer, held),
                    monitor_fit=data.intersect(held, fit), monitor_plan=data.intersect(held, planned),
                    previous_monitor_plan=data.intersect(prior, planned))
    if (any(overlaps["monitor_fit"][k] for k in data.LINK_KEYS[5:])
            or any(r["recipe_id"] in rejected for r in planned + selected)
            or {r["parent_id"] for r in planned} & (closed | {r["parent_id"] for r in prior})):
        raise ValueError("Rejected stage or monitor alias in rebuilt schedule")
    eligibility = data._counts(fit)
    filters = dict(schema=data.PARENT_FILTER, bank_sha256=old["bank"]["sha256"], source_prepared=old_pin,
                   parent_audit=audit_pins, threshold=STRICT_LIMIT, plan_lineage=sorted(lineage), screens=screens,
                   rejected_ids=sorted(rejected), fit=eligibility, parent_rejected=len(parent_rejected),
                   screen_rejected=len(screen_rejected), overlap=len(parent_rejected & screen_rejected),
                   inherited_only=len(rejected - parent_rejected - screen_rejected),
                   before_monitor=_capacity(list(allowed.values())), after_monitor=_capacity(fit),
                   pilot_changes=_changes(prefix, planned[:sampling.PILOT]), monitor_changes=_changes(old_rows, selected),
                   requires_rescreen=True)
    report.update(overlaps=overlaps, split_counts={k: data._counts(rows) for k, rows in dict(
        outer=outer, previous_held=prior, inner=inner, quarantine=quarantine, monitor=selected,
        monitor_closure=held, fit=fit, model_excluded=[r for r in inner if not _eligible(r)]).items()},
        excluded_recipe_ids=sorted(failed | rejected), monitor_scope="INTERNAL_SHARED_STATES_AND_OPERATORS",
        outer_scope="COMPONENT_DISJOINT_FOR_R3_ONLY_HISTORICAL_R2C_CONTACT",
        pilot_gate="ALL_LINKS_WITH_EIGHT_DISTINCT_ELIGIBLE_PARENTS")
    pins.update({f"audit_{k}": p for k, p in audit_pins.items()})
    pins.update({f"screen{i}": p for i, p in enumerate(screens)})
    _validate_pins(pins)
    output.mkdir(parents=True, exist_ok=False)
    filter_pin = data._write(output, "PARENT_FILTER", filters)
    new_monitor = data._monitor(records, old["bank"]["sha256"], selected, fit, outer + prior + held, failed,
                                seeds["seed"], seeds["monitor_seed"], seeds["model_seed"])
    monitor_pin = data._write(output, "MONITOR", dict(new_monitor, parent_filter=filter_pin))
    rebuilt = data._plan(updates, report, inputs, source, monitor_pin, eligibility, seeds)
    rebuilt["parent_filter"] = filter_pin
    rebuilt["focus_request"]["recipes"] = len(planned)
    rebuilt["focus"]["shortfall"] = 0  # exact attainable target, shortfall_to_limit is reported separately
    _retain_assignments(rebuilt, prefix)
    audit = data.audit_plan(rebuilt, 128)
    audit["alternative_window_audits"] = {str(n): data.audit_plan(rebuilt, n) for n in data.AUDIT_WINDOWS if n != 128}
    ledger = hp_coverage.new_ledger(rebuilt)
    result = dict(old, parent_filter=filter_pin, monitor=monitor_pin, fit_eligibility=eligibility,
                  selected_parents=audit["unique_parents"], selected_recipes=audit["unique_recipes"],
                  scheduled_updates=len(updates), first_4096=audit["first_4096"], r3_prefix=report["prefix"],
                  quota_deficits=audit["quota_deficits"], training_plan=data._write(output, "TRAINING_PLAN", rebuilt),
                  coverage_ledger=data._write(output, "COVERAGE_LEDGER", ledger),
                  split_audit=data._write(output, "SPLIT_AUDIT", report),
                  window_audit=data._write(output, "WINDOW_AUDIT", audit), status="PLAN_READY_NOT_TRAINING_READY")
    result.pop("repair", None)
    prepared_pin = data._write(output, "PREPARED", result)
    del inner, native, allowed, rebuilt, planned, fit, updates, prior, bounds
    verification = data.verify(prepared_pin, families, output / "runtime")
    _validate_pins(pins)
    return data._write(output, "VERIFY", dict(verification, parent_filter=filter_pin, requires_rescreen=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared", "parent-audit", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("prepared", "parent-audit"):
        parser.add_argument("--" + name + "-sha256", required=True)
    parser.add_argument("--rejections", nargs=2, action="append", required=True, metavar=("PATH", "SHA256"))
    print(json.dumps(rebuild(**vars(parser.parse_args()))))
