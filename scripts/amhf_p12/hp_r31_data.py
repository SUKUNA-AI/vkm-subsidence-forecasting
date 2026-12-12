"""R3.1 TRAIN subset with a frozen R3 prefix and no new training authority."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from scripts.amhf_p12 import hp_coverage, hp_r3_data as data, hp_r3_data_rebuild as rebuild
from scripts.amhf_p12 import hp_r3_data_sampling as sampling, native_bank as bank
from scripts.amhf_p12.hp_r3_repair_plan import _eligible, _read, _validate_pins

REVISION = "amhf.r31.fixed-prefix-subset/1"
TARGET = 24576
WIDTH = sampling.WIDTH
PILOT = sampling.PILOT


def capacity(rows, cap):
    parents = defaultdict(Counter)
    for r in rows:
        parents[r["loader"]][r["parent_id"]] += 1
    return {g: sum(min(n, cap) for n in p.values()) // WIDTH * WIDTH for g, p in parents.items()}


def _stream(rows, prefix, cap, target, seed):
    """Cover parents before repeats. Balance available RHS classes, origins and stages."""
    fixed = {r["recipe_id"] for r in prefix}
    pools = defaultdict(list)
    for row in rows:
        if row["recipe_id"] not in fixed:
            pools[row["parent_id"]].append(row)
    stream = list(prefix)
    depth = Counter(r["parent_id"] for r in prefix)
    classes, origins, stages = [Counter(r[k] for r in prefix) for k in ("complexity", "origin", "stage")]
    for level in range(cap):
        if len(stream) == target:
            break
        lanes = defaultdict(deque)
        for pid in sorted(pools, key=lambda p: sampling.rank(seed, level, p)):
            if depth[pid] == level and pools[pid]:
                r = pools[pid][0]
                lanes[r["complexity"], r["origin"]].append(pid)
        while lanes and len(stream) < target:
            lane = min(lanes, key=lambda k: (classes[k[0]], origins[k[1]], k))
            pid = lanes[lane].popleft()
            if not lanes[lane]:
                del lanes[lane]
            pool = pools[pid]
            row = min(pool, key=lambda r: (stages[r["stage"]], r["relative_upper"], r["idx"]))
            pool.remove(row)
            classes[lane[0]] += 1
            origins[lane[1]] += 1
            stages[row["stage"]] += 1
            depth[pid] += 1
            stream.append(row)
    if len(stream) != target:
        raise ValueError("Insufficient parent-disjoint stage supply")
    return stream


def select(rows, seed, *, target=TARGET, pilot=PILOT):
    if (not 0 < pilot <= target or pilot % WIDTH or target % WIDTH or len(rows) < target
            or len({r["recipe_id"] for r in rows}) != len(rows)
            or len({(r["loader"], r["idx"]) for r in rows}) != len(rows)
            or len({r["parent_id"] for r in rows[:pilot]}) != pilot
            or not all(_eligible(r) and 0 <= r["relative_upper"] < 1e-10 for r in rows)):
        raise ValueError("Invalid source population, pilot or target")
    pools = defaultdict(list)
    dimensions = {}
    parent_groups = {}
    for r in rows:
        g = r["loader"]
        key = (r["lineage"], r["carrier"], r["operator_id"])
        if dimensions.setdefault(g, key) != key or parent_groups.setdefault(r["parent_id"], g) != g:
            raise ValueError("Changed family or parent binding")
        pools[g].append(r)
    cap2 = capacity(rows, 2)
    cap = 2 if sum(cap2.values()) >= target else 3
    supply = cap2 if cap == 2 else capacity(rows, 3)
    if sum(supply.values()) < target:
        raise ValueError("Insufficient complete groups even at cap 3")

    updates = [rows[i:i+WIDTH] for i in range(0, pilot, WIDTH)]
    if any(len({r["loader"] for r in u}) != 1 for u in updates):
        raise ValueError("Mixed pilot group")
    served = Counter(u[0]["loader"] for u in updates)
    by_lineage = Counter(u[0]["lineage"] for u in updates)
    by_carrier = Counter(u[0]["carrier"] for u in updates)
    ties = {g: sampling.rank(seed, g) for g in pools}

    def priority(g):
        lineage, carrier, _ = dimensions[g]
        return by_lineage[lineage], by_carrier[carrier], served[g], ties[g]

    # Integer progressive filling with a floor for every reachable parent.
    # Choose the exact totals first. Operator batching cannot change those totals.
    order = []
    for level in range(1, cap + 1):
        limits = {g: n // WIDTH for g, n in capacity(rows, level).items()}
        frontier = []
        while sum(served.values()) < target // WIDTH:
            active = [g for g in pools if served[g] < limits[g]]
            if not active:
                break
            g = min(active, key=priority)
            served[g] += 1
            by_lineage[dimensions[g][0]] += 1
            by_carrier[dimensions[g][1]] += 1
            frontier.append(g)
        # Preserve the frontier and first-occurrence order in bounded runs.
        remaining = Counter(frontier)
        for g in frontier:
            n = min(sampling.BURST, remaining[g])
            order.extend([g] * n)
            remaining[g] -= n
    streams = {g: _stream(pool, [r for r in rows[:pilot] if r["loader"] == g], cap, served[g]*WIDTH, seed)
               for g, pool in pools.items()}
    offsets = Counter(r["loader"] for r in rows[:pilot])
    for g in order:
        start = offsets[g]
        updates.append(streams[g][start:start+WIDTH])
        offsets[g] += WIDTH
    full = sampling.inventory(updates)
    if (full["presentations"] != target or full["unique_recipes"] != target or full["max_per_parent"] > cap
            or any(len(u) != WIDTH for u in updates)):
        raise ValueError("Incomplete R3.1 selection")
    return updates, cap, supply, cap2


def _digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _distribution(rows):
    values = sorted(r["relative_upper"] for r in rows)
    return dict(presentations=len(rows), parents=len({r["parent_id"] for r in rows}),
                lineage=Counter(r["lineage"] for r in rows), carrier=Counter(r["carrier"] for r in rows),
                rhs_complexity=Counter(r["complexity"] for r in rows), origin=Counter(r["origin"] for r in rows),
                stages=Counter(str(r["stage"]) for r in rows),
                parent_upper=dict(median=median(values), maximum=max(values)),
                multiplicity=Counter(Counter(r["parent_id"] for r in rows).values()))


def _historical(root, source, old, window):
    """Read historical TRAIN group measurements for reporting only, never for sampling."""
    pins = {}
    for name in ("RESULT.json", "IDENTITY.json", "updates.jsonl", "RUNTIME_COVERAGE_LEDGER.json"):
        pins[name] = bank.pin(root/name)
    identity = _read(pins["IDENTITY.json"], "R3 identity")
    result = _read(pins["RESULT.json"], "R3 pilot")
    ledger = _read(pins["RUNTIME_COVERAGE_LEDGER.json"], "R3 ledger")
    recipe_ids = {r["recipe_id"] for u in window for b in u for r in b["recipes"]}
    if (identity["plan_sha256"] != old["training_plan"]["sha256"]
            or identity["monitor_sha256"] != old["monitor"]["sha256"]
            or result["coverage_sha256"] != pins["RUNTIME_COVERAGE_LEDGER.json"]["sha256"]
            or set(ledger["committed"]["unique_recipes"]) != recipe_ids
            or result["completed_steps"] != len(window) or result["pilot_passed"] is not False):
        raise ValueError("Historical R3 observations do not bind the frozen prefix")
    with (root/"updates.jsonl").open(encoding="utf-8") as f:
        steps = [json.loads(line) for line in f]
    groups = defaultdict(list)
    for i, (row, update) in enumerate(zip(steps, window, strict=True), 1):
        if row["step"] != i:
            raise ValueError("Invalid R3 observation order")
        groups[update[0]["loader_group"]].append(row["stats"])
    _validate_pins(pins)
    stats = {g: dict(updates=len(values), clipped=sum(x["clipped"] for x in values),
                     medians={k: median(x[k] for x in values) for k in ("loss", "grad_norm", "raw_q2", "guard_q2")})
             for g, values in groups.items()}
    return dict(pins=pins, source=source, status=result["status"], pilot_passed=result["pilot_passed"],
                group_level_only=stats, used_for_selection=False)


def prepare(*, prepared, prepared_sha256, output, previous_pilot=None):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    old_pin = rebuild._pin(prepared, prepared_sha256)
    old = _read(old_pin, "R3 PREPARED")
    inputs = _read(old["program"], "R3 program")["inputs"]
    pins = {k: old[k] for k in ("bank", "program", "checkpoint", "training_plan", "monitor",
                                "window_audit", "parent_filter", "coverage_ledger", "split_audit", "recipe_exclusion")}
    _validate_pins(dict(inputs, prepared=old_pin, **{"source_"+k: v for k, v in pins.items()}))
    source = _read(old["bank"], "R3 bank")
    records = data._records(source)
    previous = _read(old["training_plan"], "R3 plan")
    filters = _read(old["parent_filter"], "R3 filter")
    monitor = _read(old["monitor"], "R3 monitor")
    split = _read(old["split_audit"], "R3 split")
    if (old["bank"] != inputs["bank"] or previous["monitor"] != old["monitor"]
            or monitor["parent_filter"] != old["parent_filter"] or previous["parent_filter"] != old["parent_filter"]
            or old["selected_recipes"] != 65536 or previous["scheduled_updates"] != 8192):
        raise ValueError("Expected the pinned complete R3 parent-filtered source")
    families = [data._MetadataFamily(Path(old["bank"]["path"]).parent, r) for r in records]
    proof = data.verify(old_pin, families, output / "source-check")
    outer, inner, quarantine, prior, failed = rebuild._population(inputs, families)
    native = [r for r in inner if _eligible(r)]
    bounds, parent_pins = rebuild.parent_bounds(filters["parent_audit"]["audit"], inputs, native)
    if parent_pins != filters["parent_audit"]:
        raise ValueError("Parent audit pins differ")
    rejected = set(filters["rejected_ids"])
    excluded = {r["parent_id"] for r in monitor["fit_excluded_parents"]}
    held = [r for r in inner if r["parent_id"] in excluded]
    fit = [r for r in native if r["recipe_id"] not in rejected and r["parent_id"] not in excluded]
    if (data._counts(fit) != old["fit_eligibility"] or any(bounds[r["recipe_id"]] >= 1e-10 for r in fit)
            or set(split["excluded_recipe_ids"]) != rejected | failed):
        raise ValueError("Parent filter or eligibility drift")
    eligible = {r["recipe_id"]: r for r in fit}
    rows = []
    for update in previous["window"]:
        for batch in update:
            for index, recipe in zip(batch["indices"], batch["recipes"], strict=True):
                row = eligible[recipe["recipe_id"]]
                if (row["loader"], row["idx"]) != (batch["loader_group"], index):
                    raise ValueError("Native ordinal drift")
                rows.append(dict(row, relative_upper=bounds[row["recipe_id"]]))
    seeds = {k: previous[k] for k in ("seed", "monitor_seed", "model_seed")}
    updates, cap, supply, cap2 = select(rows, seeds["seed"])
    selected = [r for u in updates for r in u]
    prefix = previous["window"][:PILOT // WIDTH]
    report = dict(full=sampling.inventory(updates), prefix=split["prefix"],
                  prefix_windows={str(n): sampling.inventory(updates[:n]) for n in data.AUDIT_WINDOWS},
                  aligned_by_loader=supply, cap2_aligned_by_loader=cap2, max_aligned=sum(supply.values()),
                  source_scope="PINNED_R3_SELECTED_RECIPES_ONLY", split_counts=split["split_counts"],
                  parent_cap=cap, excluded_recipe_ids=sorted(rejected | failed),
                  overlaps=dict(outer_plan=data.intersect(outer, selected), monitor_plan=data.intersect(held, selected),
                                previous_monitor_plan=data.intersect(prior, selected)))
    if (any(report["overlaps"]["outer_plan"].values())
            or any(report["overlaps"]["monitor_plan"][k] for k in data.LINK_KEYS[5:])
            or report["overlaps"]["previous_monitor_plan"]["parent_id"]):
        raise ValueError("R3.1 exclusion closure changed")
    plan = data._plan(updates, report, inputs, source, old["monitor"], old["fit_eligibility"], seeds)
    plan["focus_request"].update(revision=REVISION, recipes=TARGET, parent_cap=cap)
    plan["focus"].update(revision=REVISION, parent_cap=cap, shortfall=0)
    plan.update(parent_filter=old["parent_filter"], subset_revision=REVISION, source_prepared=old_pin)
    rebuild._retain_assignments(plan, rebuild._prefix(previous))
    if plan["window"][:len(prefix)] != prefix or _digest(plan["window"][:len(prefix)]) != _digest(prefix):
        raise ValueError("Exact R3 prefix or microbatch labels changed")
    audit = data.audit_plan(plan, 128)
    audit["alternative_window_audits"] = {str(n): data.audit_plan(plan, n) for n in data.AUDIT_WINDOWS if n != 128}
    ledger = hp_coverage.new_ledger(plan)
    collision = Counter(r["parent_id"] for r in rows[:PILOT])
    contact = dict(source=old_pin, source_pins=pins, source_verification=proof, prefix_sha256=_digest(prefix),
                   monitor=old["monitor"], identical_prefix_updates=len(prefix), source_recipe_intersection=len(selected),
                   tail_with_pilot_parent=sum(r["parent_id"] in collision for r in selected[PILOT:]),
                   scope="TRAIN_ONLY_NOT_INDEPENDENT", new_gpu_qualification="NOT_RUN")
    if previous_pilot:
        contact["previous_pilot"] = _historical(Path(previous_pilot), old_pin, old, prefix)
    report.update(source=_distribution(rows), selected=_distribution(selected), pilot=_distribution(selected[:PILOT]),
                  tail=_distribution(selected[PILOT:]), difficulty_scope="RHS metadata, not measured R3.1 difficulty",
                  monitor_scope=split["monitor_scope"], outer_scope=split["outer_scope"],
                  quota_requested=audit["quota_requested"], quota_assigned=audit["quota_assigned"],
                  quota_deficits=audit["quota_deficits"], tag_counts=audit["tag_counts"])
    _validate_pins(pins)
    output.mkdir(parents=True, exist_ok=False)
    program = data._write(output, "PROGRAM", dict(inputs=inputs, source=old_pin, revision=REVISION,
                          target=TARGET, parent_cap=cap, fixed_pilot=PILOT, seeds=seeds,
                          policy="lineage, carrier, operator; parent rounds; RHS class, origin, stage, upper"))
    result = dict(old, revision=REVISION, program=program, source_contacts=data._write(output, "CONTACTS", contact),
                  selected_parents=audit["unique_parents"], selected_recipes=audit["unique_recipes"],
                  scheduled_updates=len(updates), first_4096=audit["first_4096"], r3_prefix=report["prefix"],
                  quota_deficits=audit["quota_deficits"], training_plan=data._write(output, "TRAINING_PLAN", plan),
                  coverage_ledger=data._write(output, "COVERAGE_LEDGER", ledger),
                  split_audit=data._write(output, "SPLIT_AUDIT", report),
                  window_audit=data._write(output, "WINDOW_AUDIT", audit), status="PLAN_READY_NOT_TRAINING_READY",
                  requires_rescreen=True, authorized_pilot_updates=PILOT//WIDTH, main_training_authorized=False)
    pin = data._write(output, "PREPARED", result)
    del inner, native, fit, rows, eligible, prior, selected, previous, plan, updates, bounds
    verification = data.verify(pin, families, output / "runtime")
    _validate_pins(pins)
    return data._write(output, "VERIFY", dict(verification, requires_rescreen=True, prefix_sha256=_digest(prefix)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--prepared-sha256", required=True)
    parser.add_argument("--previous-pilot", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    print(json.dumps(prepare(**vars(parser.parse_args()))))
