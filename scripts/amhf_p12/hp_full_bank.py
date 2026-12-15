"""Build and read the private R3.2 full TRAIN schedule without loading vectors."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import chain
import json
import math
from pathlib import Path

import numpy as np

from scripts.amhf_p12 import hp_r3_data as data, hp_r3_data_rebuild as rebuild
from scripts.amhf_p12 import hp_r3_data_sampling as r3, native_bank, sampling
from scripts.amhf_p12.hp_r3_repair_plan import _eligible, _read
from scripts.amhf_p12.hp_storage import STRICT_LIMIT

SCHEMA = "amhf.r32.full-train-bank/1"
BATCH, ACCUMULATION, WIDTH = r3.BATCH, r3.ACCUMULATION, r3.WIDTH
CALIBRATION = 64


def load(path: Path) -> list[list[dict]]:
    """Expand each single-operator update into four bound microbatches."""
    doc = json.loads(path.read_bytes())
    if doc["schema"] != SCHEMA or not doc["updates"]:
        raise ValueError("Invalid full TRAIN bank")
    recipes_seen, indices_seen, parent_loaders = set(), set(), {}
    updates = []
    for loader, indices, recipes, parents in doc["updates"]:
        if (type(loader) is not int or loader < 0
                or len(indices) != len(recipes) or len(indices) != len(parents)
                or len(indices) != WIDTH):
            raise ValueError("Invalid full TRAIN update shape")
        for index, recipe, parent in zip(indices, recipes, parents, strict=True):
            if (type(index) is not int or index < 0 or not isinstance(recipe, str) or not recipe
                    or not isinstance(parent, str) or not parent
                    or (loader, index) in indices_seen or recipe in recipes_seen
                    or parent_loaders.setdefault(parent, loader) != loader):
                raise ValueError("Invalid or repeated full TRAIN recipe binding")
            recipes_seen.add(recipe)
            indices_seen.add((loader, index))
        updates.append([dict(loader=loader, indices=indices[start:start+BATCH],
                             recipes=recipes[start:start+BATCH], parents=parents[start:start+BATCH])
                        for start in range(0, WIDTH, BATCH)])
    return updates


def schedule(rows, seed, prefix):
    """Use native hierarchy inside successive parent rounds and keep complete updates."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0, 4]))
    groups = defaultdict(list)
    by_recipe, parent_loaders, lineages = {}, {}, {}
    prefixed = {r["recipe_id"] for u in prefix for r in u}
    for row in sorted(rows, key=lambda row: (row["loader"], row["idx"])):
        group, parent, recipe = row["loader"], row["parent_id"], row["recipe_id"]
        if (parent_loaders.setdefault(parent, group) != group
                or lineages.setdefault(group, row["lineage"]) != row["lineage"] or recipe in by_recipe):
            raise ValueError("Changed TRAIN parent or native operator binding")
        by_recipe[recipe] = row
        groups[group].append(row)
    if (len(prefixed) != len(prefix) * WIDTH
            or any(len(u) != WIDTH or len({r["loader"] for r in u}) != 1 for u in prefix)
            or any(by_recipe.get(r["recipe_id"]) != r for u in prefix for r in u)):
        raise ValueError("Invalid calibration prefix")

    # Parent depth is assigned after the hierarchical sort. Round frontiers may
    # retain 0–7 rows per loader to fill their next update without losing coverage.
    depth_by_parent = Counter(r["parent_id"] for u in prefix for r in u)
    frontiers = defaultdict(lambda: defaultdict(list))
    for group, pool in groups.items():
        tail = [row for row in pool if row["recipe_id"] not in prefixed]
        strata = [sampling.RecipeStratum(r["origin"], r["complexity"], r["direction"], r["stage"])
                  for r in tail]
        for position in sampling._recipe_order(enumerate(strata), rng) if strata else ():
            row = tail[position]
            parent = row["parent_id"]
            frontiers[depth_by_parent[parent]][group].append(row)
            depth_by_parent[parent] += 1

    pending = defaultdict(list)
    updates = list(prefix)
    for _, frontier in sorted(frontiers.items()):
        by_lineage = defaultdict(list)
        for group, available in sorted(frontier.items()):
            stream = pending[group] + available
            complete = len(stream) // WIDTH * WIDTH
            pending[group] = stream[complete:]
            if complete:
                lane = list(sampling._chunks(sampling._chunks(stream[:complete], WIDTH), r3.BURST))
                by_lineage[lineages[group]].append(lane)
        lineage_plans = [list(sampling._quota_order(operators, rng, len))
                         for operators in by_lineage.values()]
        for burst in sampling._quota_order(lineage_plans, rng, len) if lineage_plans else ():
            updates.extend(burst)

    omitted = list(chain.from_iterable(pending.values()))
    ordered = list(chain.from_iterable(updates))
    slots = {(r["loader"], r["idx"]) for r in rows}
    if (len(slots) != len(rows) or len(ordered) != sum(len(pool) // WIDTH * WIDTH for pool in groups.values())
            or {r["recipe_id"] for r in ordered + omitted} != by_recipe.keys()
            or len(ordered) + len(omitted) != len(rows)
            or len({r["recipe_id"] for r in ordered}) != len(ordered)):
        raise ValueError("Lost eligible TRAIN capacity or duplicated a recipe")
    return updates, omitted


def _historical_trace(pin, plan, spec_pin):
    result = _read(pin, "R3.1 fused screen result")
    trace_pin = dict(path=str(Path(pin["path"]).with_name("screen.jsonl")), sha256=result["trace_sha256"])
    if (result["action"] != "screen" or result["start"] != 0 or result["end"] != len(plan)
            or result["count"] != len(plan) * WIDTH or result["rejected"] != 0
            or result["spec_sha256"] != spec_pin["sha256"]
            or native_bank.pin(trace_pin["path"]) != trace_pin):
        raise ValueError("R3.1 screen is incomplete or unbound")
    with Path(trace_pin["path"]).open(encoding="utf-8") as file:
        trace = map(json.loads, file)
        for (i, j, micro), (step, batch, group, recipes, closure, _) in zip(
                ((i, j, m) for i, u in enumerate(plan) for j, m in enumerate(u)), trace, strict=True):
            if (i, j, micro["loader_group"], [r["recipe_id"] for r in micro["recipes"]]) != (
                    step, batch, group, recipes) or len(closure) != BATCH or any(
                    len(pair) != 2 or not all(0 <= value < STRICT_LIMIT for value in pair) for pair in closure):
                raise ValueError("R3.1 fused screen closure or recipe order drift")
    return trace_pin


def _excluded_panel(pin):
    panel = _read(pin, "diagnostic ranking panel")
    rows = panel["panel"]
    parents = {row["parent_id"] for row in rows}
    if (panel["schema"] != "amhf.offline.evaluation/1" or panel["phase"] != "pre-outcome"
            or len(rows) != len(parents) or len(parents) != 64 or not all(parents)):
        raise ValueError("Invalid diagnostic ranking panel binding")
    return parents


def _coverage(rows):
    by_parent = Counter(r["parent_id"] for r in rows)
    layers = dict.fromkeys(("CORE", "EXTENDED", "HARD"), 0)
    layers.update(Counter(r["layer"] for r in rows))
    return dict(**data._counts(rows), materialized_stages=len({r["stage_id"] for r in rows}),
                operator_variants=len({r["operator_sha256"] for r in rows}),
                operator_counts=Counter(r["operator_id"] for r in rows),
                layer_counts=layers, stage_counts=Counter(str(r["stage"]) for r in rows),
                lineage_counts=Counter(r["lineage"] for r in rows), carrier_counts=Counter(r["carrier"] for r in rows),
                origin_counts=Counter(r["origin"] for r in rows), rhs_complexity_counts=Counter(r["complexity"] for r in rows),
                direction_counts=Counter(r["direction"] for r in rows),
                max_per_parent=max(by_parent.values(), default=0), multiplicity=Counter(by_parent.values()),
                tag_counts=Counter(tag for r in rows for tag in r["focus_tags"]))


def _encode(updates):
    return [[u[0]["loader"], [r["idx"] for r in u], [r["recipe_id"] for r in u], [r["parent_id"] for r in u]]
            for u in updates]


def prepare(*, r31_pin, panel_pin, screen_pin, rejections, output):
    spec = _read(r31_pin, "R3.1 historical specification")
    prepared_pin = spec["pins"]["prepared"]
    prepared = _read(prepared_pin, "R3.1 PREPARED")
    r31_program = _read(prepared["program"], "R3.1 program")
    original = _read(r31_program["source"], "R3 source PREPARED")
    inputs = _read(original["program"], "R3 source program")["inputs"]
    bank_pin = prepared["bank"]
    if (bank_pin != original["bank"] or bank_pin != inputs["bank"] or bank_pin != spec["pins"]["bank"]
            or original["monitor"] != prepared["monitor"] or original["parent_filter"] != prepared["parent_filter"]
            or inputs["recipe_exclusion"] != prepared["recipe_exclusion"]):
        raise ValueError("R3 TRAIN bank, monitor or exclusion history changed")
    source = _read(bank_pin, "DATA-R1 bank")
    records = data._records(source)
    families = [data._MetadataFamily(Path(bank_pin["path"]).parent, row) for row in records]
    # The source split reconstruction compares every native source ordinal with
    # the pinned metadata and checks full component closure.
    if native_bank.pin(inputs["metadata"]["path"]) != inputs["metadata"]:
        raise ValueError("Source TRAIN metadata hash mismatch")
    outer, inner, precision, prior, failed = rebuild._population(inputs, families)
    native = [row for row in inner if _eligible(row)]
    full = outer + inner + precision + prior
    if (len(full) != source["supervised_recipes"] or len({r["recipe_id"] for r in full}) != len(full)
            or len({r["parent_id"] for r in full}) != source["parent_tasks"]):
        raise ValueError("TRAIN population differs from DATA-R1 metadata")
    excluded_stage = [row for row in inner if not _eligible(row)]
    filters = _read(prepared["parent_filter"], "R3 parent filter")
    bounds, parent_pins = rebuild.parent_bounds(filters["parent_audit"]["audit"], inputs, native)
    if parent_pins != filters["parent_audit"] or filters["threshold"] != STRICT_LIMIT:
        raise ValueError("Parent screen threshold or lineage mismatch")
    prior_rejected = set(filters["rejected_ids"])
    stages_rejected = rebuild._screen(
        filters["screens"] + rejections,
        set(filters["plan_lineage"]) | {original["training_plan"]["sha256"], prepared["training_plan"]["sha256"]},
        bounds,
    )
    parent_rejected = {recipe for recipe, bound in bounds.items() if bound >= STRICT_LIMIT}
    if not parent_rejected <= prior_rejected or not prior_rejected <= bounds.keys():
        raise ValueError("Pinned parent filter does not contain its strict failures")
    monitor = _read(prepared["monitor"], "TRAIN monitor")
    monitor_parents = {row["parent_id"] for row in monitor["monitor_recipes"]}
    closure = {row["parent_id"] for row in monitor["fit_excluded_parents"]}
    prior_parents = {row["parent_id"] for row in prior}
    outer_parents = {row["parent_id"] for row in outer}
    if (len(monitor_parents) != monitor["monitor_count"] or len(monitor_parents) != 120
            or not (monitor_parents | prior_parents | outer_parents) <= closure
            or monitor["parent_filter"] != prepared["parent_filter"]):
        raise ValueError("Incomplete TRAIN monitor parent closure")
    original_fit = [r for r in native if r["recipe_id"] not in prior_rejected and r["parent_id"] not in closure]
    if data._counts(original_fit) != prepared["fit_eligibility"] or filters["fit"] != prepared["fit_eligibility"]:
        raise ValueError("Pinned TRAIN eligibility failed reconstruction")
    panel_parents = _excluded_panel(panel_pin)
    if not panel_parents <= {row["parent_id"] for row in full}:
        raise ValueError("Panel parent cannot be joined to DATA-R1")
    extra_rejected = stages_rejected - prior_rejected
    panel_removed = [r for r in original_fit if r["parent_id"] in panel_parents]
    additional = [r for r in original_fit if r["parent_id"] not in panel_parents and r["recipe_id"] in extra_rejected]
    fit = [r for r in original_fit if r["parent_id"] not in panel_parents and r["recipe_id"] not in extra_rejected]
    by_recipe = {row["recipe_id"]: row for row in fit}

    for r in full:
        _, stage, _ = families[r["loader"]].hp_data.recipe(r["idx"])
        proof = stage["certificate"]
        relative = proof["original_closure_stage_relative"]
        if (proof["resolved"] is not True or not math.isfinite(relative) or not 0 <= relative < STRICT_LIMIT):
            raise ValueError("Native TRAIN recipe lacks its source stage certificate")

    plan = _read(prepared["training_plan"], "R3.1 historical FIT")
    seed = plan["seed"]
    if (plan["monitor"] != prepared["monitor"] or plan["parent_filter"] != prepared["parent_filter"]
            or plan["bank"] != bank_pin or seed != prepared["seed"]):
        raise ValueError("R3.1 FIT provenance changed")
    historical = plan["window"][:spec["pilot_updates"]]
    trace_pin = _historical_trace(screen_pin, historical, r31_pin)
    prefix, prefix_slots, r31_screened = [], [], set()
    for slot, update in enumerate(historical):
        bound = []
        for batch in update:
            for index, recipe in zip(batch["indices"], batch["recipes"], strict=True):
                key = recipe["recipe_id"]
                r31_screened.add(key)
                if key in by_recipe:
                    r = by_recipe[key]
                    if (r["loader"], r["idx"], r["parent_id"]) != (
                            batch["loader_group"], index, recipe["parent_id"]):
                        raise ValueError("Native ordinal differs from screened FIT")
                    bound.append(r)
        if len(bound) == WIDTH and len(prefix) < CALIBRATION:
            prefix.append(bound)
            prefix_slots.append(slot)
    if len(prefix) != CALIBRATION or len(r31_screened) != len(historical) * WIDTH:
        raise ValueError("Insufficient disjoint R3.1 screened calibration updates")
    updates, omitted = schedule(fit, seed, prefix)
    selected = list(chain.from_iterable(updates))
    if {r["parent_id"] for r in selected} & (closure | panel_parents):
        raise ValueError("Excluded parent leaked into R3.2 TRAIN")
    encoded = _encode(updates)
    output.mkdir(parents=True, exist_ok=False)
    pin = data._write(output, "BANK", dict(schema=SCHEMA, updates=encoded))
    monitored = [r for r in native if r["recipe_id"] not in prior_rejected and r["parent_id"] in monitor_parents]
    monitor_removed = [r for r in native if r["recipe_id"] not in prior_rejected and r["parent_id"] in closure]
    parent_removed = [r for r in native if r["recipe_id"] in parent_rejected]
    other_rejected = [r for r in native if r["recipe_id"] in prior_rejected - parent_rejected]
    screened = sum(r["recipe_id"] in r31_screened for r in selected)
    accounted = sum(map(len, (outer, prior, precision, excluded_stage, parent_removed, other_rejected, monitor_removed,
                               panel_removed, additional, fit)))
    if accounted != len(full):
        raise ValueError("TRAIN exclusion accounting does not close")

    return data._write(output, "AUDIT", dict(
        schema="amhf.r32.full-train-bank-audit/1", status="CPU_PLAN_ONLY", planned_coverage=_coverage(selected), schedule_inventory=r3.inventory(updates),
        pins=dict(r31_specification=r31_pin, prepared=prepared_pin, r31_program=prepared["program"],
                  original_prepared=r31_program["source"], source_program=original["program"],
                  dataset=bank_pin, metadata=inputs["metadata"], inherited_monitor=inputs["monitor"],
                  inherited_precision_exclusion=inputs["recipe_exclusion"], monitor=prepared["monitor"],
                  parent_filter=prepared["parent_filter"], parent_screen=parent_pins,
                  historical_stage_rejections=filters["screens"] + rejections, r31_screen=screen_pin,
                  r31_screen_trace=trace_pin, r31_plan=prepared["training_plan"], ranking_panel=panel_pin,
                  historical_coverage=prepared["coverage_ledger"], schedule=pin,
                  implementation=native_bank.pin(__file__)),
        source=_coverage(full), original_fit=_coverage(original_fit), eligible=_coverage(fit),
        alignment_omissions=[dict(loader=r["loader"], index=r["idx"], recipe_id=r["recipe_id"],
                                  parent_id=r["parent_id"]) for r in omitted],
        exclusion_accounting={k: _coverage(v) for k, v in dict(
            outer_check=outer, prior_train_monitor=prior, precision_quarantine=precision,
            non_solver_stages=excluded_stage, strict_parent=parent_removed, inherited_stage_failures=other_rejected,
            monitor_closure=monitor_removed, ranking_panel=panel_removed,
            additional_historical_failures=additional).items()},
        monitor_sample_parents=len(monitor_parents), monitor_sample_parent_exclusion=_coverage(monitored),
        ranking_panel_parents=len(panel_parents), stage_exclusion_sources_count=len(stages_rejected),
        forbidden_carriers=sorted(data.PROTECTED_TRAIN_CARRIERS), field_targets=False,
        seeds={key: plan[key] for key in ("seed", "monitor_seed", "model_seed")},
        policy=dict(hierarchy=sampling.HIERARCHICAL_REVISION, order="historical complete calibration updates, then "
                    "parent rounds; proportional origin/complexity/direction/stage and lineage/operator interleaving",
                    operator_burst_chunk=r3.BURST, replay=0, batch_size=BATCH, accumulation=ACCUMULATION),
        calibration_r31_zero_based_updates=prefix_slots,
        prefix_coverage={str(n): _coverage(list(chain.from_iterable(updates[:n])))
                         for n in (64, 128, 256, 512, 1024, 4096, 8192) if n < len(updates)},
        numerical=dict(data_r1_published_original_stage_resolved=len(full), strict_parent_threshold=STRICT_LIMIT,
                       eligible_both_source_stage_and_parent=len(fit), planned_historical_r31_fused_stage_pass=screened,
                       planned_r31_fused_stage_unknown=len(selected) - screened, r32_full_objective="NOT_RUN"),
        max_alignment_capacity=len(fit) - len(omitted), planned_updates=len(updates),
        planned_recipe_fraction=len(selected)/len(fit),
        updates_with_repeated_parent=sum(len({r["parent_id"] for r in u}) < WIDTH for u in updates),
        actual_optimizer_updates=0, actual_presentations_committed=0,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("r31", "panel", "screen"):
        parser.add_argument(f"--{name}", nargs=2, required=True, metavar=("PATH", "SHA256"))
    parser.add_argument("--rejection", action="append", nargs=2, default=[], metavar=("PATH", "SHA256"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    def make_pin(values):
        path, digest = values
        return dict(path=str(Path(path).resolve()), sha256=digest)

    print(json.dumps(prepare(r31_pin=make_pin(args.r31), panel_pin=make_pin(args.panel),
                             screen_pin=make_pin(args.screen), rejections=[make_pin(r) for r in args.rejection],
                             output=args.output.resolve())))


if __name__ == "__main__":
    main()
