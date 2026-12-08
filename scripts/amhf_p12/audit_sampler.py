"""Audit shuffled train presentation plans without executing mechanical or optimizer updates."""

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from hashlib import file_digest
import json
from pathlib import Path

from scripts.amhf_p12.sampling import (
    HIERARCHICAL_BURST_UPDATES,
    STAGE_REVISION,
    OperatorStratum,
    RecipeStratum,
    hierarchical_epoch,
    hierarchical_inputs,
    load_teacher_admission,
    stratified_epoch,
)


@dataclass
class Recipes:
    groups: list
    labels: list
    indices: list
    parents: list


def _sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _origin(row):
    mapping = {
        "accepted_predictor": "predictor",
        "spectral_motion": "spectral",
        "high_frequency": "distributed",
        "long_wave": "distributed",
        "upper_band": "distributed",
        "interface_patch": "interface",
        "local_nodal": "local",
        "local_dipole": "local",
    }
    return mapping[row["load_type"]]


def _v3_inputs(bank, audit, admission, bank_sha):
    pins = {row["file"]: row["sha256"] for row in _json(audit / "V3_AUDIT_MANIFEST.json")["files"]}
    for name in ("V3_PARENT_AUDIT.json", "V3_PARENT_READBACK.csv", "V3_DERIVED_INDEX.csv"):
        if _sha(audit / name) != pins[name]:
            raise ValueError(f"V3 audit readback was modified: {name}")
    receipt = _json(audit / "V3_PARENT_AUDIT.json")
    if receipt["bank_sha256"] != bank_sha:
        raise ValueError("V3 audit binds a different bank")
    masks = load_teacher_admission(admission, receipt["strict_ledger_sha256"], bank_sha)
    records = [row for row in _json(bank)["families"] if row["split"] == "train"]
    groups = []
    group_ids = {}
    for row in records:
        operator = row["matrix"]["matrix_digest"]
        key = row["family"], row["dt_s"], operator
        if key in group_ids or masks[key][0] != row["parent_tasks"]:
            raise ValueError("V3 train operator population changed")
        group_ids[key] = len(groups)
        groups.append(OperatorStratum(row["group"], operator, row["dt_s"], row["family"]))
    if set(group_ids) != masks.keys():
        raise ValueError("V3 strict admission includes a nontrain operator")
    admitted = {(group_ids[key], index) for key, (_, values) in masks.items() for index in values}
    parent_data = {}
    with (audit / "V3_PARENT_READBACK.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = row["family"], int(row["dt_s"]), row["matrix_digest"]
            item = group_ids[key], int(row["parent_index"])
            if (item in admitted) != (row["strict_eligible"] == "True"):
                raise ValueError("V3 strict admission disagrees with actual parent readback")
            if item in admitted:
                if item in parent_data:
                    raise ValueError("Duplicate V3 parent readback")
                rhs_norm = float(row["rhs_l2"])
                complexity = "rhs_below_one" if rhs_norm < 1 else "rhs_at_least_one"
                direction = row["load_type"]
                if row["physical_axis"]:
                    direction += "|" + row["physical_axis"]
                parent_data[item] = (_origin(row), complexity, direction, row["load_type"], row["sample_class"])
    if parent_data.keys() != admitted:
        raise ValueError("V3 parent readback lacks a strict recipe source")
    labels, indices, parents, legacy = ([[] for _ in groups] for _ in range(4))
    parent_stages = {}
    with (audit / "V3_DERIVED_INDEX.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = row["family"], int(row["dt_s"]), row["matrix_digest"]
            group = group_ids[key]
            parent = group, int(row["parent_index"])
            origin, complexity, direction, load_type, sample_class = parent_data[parent]
            index = int(row["candidate_index"])
            stage = int(row["stage"]) if row["stage"].isdigit() else row["stage"]
            parent_stages.setdefault(parent, set()).add(stage)
            if (row["load_type"] != load_type or index < masks[key][0]
                    or index >= records[group]["tasks"]):
                raise ValueError("V3 recipe has changed parent or solver stage")
            parent_id = f"{key[2]}:{parent[1]}"
            labels[group].append(RecipeStratum(origin, complexity, direction, stage, parent_id))
            indices[group].append(index)
            parents[group].append(parent_id)
            legacy[group].append((stage, sample_class))
    stages = {"protected", "global", "local", 0, 4, 12, 24, 48}
    if (parent_stages.keys() != admitted or any(value != stages for value in parent_stages.values())
            or sum(map(len, indices)) != len(admitted) * len(stages)):
        raise ValueError("V3 strict recipes do not close on the eight classical stages")
    return Recipes(groups, labels, indices, parents), legacy, pins


def _r1_inputs(bank, layers):
    from scripts.amhf_p12.native_bank import load_family

    groups, labels, indices, parents = [], [], [], []
    found_layers = set()
    for family in load_family(bank, "train"):
        eligible = []
        for index in family.supervised_indices():
            row = family.sample_metadata(index)
            layer = row["layer"]
            found_layers.add(layer)
            if not layers or layer in layers:
                eligible.append(index)
        if not eligible:
            continue
        description, group = hierarchical_inputs([family], [eligible])
        groups.append(group[0])
        labels.append(description[0])
        indices.append(eligible)
        parents.append([row.parent_id for row in description[0]])
    if not groups or set(layers) - found_layers:
        raise ValueError("A requested training layer has no qualified stage recipes")
    return Recipes(groups, labels, indices, parents)


def _one_summary(order, data, window_sizes, replay_offsets=()):
    population = {}
    for group_index, (group, labels, indices, parents) in enumerate(
            zip(data.groups, data.labels, data.indices, data.parents, strict=True)):
        for row, index, parent in zip(labels, indices, parents, strict=True):
            tags = {
                "lineage": group.lineage,
                "operator_dt": f"{group.carrier}|{group.dt_s}|{group.operator}",
                "physical_context": group.physical_binding or f"{group.lineage}|{group.carrier}|{group.dt_s}|{group.operator}",
                "matrix_dt": f"{group.dt_s}|{group.operator}",
                "origin": row.origin,
                "complexity": row.complexity,
                "direction": row.direction,
                "stage": str(row.stage),
            }
            key = group_index, index
            if key in population:
                raise ValueError("Duplicate eligible recipe")
            population[key] = parent, tags

    examples = [[(group, index) for group, batch in update for index in batch] for update in order]
    replay_offsets = set(replay_offsets)
    seen, seen_replay = set(), set()
    for i, update in enumerate(examples):
        if not update or len({group for group, _ in update}) != 1 or len(set(update)) != len(update):
            raise ValueError("Invalid heterogeneous or repeated batch")
        pairs = set(update)
        if i in replay_offsets:
            if not pairs <= seen or pairs & seen_replay:
                raise ValueError("Replay crosses the train schedule or repeats a replay recipe")
            seen_replay.update(pairs)
        else:
            if pairs & seen:
                raise ValueError("A base recipe is repeated")
            seen.update(pairs)
    if seen != population.keys():
        raise ValueError("Base schedule does not cover the exact eligible population")

    all_parents = {parent for parent, tags in population.values()}
    global_counts = {axis: Counter() for axis in next(iter(population.values()))[1]}
    recipe_total = len(population)
    windows = {}
    for width in window_sizes:
        accumulated_recipes, accumulated_parents = set(), set()
        rows = []
        presentations_so_far = 0
        for start in range(0, len(examples), width):
            slot = examples[start:start + width]
            counts = {key: Counter() for key in global_counts}
            used_recipes = {key for update in slot for key in update}
            used_parents = {population[key][0] for key in used_recipes}
            accumulated_recipes.update(used_recipes)
            accumulated_parents.update(used_parents)
            n = sum(map(len, slot))
            presentations_so_far += n
            for update in slot:
                for key in update:
                    for axis, value in population[key][1].items():
                        counts[axis][value] += 1
            rows.append(dict(start_update=start, updates=len(slot), presentations=n,
                             parents=len(used_parents), recipes=len(used_recipes),
                             cumulative_parents=len(accumulated_parents),
                             cumulative_parent_coverage=len(accumulated_parents) / len(all_parents),
                             cumulative_unique_recipes=len(accumulated_recipes),
                             cumulative_recipe_coverage=len(accumulated_recipes) / recipe_total,
                             effective_epoch=presentations_so_far / recipe_total,
                             distributions={axis: dict(counter) for axis, counter in counts.items()}))
        windows[str(width)] = rows

    for update in examples:
        for key in update:
            for axis, value in population[key][1].items():
                global_counts[axis][value] += 1
    presentations = sum(map(len, examples))
    group_order = [items[0][0] for items in examples]
    matrix_order = [(data.groups[group].operator, data.groups[group].dt_s) for group in group_order]
    context_switches = sum(a != b for a, b in zip(group_order, group_order[1:]))
    matrix_switches = sum(a != b for a, b in zip(matrix_order, matrix_order[1:]))
    return dict(
        optimizer_updates=0,
        scheduled_updates=len(order),
        eligible_unique_recipes=recipe_total,
        eligible_unique_parents=len(all_parents),
        full_coverage=True,
        scheduled_presentations=presentations,
        static_replay_presentations=len(seen_replay),
        effective_epoch=presentations / recipe_total,
        operator_switches=context_switches,
        physical_context_switches=context_switches,
        original_csr_dt_switches=matrix_switches,
        updates_per_operator_run=len(order) / (context_switches + 1),
        full_distributions={axis: {key: {"count": value, "share": value / presentations}
                                   for key, value in counts.items()} for axis, counts in global_counts.items()},
        windows=windows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--bank-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--v3-audit", type=Path)
    parser.add_argument("--teacher-admission", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epoch", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accumulation", type=int, default=1)
    parser.add_argument("--burst-updates", type=int, default=HIERARCHICAL_BURST_UPDATES)
    parser.add_argument("--replay-percent", type=int, default=0)
    parser.add_argument("--layer", action="append", default=[], help="Select named TRAIN layers before scheduling")
    args = parser.parse_args()
    if (args.v3_audit is None) != (args.teacher_admission is None):
        parser.error("The frozen V3 index needs its strict teacher admission")
    if args.v3_audit and args.layer:
        parser.error("The frozen V3 index has no R1 training layers")
    bank_sha = _sha(args.bank)
    if bank_sha != args.bank_sha256:
        raise ValueError("The exact sampler input bank changed")
    sizes = 64, 256, 512
    if args.v3_audit is not None:
        data, legacy, pins = _v3_inputs(args.bank, args.v3_audit, args.teacher_admission, bank_sha)
    else:
        data = _r1_inputs(args.bank, args.layer)

    options = dict(operator_groups=data.groups, eligible_indices=data.indices,
                   burst_updates=args.burst_updates, bank_sha256=bank_sha,
                   replay_percent=args.replay_percent,
                   replay_eligible=data.indices if args.replay_percent else None)
    config = data.labels, args.seed, args.epoch, args.batch_size, args.accumulation
    order, state = hierarchical_epoch(*config, **options)
    report = _one_summary(order, data, sizes, state["window_replay_update_offsets"])
    cursor, offset = None, 0
    for width in sizes:
        limit = min(len(order), offset + width)
        window, partial = hierarchical_epoch(*config, max_updates=width, cursor=cursor, **options)
        if window != order[offset:limit] or partial["next_cursor"]["update_offset"] != limit:
            raise ValueError("Window resume disagrees with the complete coverage schedule")
        offset, cursor = limit, partial["next_cursor"]
    report["resume_checked_through_updates"] = offset
    result = {"schema": "vkm.amhf.p12.sampling-audit/1", "seed": args.seed, "cycle": args.epoch,
              "bank_sha256": bank_sha, "layers": args.layer,
              "scheduler": state, "hierarchical": report}
    if args.v3_audit is not None:
        old_order, old_state = stratified_epoch(legacy, *config[1:], revision=STAGE_REVISION,
                                               eligible_indices=data.indices)
        result["v3_index_pins"] = pins
        result["v3_baseline_scheduler"] = old_state
        result["v3_baseline"] = _one_summary(old_order, data, sizes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
