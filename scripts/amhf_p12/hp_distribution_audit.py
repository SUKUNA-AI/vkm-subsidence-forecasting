"""Metadata-only A/B/C/D distribution audit on one presentation budget.

A: natural bank order; B: hierarchical full bank; C: focused without goal
selection; D: focused with goal selection. No vectors, model inference,
optimizer updates, difficulty inference or quality claims are produced.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from itertools import islice
import json
from pathlib import Path

from scripts.amhf_p12 import native_bank as bank
from scripts.amhf_p12.hp_checkpoint import matches_selected_checkpoint
from scripts.amhf_p12.hp_coverage import save_atomic
from scripts.amhf_p12.hp_focus import QUOTA_CONFIG, recipe_from_metadata, select_focus
from scripts.amhf_p12.hp_goal_replay import bind_family_replay, replay_entries
from scripts.amhf_p12.hp_training_window import RECIPE_FIELDS
from scripts.amhf_p12.sampling import hierarchical_epoch, hierarchical_inputs

SCHEMA = "vkm.amhf.hp-distribution-audit/1"
WINDOW_UPDATES = (64, 256, 512)


def _distribution(counts, total):
    return {str(key): dict(count=value, fraction=value/total if total else None)
            for key, value in sorted(counts.items(), key=lambda item: str(item[0]))}


def _summary(pairs, lookup, supply=None):
    rows = [lookup[key] for key in pairs]
    total = len(rows)
    parents = Counter(row["parent_id"] for row in rows)
    recipes = {row["recipe_id"] for row in rows}
    origins = Counter(row["origin"] for row in rows)
    stages = Counter(str(row["stage"]) for row in rows)
    operators = Counter(row["operator_id"] for row in rows)
    lineages = Counter(row["lineage"] for row in rows)
    tags = Counter(tag for row in rows for tag in row["focus_tags"])
    intersections = Counter("+".join(row["focus_tags"]) if row["focus_tags"] else "untagged" for row in rows)
    tag_parents = {tag: len({row["parent_id"] for row in rows if tag in row["focus_tags"]})
                   for tag in QUOTA_CONFIG["shares"] if tag != "base"}
    result = dict(presentations=total, unique_recipes=len(recipes), unique_parents=len(parents),
                  repeats=total-len(recipes),
                  effective_parent_count=total*total/sum(n*n for n in parents.values()) if parents else 0.,
                  max_presentations_per_parent=max(parents.values(), default=0),
                  parent_concentration=max(parents.values(), default=0)/total if total else 0.,
                  origins=_distribution(origins, total), stages=_distribution(stages, total),
                  hard_horizons=_distribution(Counter({k:v for k,v in stages.items() if k.startswith("model_")}), total),
                  operators=_distribution(operators, total), lineages=_distribution(lineages, total),
                  rare_strata=_distribution(tags, total), tag_parent_counts=tag_parents,
                  tag_intersections=_distribution(intersections, total))
    if supply is not None:
        result["tag_supply_coverage"] = {
            tag: dict(recipes=tags[tag], recipe_supply=supply[tag]["recipes"],
                      recipe_fraction=tags[tag]/supply[tag]["recipes"] if supply[tag]["recipes"] else None,
                      parents=tag_parents[tag], parent_supply=supply[tag]["parents"],
                      parent_fraction=tag_parents[tag]/supply[tag]["parents"] if supply[tag]["parents"] else None)
            for tag in tag_parents}
    return result


def _with_windows(pairs, lookup, batch_size, supply=None):
    result = _summary(pairs, lookup, supply)
    result["local_windows"] = {}
    for updates in WINDOW_UPDATES:
        width = updates * batch_size
        windows = []
        for start in range(0, len(pairs), width):
            part = pairs[start:start+width]
            windows.append(dict(presentation_start=start, presentation_end=start+len(part),
                                **_summary(part, lookup)))
        result["local_windows"][str(updates)] = windows
    return result


def _hierarchical(labels, groups, lookup, budget, seed, batch_size, accumulation):
    order, state = hierarchical_epoch(labels, seed, 0, batch_size, accumulation, operator_groups=groups,
                                      max_updates=None, bank_sha256=None)
    pairs = [(group, index) for update in order for group, batch in update for index in batch][:budget]
    if len(pairs) != budget:
        raise ValueError(f"Comparable audit budget was not reached: {len(pairs)} < {budget}")
    return pairs, state


def build_comparison(manifest, checkpoint, goal_index, goal_index_sha256, *, budget=4096,
                     seed=261211, batch_size=2, accumulation=1, parent_cap=2, pinned_plan=None):
    if budget < 1 or budget % (batch_size * accumulation):
        raise ValueError("Audit budget must contain complete physical accumulation groups")
    source, weights, goal_pin = bank.pin(manifest), bank.pin(checkpoint), bank.pin(goal_index)
    if goal_pin["sha256"] != goal_index_sha256 or not matches_selected_checkpoint(weights["sha256"]):
        raise ValueError("Distribution audit inputs do not match their pins")
    if bank.read(manifest)["schema"] != bank.HP_SCHEMA:
        raise ValueError("Distribution audit requires an HP DATA-R1 manifest")
    pending = replay_entries(bank.read(goal_index), source["sha256"])
    labels, groups, lookup, focus_rows = [], [], {}, []
    for family in bank.load_family(manifest, "train"):
        eligible = family.supervised_indices()
        goal_selected = bind_family_replay(pending, family)
        if not eligible:
            continue
        strata, operator = hierarchical_inputs([family], [eligible])
        group = len(groups)
        labels.extend(strata)
        groups.extend(operator)
        for index, stratum in zip(eligible, strata[0], strict=True):
            raw = family.sample_metadata(index)
            measured = recipe_from_metadata(group, index, raw, index in goal_selected)
            selecting_without_goal = recipe_from_metadata(group, index, raw, False)
            row = {key: raw[key] for key in RECIPE_FIELDS}
            row.update({key: raw[key] for key in ("origin", "complexity", "direction", "lineage") if key in raw})
            row.update(operator_id=family.record["operator_id"], focus_tags=list(measured.tags))
            lookup[group, index] = row
            focus_rows.append((selecting_without_goal, measured))
    if pending:
        raise ValueError("Goal index contains foreign operators")
    if not groups or len(lookup) < budget:
        raise ValueError("Insufficient admitted bank inventory")
    natural = list(islice(sorted(lookup), budget))
    hierarchical, _ = _hierarchical(labels, groups, lookup, budget, seed, batch_size, accumulation)
    selected_c, report_c = select_focus([row[0] for row in focus_rows], budget, seed=seed, parent_cap=parent_cap)
    selected_d, report_d = select_focus([row[1] for row in focus_rows], budget, seed=seed, parent_cap=parent_cap)
    variants = {"A_natural": natural, "B_hierarchical": hierarchical}
    reports = {}
    for name, selected, report in (("C_focused", selected_c, report_c), ("D_focused_goal", selected_d, report_d)):
        active = [group for group in range(len(groups)) if any(key[0] == group for key in selected)]
        active_labels = [[replace(row, complexity=f"focus/{selected[group, row.recipe_index]}/{row.complexity}")
                          for row in labels[group] if (group, row.recipe_index) in selected]
                         for group in active]
        pairs, _ = _hierarchical(active_labels, [groups[group] for group in active], lookup,
                                 budget, seed, batch_size, accumulation)
        variants[name] = [(active[group], index) for group, index in pairs]
        reports[name] = report
    pinned_reproducibility = "NOT_PROVIDED"
    if pinned_plan is not None:
        pinned = [row["recipe_id"] for update in pinned_plan["window"] for batch in update for row in batch["recipes"]]
        actual = [lookup[key]["recipe_id"] for key in variants["D_focused_goal"]]
        if actual != pinned:
            raise ValueError("Recomputed focused goal plan differs from the pinned preparation plan")
        pinned_reproducibility = "EXACT_RECIPE_ORDER_MATCH"
    supply = report_d["supply"]
    result = dict(schema=SCHEMA, status="PLANNED_DISTRIBUTION_ONLY", bank=source, checkpoint=weights,
                  goal_index=goal_pin, budget=budget, seed=seed, batch_size=batch_size,
                  accumulation=accumulation, parent_cap=parent_cap, quota_config=QUOTA_CONFIG,
                  full_bank_recipes=len(lookup), full_bank_parents=len({row["parent_id"] for row in lookup.values()}),
                  variants={name: _with_windows(pairs, lookup, batch_size, supply) for name, pairs in variants.items()},
                  focus_reports=reports, focused_goal_reproducibility=pinned_reproducibility,
                  difficulty_aware="NOT_RUN_NO_QUALIFIED_DIFFICULTY_MEASUREMENTS",
                  optimizer_updates=0, model_quality_inference="NOT_PERFORMED",
                  scope="composition and coverage only; HARD is model-stage origin, not measured difficulty")
    if bank.pin(manifest) != source or bank.pin(checkpoint) != weights or bank.pin(goal_index) != goal_pin:
        raise ValueError("Distribution audit inputs changed during analysis")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("goal_index", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--goal-index-sha256", required=True)
    parser.add_argument("--budget", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=261211)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accumulation", type=int, default=1)
    parser.add_argument("--parent-cap", type=int, default=2)
    parser.add_argument("--pinned-plan", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    pinned = bank.read(args.pinned_plan) if args.pinned_plan else None
    result = build_comparison(args.bank, args.checkpoint, args.goal_index, args.goal_index_sha256,
                              budget=args.budget, seed=args.seed, batch_size=args.batch_size,
                              accumulation=args.accumulation, parent_cap=args.parent_cap, pinned_plan=pinned)
    save_atomic(args.output, result)
    print(json.dumps({name: dict(unique_parents=row["unique_parents"], unique_recipes=row["unique_recipes"])
                      for name, row in result["variants"].items()}), flush=True)


if __name__ == "__main__":
    main()
