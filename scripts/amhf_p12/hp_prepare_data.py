"""One read-only preparation program for an immutable HP DATA-R1 bank.

Build or bind a goal index, then pin one complete focused schedule and its
actual planned window composition. Does not launch inference or training.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from scripts.amhf_p12.hp_checkpoint import matches_selected_checkpoint
from scripts.amhf_p12.hp_goal_replay import build_index
from scripts.amhf_p12.hp_training_window import build_window

SCHEMA = "vkm.amhf.hp-data-preparation/1"


def audit_plan(plan, window_updates):
    if type(window_updates) is not int or window_updates < 1:
        raise ValueError("Window size must be a positive number of updates")
    focus = plan["focus"]
    coverage = plan["coverage"]
    runs = plan["window"]
    if (coverage["population_scope"] != "FOCUSED_SUBSET" or not coverage["cycle_complete"]
            or plan["optimizer_updates"] != 0 or coverage["offset"] != 0
            or coverage["window_replay_presentations"] != 0 or len(runs) != plan["scheduled_updates"]):
        raise ValueError("Preparation requires one complete non-replayed focus cycle")
    seen, keys = set(), set()
    loader_to_operator, operator_to_loader = {}, {}
    parents = Counter()
    total_assignments, total_tags = Counter(), Counter()
    windows = []
    for start in range(0, len(runs), window_updates):
        origins, stages, operators, tags, assignments = (Counter() for _ in range(5))
        local_parents = set()
        count = 0
        for update in runs[start:start+window_updates]:
            if not update or len({batch["loader_group"] for batch in update}) != 1:
                raise ValueError("Each update must bind a single operator group")
            for batch in update:
                for index, row in zip(batch["indices"], batch["recipes"], strict=True):
                    key = (batch["loader_group"], index)
                    rid = row["recipe_id"]
                    op = row["operator_id"]
                    if (loader_to_operator.setdefault(key[0], op) != op
                            or operator_to_loader.setdefault(op, key[0]) != key[0]):
                        raise ValueError("Planned loader group changed its operator binding")
                    if (rid in seen or key in keys or row["carrier"] in {"B08", "B20", "B23"}
                            or row["stage"] is None or row["stage_id"] is None):
                        raise ValueError("Duplicate or protected planned recipe")
                    seen.add(rid)
                    keys.add(key)
                    parents[row["parent_id"]] += 1
                    local_parents.add(row["parent_id"])
                    origins[row["origin"]] += 1
                    stages[str(row["stage"])] += 1
                    operators[row["operator_id"]] += 1
                    tags.update(row["focus_tags"])
                    assignments[row["focus_assignment"]] += 1
                    count += 1
        total_assignments.update(assignments)
        total_tags.update(tags)
        windows.append(dict(update_start=start, update_end=min(start+window_updates, len(runs)),
                            planned_presentations=count, unique_parents=len(local_parents),
                            cumulative_unique_parents=len(parents), cumulative_unique_recipes=len(seen),
                            origin_counts=dict(origins), stage_counts=dict(stages), operator_counts=dict(operators),
                            quota_assignments=dict(assignments), tag_counts=dict(tags)))
    if (not seen or len(seen) != focus["selected_recipes"] or len(seen) != plan["scheduled_presentations"]
            or len(seen) != coverage["base_population"] or len(parents) != focus["selected_parents"]
            or max(parents.values()) > focus["parent_cap"]
            or total_assignments != Counter({k:v for k,v in focus["quota_assigned"].items() if v})
            or total_tags != Counter({k:v for k,v in focus["tag_counts"].items() if v})):
        raise ValueError("Actual planned inventory does not match the focus contract")
    effective_parents = len(seen)**2 / sum(n*n for n in parents.values())
    return dict(status="PLANNED_ONLY", window_updates=window_updates, windows=windows,
                unique_recipes=len(seen), unique_parents=len(parents),
                effective_parent_count=effective_parents, max_recipes_per_parent=max(parents.values()),
                full_bank_recipes=focus["full_bank_recipes"], full_bank_parents=focus["full_bank_parents"],
                recipe_fraction=len(seen)/focus["full_bank_recipes"],
                parent_fraction=len(parents)/focus["full_bank_parents"],
                quota_requested=focus["quota_requested"], quota_assigned=focus["quota_assigned"],
                quota_deficits=focus["quota_deficits"], tag_counts=focus["tag_counts"],
                shortfall=focus["shortfall"], optimizer_updates=0)


def prepare(args):
    from scripts.amhf_p12 import native_bank as bank

    source, checkpoint = bank.pin(args.bank), bank.pin(args.checkpoint)
    if source["sha256"] != args.bank_sha256 or bank.read(args.bank)["schema"] != bank.HP_SCHEMA:
        raise ValueError("Preparation requires the exact HP DATA-R1 manifest")
    if not matches_selected_checkpoint(checkpoint["sha256"]):
        raise ValueError("Preparation requires the frozen selected checkpoint")
    if (bool(args.goal_index) != bool(args.goal_index_sha256) or args.with_goal and args.goal_index
            or min(args.focus_recipes, args.parent_cap, args.window_updates, args.batch_size, args.accumulation) < 1
            or args.seed < 0 or not 1 <= args.goal_per_lane <= 128):
        raise ValueError("Invalid preparation configuration")
    goal_path = args.goal_index
    goal_pin = bank.pin(goal_path) if goal_path is not None else None
    if goal_pin is not None and goal_pin["sha256"] != args.goal_index_sha256:
        raise ValueError("Existing goal index changed")
    args.output.mkdir(parents=True, exist_ok=False)
    program = args.output / "PROGRAM.json"
    bank.put(program, dict(schema=SCHEMA, bank=source, checkpoint=checkpoint, seed=args.seed,
                           focus_recipes=args.focus_recipes, parent_cap=args.parent_cap,
                           window_updates=args.window_updates, batch_size=args.batch_size,
                           accumulation=args.accumulation, with_goal=args.with_goal,
                           goal_per_lane=args.goal_per_lane, external_goal_index=goal_pin,
                           optimizer_updates=0))
    if args.with_goal:
        goal_path = args.output / "GOAL_INDEX.json"
        bank.put(goal_path, build_index(args.bank, args.bank_sha256, args.goal_per_lane))
        goal_pin = bank.pin(goal_path)
    plan = build_window(args.bank, args.checkpoint, updates=args.focus_recipes, seed=args.seed,
                        batch_size=args.batch_size, accumulation=args.accumulation,
                        goal_replay=goal_path, goal_replay_sha256=goal_pin["sha256"] if goal_pin else None,
                        focus_recipes=args.focus_recipes, focus_parent_cap=args.parent_cap)
    audit = audit_plan(plan, args.window_updates)
    if (bank.pin(args.bank) != source or bank.pin(args.checkpoint) != checkpoint
            or goal_pin is not None and bank.pin(goal_path) != goal_pin):
        raise ValueError("Preparation inputs changed")
    plan_path, audit_path = args.output/"TRAINING_PLAN.json", args.output/"WINDOW_AUDIT.json"
    bank.put(plan_path, plan)
    bank.put(audit_path, audit)
    result = dict(schema=SCHEMA, status="PARTIAL_PLAN" if audit["shortfall"] else "PLAN_READY_NOT_TRAINING_READY",
                  program=bank.pin(program), bank=source, checkpoint=checkpoint, goal_index=goal_pin,
                  training_plan=bank.pin(plan_path), window_audit=bank.pin(audit_path),
                  selected_recipes=audit["unique_recipes"], selected_parents=audit["unique_parents"],
                  quota_deficits=audit["quota_deficits"], optimizer_updates=0,
                  model_difficulty="NOT_MEASURED_BY_PREPARATION",
                  independent_holdout="NOT_CREATED")
    bank.put(args.output/"PREPARED.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bank-sha256", required=True)
    parser.add_argument("--focus-recipes", type=int, default=4096)
    parser.add_argument("--parent-cap", type=int, default=2)
    parser.add_argument("--window-updates", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accumulation", type=int, default=1)
    parser.add_argument("--seed", type=int, default=261211)
    parser.add_argument("--with-goal", action="store_true")
    parser.add_argument("--goal-per-lane", type=int, default=16)
    parser.add_argument("--goal-index", type=Path)
    parser.add_argument("--goal-index-sha256")
    args = parser.parse_args()
    result = prepare(args)
    print(result["status"], result["selected_recipes"], result["selected_parents"], flush=True)


if __name__ == "__main__":
    main()
