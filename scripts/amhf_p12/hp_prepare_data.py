"""One read-only, resumable preparation program for an immutable HP DATA-R1 bank.

Build or bind a goal index, then pin one complete focused schedule, actual
planned composition and an empty/carry-forward committed coverage ledger.
Does not launch inference, training, optimizer updates or actual commits.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from scripts.amhf_p12.hp_checkpoint import matches_selected_checkpoint
from scripts.amhf_p12.hp_coverage import load as load_coverage, new_ledger, plan_identity, save_atomic
from scripts.amhf_p12.hp_focus import QUOTA_CONFIG
from scripts.amhf_p12.hp_goal_replay import SCHEMA as GOAL_SCHEMA, build_index
from scripts.amhf_p12.hp_training_window import build_window, read_monitor

SCHEMA = "vkm.amhf.hp-data-preparation/1"
AUDIT_WINDOWS = (64, 128, 256, 512)
EXCLUSION_SCHEMA = "amhf.r2.recipe-exclusion/1"


def audit_plan(plan, window_updates):
    from collections import Counter

    if type(window_updates) is not int or window_updates < 1:
        raise ValueError("Window size must be a positive number of updates")
    focus = plan["focus"]
    coverage = plan["coverage"]
    runs = plan["window"]
    monitor = plan.get("monitor")
    excluded = {}
    if monitor:
        _, monitor_data, excluded = read_monitor(monitor["path"], monitor["sha256"], plan["bank"]["sha256"], plan["seed"])
        want = dict(parents=monitor_data["fit_parent_count"], recipes=monitor_data["fit_eligible_stage_count"],
                    operator_links=monitor_data["fit_operator_links"])
        if (plan.get("fit_eligibility") != want or focus.get("fit_eligibility") != want
                or plan.get("model_seed") != monitor_data["model_seed"]
                or plan.get("monitor_seed") != monitor_data["monitor_seed"]):
            raise ValueError("Training plan changed the monitor seeds or fit population")
    if (coverage["population_scope"] != "FOCUSED_SUBSET" or not coverage["cycle_complete"]
            or plan["optimizer_updates"] != 0 or coverage["offset"] != 0
            or coverage["window_replay_presentations"] != 0 or len(runs) != plan["scheduled_updates"]):
        raise ValueError("Preparation requires one complete non-replayed focus cycle")
    seen, keys = set(), set()
    loader_to_operator, operator_to_loader = {}, {}
    parents = Counter()
    total_assignments, total_tags = Counter(), Counter()
    prefix_parents, prefix_operators = set(), set()
    windows = []
    full_update_size = plan["batch_size"] * plan["accumulation"]
    for start in range(0, len(runs), window_updates):
        origins, stages, operators, tags, assignments = (Counter() for _ in range(5))
        update_sizes = Counter()
        local_parents = set()
        count = 0
        for update in runs[start:start+window_updates]:
            if not update or len({batch["loader_group"] for batch in update}) != 1:
                raise ValueError("Each update must bind a single operator group")
            update_sizes[sum(len(batch["indices"]) for batch in update)] += 1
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
                    if monitor:
                        if row["parent_id"] in excluded.get(op, ()):
                            raise ValueError("Planned presentation entered the monitor exclusion closure")
                        qualified = row.get("goal_qualified")
                        if (type(qualified) is not bool or qualified != ("goal" in row["focus_tags"])
                                or qualified and plan.get("goal_replay") is None):
                            raise ValueError("Planned goal input lacks an exact qualification")
                        if len(seen) < 4096:
                            prefix_parents.add((op, row["parent_id"]))
                            prefix_operators.add(op)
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
        update_count = sum(update_sizes.values())
        total_assignments.update(assignments)
        total_tags.update(tags)
        windows.append(dict(update_start=start, update_end=min(start+window_updates, len(runs)),
                            planned_presentations=count, unique_parents=len(local_parents),
                            cumulative_unique_parents=len(parents), cumulative_unique_recipes=len(seen),
                            origin_counts=dict(origins), stage_counts=dict(stages), operator_counts=dict(operators),
                            quota_assignments=dict(assignments), tag_counts=dict(tags),
                            update_count=update_count, full_update_size=full_update_size,
                            full_updates=update_sizes[full_update_size],
                            partial_updates=update_count-update_sizes[full_update_size],
                            presentations_per_update={str(size): update_sizes[size] for size in sorted(update_sizes)},
                            min_presentations_per_update=min(update_sizes, default=0),
                            max_presentations_per_update=max(update_sizes, default=0),
                            mean_presentations_per_update=count/update_count if update_count else None))
    if (len(seen) != focus["selected_recipes"] or len(seen) != plan["scheduled_presentations"]
            or len(seen) != coverage["base_population"] or len(parents) != focus["selected_parents"]
            or max(parents.values(), default=0) > focus["parent_cap"]
            or total_assignments != Counter({k:v for k,v in focus["quota_assigned"].items() if v})
            or total_tags != Counter({k:v for k,v in focus["tag_counts"].items() if v})):
        raise ValueError("Actual planned inventory does not match the focus contract")
    effective_parents = len(seen)**2 / sum(n*n for n in parents.values()) if parents else 0.
    result = dict(status="EMPTY_SELECTION" if plan.get("status") == "EMPTY_SELECTION" else "PLANNED_ONLY",
                selection_reason=plan.get("selection_reason"), window_updates=window_updates, windows=windows,
                unique_recipes=len(seen), unique_parents=len(parents),
                effective_parent_count=effective_parents, max_recipes_per_parent=max(parents.values(), default=0),
                full_bank_recipes=focus["full_bank_recipes"], full_bank_parents=focus["full_bank_parents"],
                recipe_fraction=len(seen)/focus["full_bank_recipes"],
                parent_fraction=len(parents)/focus["full_bank_parents"],
                quota_config=QUOTA_CONFIG, quota_requested=focus["quota_requested"],
                quota_assigned=focus["quota_assigned"], quota_deficits=focus["quota_deficits"],
                tag_counts=focus["tag_counts"], shortfall=focus["shortfall"], optimizer_updates=0)
    if monitor:
        result.update(monitor=monitor, fit_eligibility=plan["fit_eligibility"],
                      first_4096=dict(presentations=min(len(seen), 4096), operator_links=len(prefix_operators),
                                      unique_parents=len(prefix_parents),
                                      passes=len(seen) >= 4096 and len(prefix_operators) >= 24 and len(prefix_parents) >= 1000))
    return result


def _publish(path, document):
    if path.exists():
        raise FileExistsError(path)
    save_atomic(path, document)


def _validate_resumed_plan(plan, source, checkpoint, goal_pin, ledger_pin, args, monitor_pin=None):
    if (plan["bank"] != source or plan["frozen_checkpoint"] != checkpoint
            or plan["focus_request"]["recipes"] != args.focus_recipes
            or plan["focus_request"]["parent_cap"] != args.parent_cap
            or plan.get("monitor") != monitor_pin
            or (plan.get("goal_replay") or {}).get("sha256") != (goal_pin or {}).get("sha256")
            or (plan.get("previous_coverage_ledger") or {}).get("sha256") != (ledger_pin or {}).get("sha256")
            or plan["focus_request"].get("post_selection_exclusion") != _exclusion_request(getattr(args, "exclusion", None))):
        raise ValueError("Resumed training plan differs from the requested preparation contract")


def read_exclusion(path, expected_sha256):
    """Read a pinned post-selection recipe exclusion document."""
    from scripts.amhf_p12 import native_bank as bank

    if bool(path) != bool(expected_sha256):
        raise ValueError("Recipe exclusion and SHA-256 must be supplied together")
    if path is None:
        return None
    pin = bank.pin(path)
    if pin["sha256"] != expected_sha256:
        raise ValueError("Recipe exclusion SHA-256 changed")
    document = bank.read(path)
    rows = document.get("recipes") if document.get("schema") == EXCLUSION_SCHEMA else None
    if (not isinstance(rows, list) or not rows
            or any(not isinstance(row, dict) or not isinstance(row.get("recipe_id"), str)
                   or not isinstance(row.get("reason"), str) or not row["reason"] for row in rows)):
        raise ValueError("Recipe exclusion requires a reason for every named recipe")
    return dict(pin=pin, sha256=pin["sha256"], recipe_ids=[row["recipe_id"] for row in rows])


def _exclusion_request(exclusion):
    if exclusion is None:
        return None
    return dict(sha256=exclusion["sha256"], recipe_ids=sorted(exclusion["recipe_ids"]))


def prepare(args):
    from scripts.amhf_p12 import native_bank as bank

    prepared_path = args.output / "PREPARED.json"
    if prepared_path.exists():
        raise FileExistsError(prepared_path)
    source, checkpoint = bank.pin(args.bank), bank.pin(args.checkpoint)
    if source["sha256"] != args.bank_sha256 or bank.read(args.bank)["schema"] != bank.HP_SCHEMA:
        raise ValueError("Preparation requires the exact HP DATA-R1 manifest")
    if not matches_selected_checkpoint(checkpoint["sha256"]):
        raise ValueError("Preparation requires the frozen selected checkpoint")
    prior_path = getattr(args, "coverage_ledger", None)
    prior_sha = getattr(args, "coverage_ledger_sha256", None)
    monitor_path = getattr(args, "monitor", None)
    monitor_sha = getattr(args, "monitor_sha256", None)
    monitor_pin, _, _ = read_monitor(monitor_path, monitor_sha, source["sha256"], args.seed)
    exclusion = read_exclusion(getattr(args, "exclude_recipes", None), getattr(args, "exclude_recipes_sha256", None))
    args.exclusion = exclusion
    if monitor_pin and args.with_goal:
        raise ValueError("A monitored fit plan can only use an existing pinned goal index")
    if (bool(args.goal_index) != bool(args.goal_index_sha256) or args.with_goal and args.goal_index
            or bool(prior_path) != bool(prior_sha)
            or min(args.focus_recipes, args.parent_cap, args.window_updates, args.batch_size, args.accumulation) < 1
            or args.seed < 0 or not 1 <= args.goal_per_lane <= 128):
        raise ValueError("Invalid preparation configuration")
    goal_path = args.goal_index
    goal_pin = bank.pin(goal_path) if goal_path is not None else None
    if goal_pin is not None and goal_pin["sha256"] != args.goal_index_sha256:
        raise ValueError("Existing goal index changed")
    prior_pin = bank.pin(prior_path) if prior_path is not None else None
    if prior_pin is not None and prior_pin["sha256"] != prior_sha:
        raise ValueError("Existing coverage ledger changed")
    if args.output.exists() and not args.output.is_dir():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    program = args.output / "PROGRAM.json"
    if any(args.output.iterdir()) and not program.exists():
        raise FileExistsError("Refusing to adopt a nonempty directory without PROGRAM.json")
    program_document = dict(schema=SCHEMA, bank=source, checkpoint=checkpoint, seed=args.seed,
                            focus_recipes=args.focus_recipes, parent_cap=args.parent_cap,
                            window_updates=args.window_updates, audit_windows=list(AUDIT_WINDOWS),
                            batch_size=args.batch_size, accumulation=args.accumulation,
                            quota_config=QUOTA_CONFIG, with_goal=args.with_goal,
                            goal_per_lane=args.goal_per_lane, external_goal_index=goal_pin,
                            previous_coverage_ledger=prior_pin, optimizer_updates=0,
                            actual_commit="NOT_PERFORMED_BY_PREPARATION")
    if monitor_pin:
        program_document["monitor"] = monitor_pin
    if exclusion is not None:
        program_document["recipe_exclusion"] = exclusion["pin"]
    if program.exists():
        if bank.read(program) != program_document:
            raise ValueError("Resume configuration differs from PROGRAM.json")
    else:
        _publish(program, program_document)
    if args.with_goal:
        goal_path = args.output / "GOAL_INDEX.json"
        if goal_path.exists():
            document = bank.read(goal_path)
            if (document.get("schema") != GOAL_SCHEMA or document.get("bank") != source
                    or document.get("per_lane") != args.goal_per_lane):
                raise ValueError("Resumed goal index differs from the preparation contract")
        else:
            _publish(goal_path, build_index(args.bank, args.bank_sha256, args.goal_per_lane))
        goal_pin = bank.pin(goal_path)
    plan_path, audit_path = args.output/"TRAINING_PLAN.json", args.output/"WINDOW_AUDIT.json"
    if plan_path.exists():
        plan = bank.read(plan_path)
        _validate_resumed_plan(plan, source, checkpoint, goal_pin, prior_pin, args, monitor_pin)
    else:
        plan = build_window(args.bank, args.checkpoint, updates=args.focus_recipes, seed=args.seed,
                            batch_size=args.batch_size, accumulation=args.accumulation,
                            goal_replay=goal_path, goal_replay_sha256=goal_pin["sha256"] if goal_pin else None,
                            focus_recipes=args.focus_recipes, focus_parent_cap=args.parent_cap,
                            coverage_ledger=prior_path, coverage_ledger_sha256=prior_sha,
                            monitor=monitor_path, monitor_sha256=monitor_sha,
                            exclusion=None if exclusion is None else dict(sha256=exclusion["sha256"],
                                                                          recipe_ids=exclusion["recipe_ids"]))
        _publish(plan_path, plan)
    audit = audit_plan(plan, args.window_updates)
    audit["alternative_window_audits"] = {str(size): audit_plan(plan, size)
                                           for size in AUDIT_WINDOWS if size != args.window_updates}
    if (bank.pin(args.bank) != source or bank.pin(args.checkpoint) != checkpoint
            or goal_pin is not None and bank.pin(goal_path) != goal_pin
            or prior_pin is not None and bank.pin(prior_path) != prior_pin
            or monitor_pin is not None and bank.pin(monitor_path) != monitor_pin
            or exclusion is not None and bank.pin(args.exclude_recipes) != exclusion["pin"]):
        raise ValueError("Preparation inputs changed")
    if audit_path.exists():
        if bank.read(audit_path) != audit:
            raise ValueError("Resumed window audit differs from the pinned plan")
    else:
        _publish(audit_path, audit)
    ledger_path = args.output/"COVERAGE_LEDGER.json"
    if ledger_path.exists():
        ledger = load_coverage(ledger_path)
        if ledger["plan_identity"] != plan_identity(plan):
            raise ValueError("Resumed coverage ledger binds another plan")
    else:
        previous = load_coverage(prior_path) if prior_path is not None else None
        ledger = new_ledger(plan, previous=previous)
        _publish(ledger_path, ledger)
    status = ("EMPTY_SELECTION" if audit["status"] == "EMPTY_SELECTION" else
              "PARTIAL_PLAN" if audit["shortfall"] else "PLAN_READY_NOT_TRAINING_READY")
    result = dict(schema=SCHEMA, status=status, selection_reason=audit.get("selection_reason"),
                  program=bank.pin(program), bank=source, checkpoint=checkpoint, goal_index=goal_pin,
                  training_plan=bank.pin(plan_path), window_audit=bank.pin(audit_path),
                  coverage_ledger=bank.pin(ledger_path), previous_coverage_ledger=prior_pin,
                  selected_recipes=audit["unique_recipes"], selected_parents=audit["unique_parents"],
                  quota_deficits=audit["quota_deficits"], optimizer_updates=0, actual_presentations_committed=0,
                  model_difficulty="NOT_MEASURED_BY_PREPARATION", independent_holdout="NOT_CREATED")
    if monitor_pin:
        result.update(monitor=monitor_pin, fit_eligibility=audit["fit_eligibility"], first_4096=audit["first_4096"])
    if exclusion is not None:
        result["recipe_exclusion"] = exclusion["pin"]
    _publish(prepared_path, result)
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
    parser.add_argument("--coverage-ledger", type=Path)
    parser.add_argument("--coverage-ledger-sha256")
    parser.add_argument("--monitor", type=Path)
    parser.add_argument("--monitor-sha256")
    parser.add_argument("--exclude-recipes", type=Path,
                        help="Pinned post-selection exclusion: selected recipes removed without replacement")
    parser.add_argument("--exclude-recipes-sha256")
    args = parser.parse_args()
    result = prepare(args)
    print(result["status"], result["selected_recipes"], result["selected_parents"], flush=True)


if __name__ == "__main__":
    main()
