"""Pin a representative HP training window without creating an optimizer."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

from scripts.amhf_p12 import native_bank as bank
from scripts.amhf_p12.hp_checkpoint import CHECKPOINT_STEP, matches_selected_checkpoint
from scripts.amhf_p12.hp_coverage import REVISION as COVERAGE_REVISION, load as load_coverage, preferences
from scripts.amhf_p12.hp_focus import REVISION as FOCUS_REVISION, SHARES, recipe_from_metadata, select_focus
from scripts.amhf_p12.hp_goal_replay import bind_family_replay, replay_entries
from scripts.amhf_p12.hp_storage import HPFamilyData
from scripts.amhf_p12.sampling import HIERARCHICAL_REVISION, hierarchical_epoch, hierarchical_inputs

RECIPE_FIELDS = ("layer", "parent_id", "recipe_id", "stage_id", "carrier",
                 "operator_sha256", "dt_s", "stage")
MONITOR_SCHEMA = "amhf.cold-r2.train-monitor/1"


def read_monitor(path, expected, bank_sha, seed):
    """Bind the fit closure to the requested bank and sampler seed."""
    if bool(path) != bool(expected):
        raise ValueError("Monitor artifact and SHA-256 must be supplied together")
    if path is None:
        return None, None, {}
    path = Path(path).resolve()
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError("Monitor artifact SHA-256 changed")
    try:
        data = json.loads(raw)
        seeds = (data["monitor_seed"], data["model_seed"], data["sampler_seed"])
        if (data["schema"] != MONITOR_SCHEMA or data["status"] != "PINNED_FIT_ALL_LINKS_METADATA"
                or data["source_split"] != "train" or data["source_view"] != "combined"
                or data["snapshot_sha256"] != bank_sha or data["sampler_seed"] != seed
                or len(set(seeds)) != 3 or any(type(value) is not int or value < 0 for value in seeds)):
            raise ValueError("Monitor does not bind this TRAIN bank and sampler")
        excluded = defaultdict(set)
        for row in data["fit_excluded_parents"]:
            op, parent = row["operator_id"], row["parent_id"]
            if not isinstance(op, str) or not op or not isinstance(parent, str) or not parent or parent in excluded[op]:
                raise ValueError("Invalid or duplicate monitor exclusion")
            excluded[op].add(parent)
        recipes = data["monitor_recipes"]
        keys = {(row["operator_id"], row["parent_id"]) for row in recipes}
        if (len(recipes) != len(keys) or len(keys) != data["monitor_count"] or not keys
                or any(parent not in excluded.get(op, ()) for op, parent in keys)
                or any(row["carrier"] in {"B08", "B20", "B23"} for row in recipes)):
            raise ValueError("Monitor recipe is duplicated, protected or outside its exclusion closure")
    except (KeyError, TypeError) as error:
        raise ValueError("Invalid monitor artifact schema") from error
    return dict(path=str(path), sha256=expected), data, dict(excluded)


class _MetadataFamily:
    """The existing native recipe assignments without reading numeric arrays."""

    def __init__(self, root, record):
        self.record = record
        self.hp_data = HPFamilyData(root, record)

    def sample_metadata(self, index):
        return self.hp_data.metadata(index)

    def supervised_indices(self):
        return range(self.record["parent_tasks"], self.record["tasks"])


def _previous_contract(previous, contract):
    if previous.get("schema") != "vkm.amhf.hp-representative-window/1":
        raise ValueError("Previous window has an incompatible schema")
    old_focus = previous.get("focus_request")
    if old_focus is not None:
        old_focus = dict(old_focus)
        # These optional fields did not exist in the initial focused-window format.
        old_focus.setdefault("coverage_revision", None)
        old_focus.setdefault("previous_ledger_sha256", None)
    old = dict(bank_sha=previous["bank"]["sha256"],
               checkpoint_sha=previous["frozen_checkpoint"]["sha256"],
               sampler_revision=previous["sampler_revision"], seed=previous["seed"],
               cycle=previous.get("cycle", previous["coverage"]["cycle"]),
               batch_size=previous["batch_size"], accumulation=previous["accumulation"],
               replay_percent=previous.get("replay_percent", previous["coverage"].get("static_replay_percent_cap", 0)),
               goal_sha=(previous.get("goal_replay") or {}).get("sha256"),
               monitor_sha=(previous.get("monitor") or {}).get("sha256"),
               focus_request=old_focus)
    if old != contract:
        raise ValueError("Previous window changed the bank, weights, cycle, sampler or focus/replay policy")
    return previous["coverage"]["next_cursor"]


def build_window(manifest, checkpoint, *, updates, seed, batch_size, accumulation, cursor=None,
                 goal_replay=None, goal_replay_sha256=None, replay_percent=0,
                 focus_recipes=None, focus_parent_cap=2, cycle=0, previous=None,
                 coverage_ledger=None, coverage_ledger_sha256=None, monitor=None, monitor_sha256=None,
                 exclusion=None):
    """Plan one representative window.

    exclusion: optional pinned post-selection exclusion, a dict with the
    exclusion document's sha256 and its recipe_ids. Focus selection runs
    unchanged; the named recipes must be selected and are then removed
    without replacement, so no unscreened recipe enters the plan. The pin
    enters the focus request and with it the plan identity.
    """
    source = bank.pin(manifest)
    weights = bank.pin(checkpoint)
    if not matches_selected_checkpoint(weights["sha256"]):
        raise ValueError("An R1 window must bind the exact frozen selected checkpoint")
    document = bank.read(manifest)
    if document["schema"] != bank.HP_SCHEMA:
        raise ValueError("An R1 window requires a qualified HP view")
    monitor_ref, monitor_data, excluded = read_monitor(monitor, monitor_sha256, source["sha256"], seed)
    if monitor_ref:
        if cursor is not None:
            raise ValueError("A monitored continuation requires the previous window with its monitor pin")
        bank.validate_split(document)
        if (document.get("status") != "DATA_ONLY" or document.get("no_field_targets") is not True
                or any(row["split"] != "train" or row["family"] in {"B08", "B20", "B23"}
                       for row in document["families"])):
            raise ValueError("A monitored window requires the source DATA-ONLY TRAIN view")
        fit_bindings = {row["operator_id"]: (row["fit_parents"], row["fit_eligible_stages"])
                        for row in monitor_data["fit_bindings"]}
        if (len(fit_bindings) != len(monitor_data["fit_bindings"])
                or set(fit_bindings) != {row["operator_id"] for row in document["families"]}
                or not set(excluded) <= set(fit_bindings)):
            raise ValueError("Monitor fit bindings differ from the source operator inventory")
        fit_eligibility = dict(parents=sum(count[0] for count in fit_bindings.values()),
                               recipes=sum(count[1] for count in fit_bindings.values()),
                               operator_links=len(fit_bindings))
        if fit_eligibility != dict(parents=monitor_data["fit_parent_count"],
                                   recipes=monitor_data["fit_eligible_stage_count"],
                                   operator_links=monitor_data["fit_operator_links"]):
            raise ValueError("Monitor fit population count changed")
    focus = focus_recipes is not None
    if focus and (type(focus_recipes) is not int or focus_recipes < 1
                  or type(focus_parent_cap) is not int or focus_parent_cap < 1):
        raise ValueError("Focus budget and parent cap must be positive integers")
    if bool(goal_replay) != bool(goal_replay_sha256):
        raise ValueError("Goal index and SHA-256 must be supplied together")
    if bool(coverage_ledger) != bool(coverage_ledger_sha256):
        raise ValueError("Coverage ledger and SHA-256 must be supplied together")
    if coverage_ledger and not focus:
        raise ValueError("Cross-cycle focused planning requires a focused subset")
    if focus and replay_percent or replay_percent and not goal_replay:
        raise ValueError("Focus and static replay cannot be combined; replay requires a goal index")
    if goal_replay and not (focus or replay_percent):
        raise ValueError("Select focus or static replay when supplying a goal index")
    replay_ref = bank.pin(goal_replay) if goal_replay is not None else None
    if replay_ref is not None and replay_ref["sha256"] != goal_replay_sha256:
        raise ValueError("Goal replay index SHA-256 changed")
    ledger_ref = bank.pin(coverage_ledger) if coverage_ledger is not None else None
    ledger_document = None
    prior_coverage = None
    if ledger_ref is not None:
        if ledger_ref["sha256"] != coverage_ledger_sha256:
            raise ValueError("Coverage ledger SHA-256 changed")
        ledger_document = load_coverage(coverage_ledger)
        policy = ledger_document["policy"]
        if (ledger_document["bank"]["sha256"] != source["sha256"]
                or policy["revision"] != COVERAGE_REVISION
                or policy["sampler_revision"] != HIERARCHICAL_REVISION
                or policy["focus_revision"] != FOCUS_REVISION):
            raise ValueError("Coverage ledger does not bind this bank and focused policy")
        prior_coverage = preferences(ledger_document)
        if monitor_ref and any(parent in prior_coverage["parent_counts"] for group in excluded.values() for parent in group):
            raise ValueError("Prior coverage already exposes a monitor closure parent")
    if exclusion is not None:
        excluded_ids = exclusion.get("recipe_ids") if isinstance(exclusion, dict) else None
        if (not focus or not isinstance(exclusion.get("sha256"), str) or len(exclusion["sha256"]) != 64
                or not isinstance(excluded_ids, list) or not excluded_ids
                or len(set(excluded_ids)) != len(excluded_ids) or not all(isinstance(x, str) for x in excluded_ids)):
            raise ValueError("A recipe exclusion requires a focused plan, a pinned document and distinct recipe IDs")
    focus_request = (dict(revision=FOCUS_REVISION, recipes=focus_recipes, parent_cap=focus_parent_cap,
                          coverage_revision=COVERAGE_REVISION if ledger_document else None,
                          previous_ledger_sha256=coverage_ledger_sha256 if ledger_document else None)
                     if focus else None)
    if exclusion is not None:
        focus_request["post_selection_exclusion"] = dict(sha256=exclusion["sha256"],
                                                         recipe_ids=sorted(exclusion["recipe_ids"]))
    contract = dict(bank_sha=source["sha256"], checkpoint_sha=weights["sha256"],
                    sampler_revision=HIERARCHICAL_REVISION, seed=seed, cycle=cycle,
                    batch_size=batch_size, accumulation=accumulation, replay_percent=replay_percent,
                    goal_sha=goal_replay_sha256, monitor_sha=monitor_sha256, focus_request=focus_request)
    if previous is not None:
        if cursor is not None:
            raise ValueError("Supply previous window or raw cursor, not both")
        cursor = _previous_contract(previous, contract)
    pending = (replay_entries(bank.read(goal_replay), source["sha256"])
               if replay_ref is not None else None)
    indexed = []
    metadata = []
    focus_rows = []
    labels, groups, loader_groups = [], [], []
    families = ((_MetadataFamily(Path(manifest).parent, row) for row in document["families"])
                if monitor_ref else bank.load_family(manifest, "train"))
    for loader_index, family in enumerate(families):
        operator_id = family.record["operator_id"]
        eligible = family.supervised_indices()
        selected = bind_family_replay(pending, family) if pending is not None else set()
        if monitor_ref:
            blocked = excluded.get(operator_id, ())
            if not set(blocked) <= family.hp_data.parent_by_id.keys():
                raise ValueError("Monitor exclusion names a parent absent from the source binding")
            eligible = [index for index in eligible if family.hp_data.parents[family.hp_data.recipe(index)[0]][0]["parent_id"]
                        not in blocked]
            remaining = family.record["parent_tasks"] - len(blocked)
            if (remaining, len(eligible)) != fit_bindings[operator_id] or not remaining or not eligible:
                raise ValueError("Fit population no longer matches the monitor closure")
            selected.intersection_update(eligible)
        if not eligible:
            continue
        strata, operator = hierarchical_inputs([family], [eligible])
        group_index = len(groups)
        labels.extend(strata)
        groups.extend(operator)
        loader_groups.append(loader_index)
        indexed.append(selected)
        compact = {}
        for index in eligible:
            row = family.sample_metadata(index)
            compact[index] = {key: row[key] for key in RECIPE_FIELDS}
            compact[index].update({key: row[key] for key in ("origin", "complexity", "direction", "lineage",
                                                               "state_sha256") if key in row})
            compact[index]["operator_id"] = operator_id
            if monitor_ref:
                compact[index]["goal_qualified"] = index in selected
            if focus:
                recipe = recipe_from_metadata(group_index, index, row, index in selected)
                if monitor_ref and index not in selected and "goal" in recipe.tags:
                    recipe = replace(recipe, tags=tuple(tag for tag in recipe.tags if tag != "goal"))
                focus_rows.append(recipe)
        metadata.append(compact)
    if pending is not None and (pending or not any(indexed)):
        raise ValueError("Goal index contains foreign operators or no qualified recipes")
    if replay_ref is not None and bank.pin(goal_replay) != replay_ref:
        raise ValueError("Goal replay index changed during planning")
    if ledger_ref is not None and bank.pin(coverage_ledger) != ledger_ref:
        raise ValueError("Coverage ledger changed during planning")
    if monitor_ref is not None and bank.pin(monitor) != monitor_ref:
        raise ValueError("Monitor artifact changed during planning")
    active = list(range(len(groups)))
    assignments = focus_report = None
    if focus:
        assignments, focus_report = select_focus(focus_rows, focus_recipes, seed=seed,
                                                 cycle=cycle, parent_cap=focus_parent_cap,
                                                 coverage=prior_coverage)
        if exclusion is not None:
            located = {row.recipe_id: (row.group, row.index) for row in focus_rows}
            keys = [located.get(recipe_id) for recipe_id in exclusion["recipe_ids"]]
            if any(key is None or key not in assignments for key in keys):
                raise ValueError("A post-selection exclusion must name recipes selected by this focus plan")
            for key in keys:
                del assignments[key]
            chosen = [row for row in focus_rows if (row.group, row.index) in assignments]
            parent_counts = Counter(row.parent_id for row in chosen)
            assigned = Counter(assignments.values())
            tag_counts = Counter(tag for row in chosen for tag in row.tags)
            focus_report["post_selection_exclusion"] = dict(
                sha256=exclusion["sha256"], recipe_ids=sorted(exclusion["recipe_ids"]),
                selected_before_exclusion=focus_report["selected_recipes"],
                quota_assigned_before_exclusion=focus_report["quota_assigned"],
                replacement="NONE", supply_shortfall_scope="selection before exclusion")
            focus_report.update(
                selected_recipes=len(assignments), selected_parents=len(parent_counts),
                max_selected_per_parent=max(parent_counts.values(), default=0),
                quota_assigned={k: assigned[k] for k in SHARES},
                quota_deficits={k: max(0, focus_report["quota_requested"][k] - assigned[k]) for k in SHARES},
                tag_counts={k: tag_counts[k] for k in SHARES if k != "base"},
                operator_counts=dict(sorted(Counter(g for g, _ in assignments).items())))
        if monitor_ref:
            focus_report.update(full_bank_recipes=document["supervised_recipes"],
                                full_bank_parents=document["parent_tasks"], fit_eligibility=fit_eligibility)
        labels = [[replace(row, complexity=f"focus/{assignments[group, row.recipe_index]}/{row.complexity}")
                   for row in rows if (group, row.recipe_index) in assignments]
                  for group, rows in enumerate(labels)]
        active = [group for group in active if labels[group]]
    empty_focus = focus and not active
    if empty_focus:
        from scripts.amhf_p12.sampling import HIERARCHICAL_BURST_UPDATES

        reason = "NO_RECIPES_ELIGIBLE_UNDER_FOCUS_AND_COMMITTED_COVERAGE_POLICY"
        empty_identity = dict(revision=HIERARCHICAL_REVISION, bank_sha256=source["sha256"],
                              seed=seed, cycle=cycle, batch_size=batch_size, accumulation=accumulation,
                              focus_request=focus_request, status="EMPTY_SELECTION", reason=reason)
        if monitor_ref:
            empty_identity["monitor_sha256"] = monitor_sha256
        schedule_sha = sha256(json.dumps(empty_identity, sort_keys=True, separators=(",", ":"),
                                          ensure_ascii=False).encode("utf-8")).hexdigest()
        next_cursor = dict(revision=HIERARCHICAL_REVISION, schedule_sha256=schedule_sha, update_offset=0)
        if cursor is not None and cursor != next_cursor:
            raise ValueError("Resume cursor does not bind the empty focused schedule")
        order = []
        coverage = dict(revision=HIERARCHICAL_REVISION, schedule_sha256=schedule_sha,
                        inventory_sha256=schedule_sha, bank_sha256=source["sha256"], cycle=cycle,
                        mode="empty_focused_subset", total_updates=0, offset=0,
                        next_cursor=next_cursor, cycle_complete=True,
                        burst_updates=HIERARCHICAL_BURST_UPDATES, batch_size=batch_size,
                        accumulation=accumulation, base_population=0, available_per_operator=[],
                        base_seen=0, replay_seen=0, recipe_coverage=0., effective_epoch=0.,
                        parent_population=0, parents_seen=0, parent_coverage=None,
                        window_unique_parents=0, window_base_presentations=0,
                        window_replay_presentations=0, window_replay_update_offsets=[],
                        static_replay_percent_cap=replay_percent,
                        selection_status="EMPTY_SELECTION", selection_reason=reason)
    else:
        order, coverage = hierarchical_epoch([labels[g] for g in active], seed, cycle, batch_size, accumulation,
                                             operator_groups=[groups[g] for g in active], max_updates=updates,
                                             cursor=cursor, bank_sha256=source["sha256"],
                                             replay_percent=replay_percent,
                                             replay_eligible=[indexed[g] for g in active] if replay_percent else None)
    coverage["population_scope"] = "FOCUSED_SUBSET" if focus else "FIT_ELIGIBILITY" if monitor_ref else "FULL_BANK"
    if focus:
        tags = {(row.group, row.index): row.tags for row in focus_rows if (row.group, row.index) in assignments}
        window_keys = [(active[group], index) for update in order for group, indices in update for index in indices]
        focus_report["window_quota_assigned"] = dict(Counter(assignments[key] for key in window_keys))
        focus_report["window_tag_counts"] = dict(Counter(tag for key in window_keys for tag in tags[key]))
        focus_report["window_operator_counts"] = dict(sorted(Counter(key[0] for key in window_keys).items()))
    def planned_recipe(group, index):
        key = (active[group], index)
        row = dict(metadata[key[0]][index])
        if focus:
            row.update(focus_assignment=assignments[key], focus_tags=list(tags[key]))
        return row

    runs = [[dict(loader_group=loader_groups[active[group]], indices=indices,
                  recipes=[planned_recipe(group, index) for index in indices])
             for group, indices in update] for update in order]
    if bank.pin(manifest) != source or bank.pin(checkpoint) != weights:
        raise ValueError("Bank or frozen weights changed during planning")
    result = dict(schema="vkm.amhf.hp-representative-window/1", bank=source, frozen_checkpoint=weights,
                status="EMPTY_SELECTION" if empty_focus else "PLANNED_WINDOW",
                selection_reason=coverage.get("selection_reason"),
                frozen_checkpoint_step=CHECKPOINT_STEP, sampler_revision=HIERARCHICAL_REVISION, updates_limit=updates,
                seed=seed, cycle=cycle, batch_size=batch_size, accumulation=accumulation, incoming_cursor=cursor,
                coverage=coverage, scheduled_updates=len(runs),
                scheduled_presentations=sum(len(item["indices"]) for update in runs for item in update),
                optimizer_updates=0, window=runs, goal_replay=replay_ref, replay_percent=replay_percent,
                focus_request=focus_request, focus=focus_report, previous_coverage_ledger=ledger_ref,
                objective_inputs=dict(residual="b - A d_k", correction="d_star - d_k", parent_rhs="b",
                                      energy_operator="original constrained CSR FP64",
                                      goal_covectors="pinned operator payload", model_diagnostics="HARD certificates",
                                      residual_only_index=document.get("diagnostic_index"),
                                      supervised_selection="explicit resolved training stages only"),
                extensions=dict(development_binding="separate known B08 regression",
                                optimizer_route=None, loss_revision=None))
    if monitor_ref:
        result.update(monitor=monitor_ref, fit_eligibility=fit_eligibility, model_seed=monitor_data["model_seed"],
                      monitor_seed=monitor_data["monitor_seed"])
        result["objective_inputs"]["goal_covectors"] = (
            "exact goal-index recipes in fit only" if goal_replay else "no qualified goal index")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--updates", type=int, default=512)
    parser.add_argument("--seed", type=int, default=261211)
    parser.add_argument("--cycle", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accumulation", type=int, default=1)
    parser.add_argument("--previous-window", type=Path)
    parser.add_argument("--goal-replay", type=Path)
    parser.add_argument("--goal-replay-sha256")
    parser.add_argument("--replay-percent", type=int, default=0)
    parser.add_argument("--focus-recipes", type=int)
    parser.add_argument("--focus-parent-cap", type=int, default=2)
    parser.add_argument("--coverage-ledger", type=Path)
    parser.add_argument("--coverage-ledger-sha256")
    parser.add_argument("--monitor", type=Path)
    parser.add_argument("--monitor-sha256")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    previous = bank.read(args.previous_window) if args.previous_window else None
    result = build_window(args.bank, args.checkpoint, updates=args.updates, seed=args.seed,
                          batch_size=args.batch_size, accumulation=args.accumulation, previous=previous,
                          goal_replay=args.goal_replay, goal_replay_sha256=args.goal_replay_sha256,
                          replay_percent=args.replay_percent, focus_recipes=args.focus_recipes,
                          focus_parent_cap=args.focus_parent_cap, cycle=args.cycle,
                          coverage_ledger=args.coverage_ledger,
                          coverage_ledger_sha256=args.coverage_ledger_sha256,
                          monitor=args.monitor, monitor_sha256=args.monitor_sha256)
    bank.put(args.output, result)
    print(result["scheduled_updates"], result["scheduled_presentations"], flush=True)


if __name__ == "__main__":
    main()
