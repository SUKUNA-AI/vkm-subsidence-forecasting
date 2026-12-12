"""Build a private R3 DATA-R1 schedule from pinned TRAIN metadata only."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

from scripts.amhf_b08_cpu.audit_plan_cpu import LINK_KEYS, components, intersect, require
from scripts.amhf_p12 import hp_coverage, native_bank as bank
from scripts.amhf_p12 import hp_r3_data_sampling as sampling
from scripts.amhf_p12.hp_checkpoint import CHECKPOINT_STEP, matches_selected_checkpoint
from scripts.amhf_p12.hp_focus import recipe_from_metadata
from scripts.amhf_p12.hp_plan_binding import (
    HPCheckpointCoverage, IDENTITY_FIELDS, PLAN_SCHEMA, _read_pinned, load_hp_plan,
)
from scripts.amhf_p12.hp_prepare_data import AUDIT_WINDOWS, SCHEMA, audit_plan, read_exclusion
from scripts.amhf_p12.hp_training_window import MONITOR_SCHEMA, _MetadataFamily, read_monitor
from scripts.amhf_p12.sampling import HIERARCHICAL_REVISION, PROTECTED_TRAIN_CARRIERS

MONITOR_SIZE = 6
PARENT_FILTER = "amhf.r3.parent-filter/1"
SEED, MONITOR_SEED, MODEL_SEED = 261222, 2026121203, 261221


def _write(output, name, data):
    path = output / (name + ".json")
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    return bank.pin(path)


def _records(source):
    require(source["schema"] == bank.HP_SCHEMA and source["status"] == "DATA_ONLY"
            and source["no_field_targets"] is True
            and source["selected_layers"] == ["CORE", "EXTENDED", "HARD"], "Expected combined DATA-R1 TRAIN")
    bank.validate_split(source)
    records = source["families"]
    require(len(records) == len({r["operator_id"] for r in records}) == 30
            and all(r["split"] == "train" and r["family"] not in PROTECTED_TRAIN_CARRIERS for r in records),
            "Unexpected native TRAIN operators")
    return records


def _native_rows(families):
    for group, family in enumerate(families):
        data = family.hp_data
        for index in family.supervised_indices():
            root, stage, _ = data.recipe(index)
            parent = data.parents[root][0]
            m = family.sample_metadata(index)
            tags = recipe_from_metadata(group, index, m).tags
            require(m["carrier"] == family.record["family"] and m["stage_id"], "Native stage binding")
            yield dict({k: m[k] for k in IDENTITY_FIELDS},
                       operator_id=family.record["operator_id"], loader=group, idx=index, parent_index=root,
                       rhs_sha256=parent["rhs_sha256"], teacher_sha256=parent["teacher_sha256"],
                       candidate_id=parent.get("candidate_id"),
                       descriptor=(parent.get("predictor_descriptor") or {}).get("sha256"),
                       iterate_sha256=stage["iterate_sha256"],
                       focus_tags=[tag for tag in tags if tag != "goal"])


def _csv_text(value):
    return "" if value is None else str(value)


def _read_split(metadata, families, previous, failed):
    """Reconstruct closure over all stages, including the old withheld roots."""
    old = {(r["operator_id"], r["parent_id"]) for r in previous["fit_excluded_parents"]}
    withheld, pool = [], []
    labels = {}
    with Path(metadata).open(encoding="utf-8", newline="") as stream:
        lines = csv.DictReader(stream)
        for row in _native_rows(families):
            if (row["operator_id"], row["parent_id"]) in old:
                withheld.append(row)
                continue
            csv_row = next(lines, None)
            require(csv_row is not None and all(csv_row[k] == _csv_text(v) for k, v in row.items()
                                               if k not in ("parent_index", "focus_tags"))
                    and csv_row["focus_tags"] == "|".join(row["focus_tags"]), "CSV differs from native TRAIN")
            labels[row["recipe_id"]] = (csv_row["component"], csv_row["outer"])
            pool.append(row)
        require(next(lines, None) is None and len(pool) == len(labels) == previous["fit_eligible_stage_count"]
                and {(r["operator_id"], r["parent_id"]) for r in withheld} == old
                and len(withheld) == previous["excluded_source_stage_counts"]["eligible"], "TRAIN closure count")
    mapping = components(pool + withheld)
    blocked = {mapping[r["operator_id"]] for r in withheld}
    parts = defaultdict(list)
    for r in pool:
        component = mapping[r["operator_id"]]
        label = ("excluded_precision" if r["recipe_id"] in failed else
                 "inner_fit" if component in blocked else "outer_check")
        require(labels[r["recipe_id"]] == (component, label), "Changed outer assignment")
        parts[label].append(r)
    outer, inner, quarantine = (parts[k] for k in ("outer_check", "inner_fit", "excluded_precision"))
    require(len(outer) == 726 and len({r["parent_id"] for r in outer}) == 112
            and len({r["operator_id"] for r in outer}) == 8
            and len({mapping[r["operator_id"]] for r in outer}) == 2
            and {r["recipe_id"] for r in quarantine} == failed and len(failed) == 2, "Outer or quarantine count")
    return outer, inner, quarantine, withheld


def _monitor_selection(inner, quarantine, seed):
    # The same predictor descriptor may bind multiple operator links. Rank it
    # identically on each one, then verify the actual closure across links.
    failed_parents = {r["parent_id"] for r in quarantine}
    candidates = defaultdict(lambda: defaultdict(list))
    for r in inner:
        if r["stage"] in bank.SOLVER_STAGES and r["parent_id"] not in failed_parents:
            candidates[r["loader"]][r["parent_id"]].append(r)
    selected = []
    for group, parents in sorted(candidates.items()):
        if len(parents) < MONITOR_SIZE + sampling.WIDTH:
            continue
        def order(pid):
            return sampling.rank(seed, parents[pid][0]["descriptor"] or pid)
        for p in sorted(parents, key=order)[:MONITOR_SIZE]:
            selected.append(min(parents[p], key=lambda r: sampling.rank(seed, r["recipe_id"])))
    ids = {r["parent_id"] for r in selected}
    require(len(ids) == len(selected) == 120, "Incomplete R3 parent monitor")
    held = [r for r in inner if r["parent_id"] in ids]
    rest = [r for r in inner if r["parent_id"] not in ids]
    require(not any(intersect(held, rest + quarantine, LINK_KEYS[5:]).values()), "Monitor parent alias")
    return selected, held, rest


def _counts(rows):
    return dict(recipes=len(rows), parents=len({r["parent_id"] for r in rows}),
                operator_links=len({r["operator_id"] for r in rows}))


def _monitor(records, bank_sha, selected, fit, excluded, failed, sampler_seed, monitor_seed, model_seed):
    recipes, bindings = [], []
    for row in selected:
        r = {k: row[k] for k in (*IDENTITY_FIELDS, "parent_index", "operator_id")}
        r.update(operator_group=records[row["loader"]]["group"], recipe_index=row["idx"])
        recipes.append(r)
    for record in records:
        op = record["operator_id"]
        counts = _counts([r for r in fit if r["operator_id"] == op])
        bindings.append(dict(operator_group=record["group"], operator_id=op, carrier=record["family"],
                             dt_s=record["dt_s"], fit_parents=counts["parents"],
                             fit_eligible_stages=counts["recipes"]))
    counts = _counts(fit)
    return dict(schema=MONITOR_SCHEMA, revision=sampling.REVISION, status="PINNED_FIT_ALL_LINKS_METADATA",
                source_split="train", source_view="combined", snapshot_sha256=bank_sha,
                monitor_seed=monitor_seed, sampler_seed=sampler_seed, model_seed=model_seed,
                monitor_recipes=recipes, monitor_count=len(recipes), monitor_operator_links=20,
                fit_parent_count=counts["parents"], fit_eligible_stage_count=counts["recipes"],
                fit_operator_links=counts["operator_links"], fit_bindings=bindings,
                fit_excluded_parents=[dict(operator_id=op, parent_id=p) for op, p in
                                      sorted({(r["operator_id"], r["parent_id"]) for r in excluded})],
                excluded_recipe_ids=sorted(failed), stage_policy="SOLVER_ONLY",
                scope="INTERNAL_PARENT_DISJOINT_SHARED_OPERATORS_AND_STATES")


def load_monitor(path, *, monitor_sha256, bank_path, bank_sha256):
    """R3 counterpart of load_monitor. R2's 30 active fit links are impossible here."""
    from scripts.amhf_p12.hp_r2_monitor import MonitorDocument
    m = _read_pinned(path, monitor_sha256, "R3 monitor")
    records = _records(_read_pinned(bank_path, bank_sha256, "TRAIN bank"))
    read_monitor(path, monitor_sha256, bank_sha256, m["sampler_seed"])
    rows = m["monitor_recipes"]
    counts = Counter(r["operator_id"] for r in rows)
    bindings = {r["operator_id"]: r for r in m["fit_bindings"]}
    rejected = m["excluded_recipe_ids"]
    expected_links = 22
    if "parent_filter" in m:
        pin = m["parent_filter"]
        filters = _read_pinned(pin["path"], pin["sha256"], "R3 parent filter")
        require(filters["schema"] == PARENT_FILTER and filters["bank_sha256"] == bank_sha256
                and filters["fit"] == dict(parents=m["fit_parent_count"], recipes=m["fit_eligible_stage_count"],
                                           operator_links=m["fit_operator_links"]), "R3 parent filter mismatch")
        expected_links = filters["fit"]["operator_links"]
        rejected = sorted(set(rejected).union(filters["rejected_ids"]))
    require(m["revision"] == sampling.REVISION and m["stage_policy"] == "SOLVER_ONLY"
            and len(set(m["excluded_recipe_ids"])) == 2
            and len({r["parent_id"] for r in rows}) == 120
            and len(counts) == m["monitor_operator_links"] == 20 and set(counts.values()) == {MONITOR_SIZE}
            and len(bindings) == len(m["fit_bindings"]) == len(records)
            and all(r["operator_id"] in bindings for r in records)
            and m["fit_operator_links"] == sum(b["fit_eligible_stages"] > 0 for b in bindings.values()) == expected_links
            and m["fit_parent_count"] == sum(b["fit_parents"] for b in bindings.values())
            and m["fit_eligible_stage_count"] == sum(b["fit_eligible_stages"] for b in bindings.values()),
            "Invalid R3 monitor population")
    excluded = frozenset((r["operator_id"], r["parent_id"]) for r in m["fit_excluded_parents"])
    for binding in bindings.values():
        binding["excluded_recipe_ids"] = rejected
    return MonitorDocument(bank_sha256, monitor_sha256, tuple(rows), excluded, bindings,
                           {r["operator_id"]: r for r in records}, m["monitor_seed"])


def bind_monitor(document, batches, bound_plan):
    """Bind the held parents and exclusion mask to native loader ordinals."""
    from scripts.amhf_p12.hp_r2_monitor import BoundMonitor, _stage_metadata
    batches = tuple(batches)
    records = list(document.bank_records.values())
    require(len(batches) == len(records) and bound_plan.order, "Missing R3 loader")
    excluded = {p for _, p in document.excluded_parents}
    reserved = defaultdict(list)
    for row in document.recipes:
        reserved[row["operator_id"]].append(row)
    allowed, grouped, matched = [], [], set()
    for batch, record in zip(batches, records, strict=True):
        family, op = batch.family, record["operator_id"]
        require(family.record == record, "Changed native loader order")
        binding = document.fit_bindings[op]
        rejected = set(binding["excluded_recipe_ids"])
        legal, parents = set(), set()
        for i in family.supervised_indices():
            row = family.sample_metadata(i)
            if row["parent_id"] in excluded:
                matched.add((op, row["parent_id"]))
            elif row["stage"] in bank.SOLVER_STAGES and row["recipe_id"] not in rejected:
                legal.add(i)
                parents.add(row["parent_id"])
        require(len(legal) == binding["fit_eligible_stages"] and len(parents) == binding["fit_parents"],
                "R3 eligibility differs from pinned TRAIN")
        allowed.append(legal)
        for r in reserved[op]:
            i = r["recipe_index"]
            require(i in family.supervised_indices(), "Invalid monitor index")
            native = _stage_metadata(family, i)
            require(native["stage"] in bank.SOLVER_STAGES and r["recipe_id"] not in rejected
                    and r["parent_index"] == family.hp_data.recipe(i)[0]
                    and all(native[k] == r[k] for k in IDENTITY_FIELDS), "Changed monitor identity")
        if reserved[op]:
            grouped.append((batch, tuple(reserved[op])))
    require(matched == document.excluded_parents and len(grouped) == 20, "Changed parent closure")
    for update in bound_plan.order:
        require(len(update) == sampling.ACCUMULATION and len({g for g, _ in update}) == 1
                and all(0 <= g < len(allowed) and len(indices) == sampling.BATCH and set(indices) <= allowed[g]
                        for g, indices in update), "Plan violates R3 monitor or group policy")
    return BoundMonitor(document, bound_plan.plan_sha256, tuple(grouped))


def _plan(updates, report, program, source, monitor, eligibility, seeds):
    rows = report["full"]
    focus = dict(**sampling.quotas(updates), revision=sampling.REVISION,
                 selected_recipes=rows["presentations"], selected_parents=rows["unique_parents"],
                 parent_cap=sampling.CAP, max_selected_per_parent=rows["max_per_parent"],
                 fit_eligibility=eligibility, shortfall=sampling.LIMIT - rows["presentations"],
                 full_bank_recipes=source["supervised_recipes"], full_bank_parents=source["parent_tasks"])
    window = []
    for update in updates:
        micros = []
        for start in range(0, sampling.WIDTH, sampling.BATCH):
            group = update[start:start+sampling.BATCH]
            recipes = [dict({k: r[k] for k in (*IDENTITY_FIELDS, "operator_id", "focus_assignment", "focus_tags")},
                            goal_qualified=False) for r in group]
            micros.append(dict(loader_group=group[0]["loader"], indices=[r["idx"] for r in group], recipes=recipes))
        window.append(micros)
    schedule = sha256(json.dumps([sampling.REVISION, seeds, program["bank"]["sha256"], monitor["sha256"],
                                  [[(r["loader"], r["idx"], r["recipe_id"]) for r in u] for u in updates]],
                                 sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    sizes = dict(batch_size=sampling.BATCH, accumulation=sampling.ACCUMULATION, cycle=0)
    coverage = dict(**sizes, revision=HIERARCHICAL_REVISION, schedule_sha256=schedule,
                    population_scope="FOCUSED_SUBSET", mode=sampling.REVISION,
                    bank_sha256=program["bank"]["sha256"], total_updates=len(window), offset=0,
                    cycle_complete=True, window_replay_presentations=0, base_population=rows["presentations"],
                    next_cursor=dict(revision=HIERARCHICAL_REVISION, schedule_sha256=schedule,
                                     update_offset=len(window)))
    return dict(schema=PLAN_SCHEMA, **sizes, **seeds, bank=program["bank"], frozen_checkpoint=program["checkpoint"],
                frozen_checkpoint_step=CHECKPOINT_STEP, sampler_revision=HIERARCHICAL_REVISION,
                status="PLANNED_WINDOW", replay_percent=0, goal_replay=None, incoming_cursor=None, optimizer_updates=0,
                focus_request=dict(revision=sampling.REVISION, recipes=sampling.LIMIT, parent_cap=sampling.CAP),
                scheduled_updates=len(window), scheduled_presentations=rows["presentations"], window=window,
                monitor=monitor, fit_eligibility=eligibility, coverage=coverage, focus=focus)


def verify(prepared_pin, families, runtime):
    prepared = _read_pinned(prepared_pin["path"], prepared_pin["sha256"], "PREPARED")
    source = prepared["bank"]
    bound = load_hp_plan(prepared_pin["path"], prepared_pin["sha256"], bank_sha256=source["sha256"],
                         incumbent_sha256=prepared["checkpoint"]["sha256"], batch_size=sampling.BATCH,
                         accumulation=sampling.ACCUMULATION, resolve_family=families.__getitem__,
                         sampler_seed=prepared["seed"])
    monitor = load_monitor(prepared["monitor"]["path"], monitor_sha256=prepared["monitor"]["sha256"],
                           bank_path=source["path"], bank_sha256=source["sha256"])
    held = bind_monitor(monitor, [SimpleNamespace(family=f) for f in families], bound)
    projection = HPCheckpointCoverage.from_plan(bound, runtime)
    require(projection is not None and projection.checkpoint_fields(0) == {}
            and hp_coverage.load(prepared["coverage_ledger"]["path"]) == projection.seed, "Coverage roundtrip")
    for step, update in enumerate(bound.order):
        for micro, (group, indices) in enumerate(update):
            actual = projection.observe_microbatch(step, micro, group, list(indices), families[group])
            require(actual == projection.plan["window"][step][micro], "Microbatch roundtrip")
    for offset in (0, sampling.PILOT // sampling.WIDTH, len(bound.order)):
        bound.restore_cursor(bound.cursor(offset).as_dict())
    return dict(prepared=prepared_pin, ledger=projection.configuration(), monitor_count=len(held.document.recipes),
                monitor_links=len(held.batches), pilot=bound.coverage_at(sampling.PILOT // sampling.WIDTH),
                full=bound.coverage_at(len(bound.order)), schedule_sha256=bound.schedule_sha256,
                optimizer_updates=0, actual_commits=0, gpu_screening="NOT_RUN", status="ready_for_review")


def prepare(*, prepared, prepared_sha256, metadata, metadata_sha256, output,
            seed=SEED, monitor_seed=MONITOR_SEED, model_seed=MODEL_SEED):
    """Emit a fresh directory. Only a separate successful VERIFY receipt certifies the roundtrip."""
    prior = _read_pinned(prepared, prepared_sha256, "R2C PREPARED")
    source_pin = prior["bank"]
    source = _read_pinned(source_pin["path"], source_pin["sha256"], "R2C bank")
    records = _records(source)
    previous = _read_pinned(prior["monitor"]["path"], prior["monitor"]["sha256"], "R2C monitor")
    require(previous["snapshot_sha256"] == source_pin["sha256"] and previous["source_split"] == "train"
            and matches_selected_checkpoint(prior["checkpoint"]["sha256"]), "R2C inputs differ")
    exclusion = read_exclusion(Path(prior["recipe_exclusion"]["path"]), prior["recipe_exclusion"]["sha256"])
    failed = set(exclusion["recipe_ids"])
    require(len(exclusion["recipe_ids"]) == len(failed) == 2, "Two quarantined IDs required")
    inputs = dict(previous_prepared=dict(path=str(Path(prepared).resolve()), sha256=prepared_sha256),
                  metadata=dict(path=str(Path(metadata).resolve()), sha256=metadata_sha256),
                  bank=source_pin, checkpoint=prior["checkpoint"], monitor=prior["monitor"],
                  recipe_exclusion=exclusion["pin"], previous_plan=prior["training_plan"])
    for key, pin in inputs.items():
        require(bank.pin(Path(pin["path"])) == pin, "Changed R2C input " + key)
    seeds = dict(seed=seed, monitor_seed=monitor_seed, model_seed=model_seed)
    require(len(set(seeds.values())) == 3 and all(type(v) is int and v >= 0 for v in seeds.values()),
            "Three distinct seeds required")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    program = _write(output, "PROGRAM", dict(inputs=inputs, seeds=seeds, revision=sampling.REVISION,
                     pilot=sampling.PILOT, limit=sampling.LIMIT, parent_cap=sampling.CAP,
                     burst_updates=sampling.BURST, batch_size=sampling.BATCH, accumulation=sampling.ACCUMULATION,
                     metadata_only=True, gpu_screening="NOT_RUN", quarantine="PENDING_QUALIFICATION"))
    families = [_MetadataFamily(Path(source_pin["path"]).parent, r) for r in records]
    outer, inner, quarantine, previous_held = _read_split(metadata, families, previous, failed)
    selected, held, rest = _monitor_selection(inner, quarantine, monitor_seed)
    fit = [r for r in rest if r["stage"] in bank.SOLVER_STAGES]
    excluded = outer + previous_held + held
    prior_overlap = intersect(outer, previous_held + inner + quarantine)
    require(len(prior_overlap) == 12 and not any(prior_overlap.values()), "Outer closure leakage")
    monitor = _write(output, "MONITOR", _monitor(records, source_pin["sha256"], selected, fit,
                                              excluded, failed, seed, monitor_seed, model_seed))
    updates = sampling.schedule(fit, seed)
    report = sampling.audit_schedule(fit, updates)
    planned = [r for update in updates for r in update]
    overlaps = dict(outer_all=prior_overlap, outer_plan=intersect(outer, planned),
                    outer_monitor=intersect(outer, held), monitor_fit=intersect(held, fit),
                    monitor_plan=intersect(held, planned), previous_monitor_plan=intersect(previous_held, planned))
    require(all(not any(v.values()) for k, v in overlaps.items() if k.startswith("outer"))
            and not any(overlaps[k]["parent_id"] for k in ("monitor_plan", "previous_monitor_plan"))
            and not failed.intersection(r["recipe_id"] for r in planned + selected), "R3 split gate")
    report.update(overlaps=overlaps, split_counts={k: _counts(rows) for k, rows in dict(
        outer=outer, previous_held=previous_held, inner=inner, quarantine=quarantine, monitor=selected,
        monitor_closure=held, fit=fit, model_excluded_after_monitor=[r for r in rest if r["stage"] not in
                                                                   bank.SOLVER_STAGES]).items()},
        excluded_recipe_ids=sorted(failed), monitor_scope="INTERNAL_SHARED_STATES_AND_OPERATORS",
        outer_scope="COMPONENT_DISJOINT_FOR_R3_ONLY_HISTORICAL_R2C_CONTACT",
        pilot_gate="ALL_LINKS_WITH_EIGHT_DISTINCT_ELIGIBLE_PARENTS",
        legacy_gate="R2_REQUIRES_24_LINKS_ONLY_22_INNER_LINKS_EXIST")
    split_pin = _write(output, "SPLIT_AUDIT", report)
    plan = _plan(updates, report, inputs, source, monitor, _counts(fit), seeds)
    plan_pin = _write(output, "TRAINING_PLAN", plan)
    audit = audit_plan(plan, 128)
    audit["alternative_window_audits"] = {str(n): audit_plan(plan, n) for n in AUDIT_WINDOWS if n != 128}
    audit_pin = _write(output, "WINDOW_AUDIT", audit)
    ledger = _write(output, "COVERAGE_LEDGER", hp_coverage.new_ledger(plan))
    for key, pin in inputs.items():
        require(bank.pin(Path(pin["path"])) == pin, "Changed during preparation " + key)
    result = dict(schema=SCHEMA, revision=sampling.REVISION, status="PLAN_READY_NOT_TRAINING_READY",
                  bank=source_pin, checkpoint=prior["checkpoint"], program=program, monitor=monitor,
                  goal_index=None, previous_coverage_ledger=None, training_plan=plan_pin,
                  window_audit=audit_pin, split_audit=split_pin, coverage_ledger=ledger,
                  recipe_exclusion=exclusion["pin"], selected_recipes=audit["unique_recipes"],
                  selected_parents=audit["unique_parents"], quota_deficits=audit["quota_deficits"],
                  optimizer_updates=0, actual_presentations_committed=0, fit_eligibility=audit["fit_eligibility"],
                  first_4096=audit["first_4096"], r3_prefix=report["prefix"], **seeds,
                  model_difficulty="NOT_MEASURED_BY_PREPARATION", independent_holdout="NOT_CREATED")
    pin = _write(output, "PREPARED", result)
    del plan, updates, planned, inner, fit, rest, previous_held, excluded
    return _write(output, "VERIFY", verify(pin, families, output / "runtime"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared", "metadata", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("prepared", "metadata"):
        parser.add_argument("--" + name + "-sha256", required=True)
    print(json.dumps(prepare(**vars(parser.parse_args()))))
