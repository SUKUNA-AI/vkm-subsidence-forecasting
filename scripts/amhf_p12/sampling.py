"""Reproducible, bounded operator-grouped training order for native task strata."""

from collections import Counter, deque
from dataclasses import dataclass
from fractions import Fraction
from hashlib import file_digest, sha256
from heapq import heappop, heappush
from itertools import islice
import json

import numpy as np


REVISION = "native-operator-strata-v2"
STAGE_REVISION = "native-operator-stage-load-v3"
HIERARCHICAL_REVISION = "native-hierarchical-coverage-r1"
HIERARCHICAL_BURST_UPDATES = 16
WEIGHTS = {"mechanical": 35, "force": 25, "spectral": 15, "manufactured": 20, "difficult": 5}
PROTECTED_TRAIN_CARRIERS = frozenset(("B08", "B20", "B23"))


def load_teacher_admission(path, expected, bank_sha256):
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError("The exact teacher admission changed")
        stream.seek(0)
        document = json.load(stream)
    if (document.get("threshold") != 1e-10 or document.get("comparison") != "strictly_less_than"
            or document.get("bank", {}).get("sha256") != bank_sha256):
        raise ValueError("Teacher admission needs a strict original-CSR threshold and matching bank")
    groups = {}
    for row in document["results"]:
        key = row["family"], row["dt_s"], row["matrix_digest"]
        count = row["total_parents"]
        indices = row["strict_parent_indices"]
        if (key in groups or not indices or type(count) is not int or len(set(indices)) != len(indices)
                or any(type(index) is not int or not 0 <= index < count for index in indices)):
            raise ValueError("Invalid pinned teacher parent indices")
        groups[key] = count, frozenset(indices)
    return groups


def task_stratum(kind):
    kind = str(kind).lower()
    if "hard" in kind or "boundary" in kind or "difficult" in kind:
        return "difficult"
    if any(token in kind for token in ("residual", "iterate", "corrector", "trajectory", "pcg", "predictor")):
        return "mechanical"
    if "force" in kind or "load" in kind:
        return "force"
    if "spectral" in kind or "ritz" in kind:
        return "spectral"
    if kind == "compatible" or any(token in kind for token in ("manufactured", "analytic", "smooth", "procedural")):
        return "manufactured"
    raise ValueError(f"Unknown native task stratum: {kind}")


def _batches(tasks, rng, width):
    strata = {kind: deque() for kind in WEIGHTS}
    for offset in rng.permutation(len(tasks)):
        index, kind = tasks[offset]
        strata[kind].append(index)
    eligible = [kind for kind, queue in strata.items() if queue]
    taken = Counter()
    order = []
    while eligible:
        slot = len(order) + 1
        weight_sum = sum(WEIGHTS[kind] for kind in eligible)
        next_kind = max(eligible, key=lambda kind: slot * WEIGHTS[kind] - taken[kind] * weight_sum)
        node = strata[next_kind]
        order.append(node.popleft())
        taken[next_kind] += 1
        if not node:
            eligible.remove(next_kind)
    return [order[i:i + width] for i in range(0, len(order), width)]


def _stage_batches(indices, labels, rng, width):
    groups = {}
    for index, (stage, parent_kind) in zip(indices, labels, strict=True):
        groups.setdefault(stage, []).append((index, task_stratum(parent_kind)))
    stages = list(groups)
    pending = {stage: deque(batch[0] for batch in _batches(groups[stage], rng, 1)) for stage in stages}
    order = []
    while stages:
        for offset in rng.permutation(len(stages)):
            order.append(pending[stages[int(offset)]].popleft())
        stages = [stage for stage in stages if pending[stage]]
    return [order[i:i + width] for i in range(0, len(order), width)]


def stratified_epoch(task_classes, seed, epoch, batch_size, accumulation, *, burst_updates=None,
                     eligible_indices=None, revision=REVISION, operator_groups=None, max_updates=None,
                     cursor=None, replay_percent=0, replay_eligible=None, bank_sha256=None):
    """Schedule native tasks by the bank's bound sampler revision."""
    if revision == HIERARCHICAL_REVISION:
        return hierarchical_epoch(task_classes, seed, epoch, batch_size, accumulation,
                                  operator_groups=operator_groups, eligible_indices=eligible_indices,
                                  burst_updates=HIERARCHICAL_BURST_UPDATES if burst_updates is None else burst_updates,
                                  max_updates=max_updates, cursor=cursor, replay_percent=replay_percent,
                                  replay_eligible=replay_eligible, bank_sha256=bank_sha256)
    if any(value is not None for value in (operator_groups, max_updates, cursor,
                                           replay_eligible, bank_sha256)) or replay_percent:
        raise ValueError("This sampler option requires the hierarchical revision")
    burst_updates = 64 if burst_updates is None else burst_updates
    if not task_classes or not all(task_classes) or min(batch_size, accumulation, burst_updates) < 1:
        raise ValueError("A native schedule needs nonempty operator groups and positive batch sizes")
    if revision not in (REVISION, STAGE_REVISION):
        raise ValueError("Unknown native sampler revision")
    stage_aware = revision == STAGE_REVISION
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, 3 if stage_aware else 2]))
    pending = []
    availability = []
    stage_availability = []
    if eligible_indices is None:
        eligible_indices = [range(len(classes)) for classes in task_classes]
    for classes, indices in zip(task_classes, eligible_indices, strict=True):
        if len(classes) != len(indices) or len(set(indices)) != len(indices):
            raise ValueError("Sampler labels must bind distinct task indices")
        if stage_aware:
            kinds = [task_stratum(kind) for _, kind in classes]
            batches = _stage_batches(indices, classes, rng, batch_size)
            by_stage = {}
            for (stage, _), kind in zip(classes, kinds, strict=True):
                by_stage.setdefault(str(stage), Counter())[kind] += 1
            stage_availability.append({stage: dict(counts) for stage, counts in by_stage.items()})
        else:
            kinds = [task_stratum(kind) for kind in classes]
            batches = _batches(list(zip(indices, kinds, strict=True)), rng, batch_size)
        pending.append(deque(batches))
        availability.append(dict(Counter(kinds)))
    order = []
    active = [int(group) for group in rng.permutation(len(pending))]
    while active:
        for group in active:
            for _ in range(burst_updates):
                if not pending[group]:
                    break
                update = [(group, pending[group].popleft()) for _ in range(min(accumulation, len(pending[group])))]
                order.append(update)
        active = [group for group in active if pending[group]]
    state = {"revision": revision, "rng": rng.bit_generator.state, "burst_updates": burst_updates,
             "target_weights": WEIGHTS.copy(), "available_per_operator": availability}
    if stage_aware:
        state["stage_load_per_operator"] = stage_availability
    return order, state


@dataclass(frozen=True)
class OperatorStratum:
    lineage: str
    operator: str
    dt_s: int
    carrier: str
    split: str = "TRAIN"
    physical_binding: str | None = None


@dataclass(frozen=True)
class RecipeStratum:
    origin: str
    complexity: str
    direction: str
    stage: str | int | None
    parent_id: str | None = None
    recipe_index: int | None = None


def hierarchical_inputs(families, eligible_indices=None):
    """Bind qualified presentations to their original native loader indices."""
    default_selection = eligible_indices is None
    if default_selection:
        selections = ((family, range(family.task_count)) for family in families)
    else:
        selections = zip(families, eligible_indices, strict=True)
    task_classes, groups = [], []
    for family, indices in selections:
        hp_view = getattr(family, "hp_data", None) is not None
        physical_binding = family.record["operator_id"] if hp_view else None
        group = None
        classes = []
        for index in indices:
            row = family.sample_metadata(index)
            if hp_view:
                # HP parent roots provide custody and targets for derived recipes.
                # A training presentation must be a stored, qualified stage.
                if row["stage"] is None:
                    if default_selection:
                        continue
                    raise ValueError("An HP parent root is not an eligible stage recipe")
                proof = row.get("stage_certificate")
                if not row.get("stage_id") or not isinstance(proof, dict) or proof.get("resolved") is not True:
                    raise ValueError("HP sampling requires an explicit qualified stage recipe")
            current = OperatorStratum(row["lineage"], row["operator_sha256"], row["dt_s"],
                                      row["carrier"], row["split"], physical_binding)
            if group is not None and current != group:
                raise ValueError("A native family must bind one lineage/operator/dt/split")
            group = current
            classes.append(RecipeStratum(row["origin"], row["complexity"], row["direction"], row["stage"],
                                         row.get("parent_id"), index))
        if group is None:
            raise ValueError("A native train family has no eligible recipe")
        groups.append(group)
        task_classes.append(classes)
    return task_classes, groups


def _quota_order(lanes, rng, cost):
    """Merge each lane at the midpoints of its own cumulative supply."""
    if len(lanes) == 1:
        yield from lanes[0]
        return

    queue = []
    for tie, lane_index in enumerate(rng.permutation(len(lanes))):
        lane = lanes[lane_index]
        supply = sum(cost(item) for item in lane)
        position = 0
        midpoint = Fraction(cost(lane[position]), 2 * supply)
        heappush(queue, (midpoint, tie, lane_index, position, 0, supply))
    while queue:
        _, tie, lane_index, position, taken, supply = heappop(queue)
        lane = lanes[lane_index]
        item = lane[position]
        yield item
        position += 1
        if position < len(lane):
            taken += cost(item)
            midpoint = Fraction(2 * taken + cost(lane[position]), 2 * supply)
            heappush(queue, (midpoint, tie, lane_index, position, taken, supply))


def _unit_cost(_):
    return 1


def _recipe_order(rows, rng):
    """Schedule origin, numerical complexity, direction, then stage."""
    # The queues own indices only. Vectors are read by the native loader.
    tree = {}
    for index, row in rows:
        tree.setdefault(row.origin, {}).setdefault(row.complexity, {}).setdefault(
            row.direction, {}).setdefault(row.stage, []).append(index)

    def visit(node):
        if isinstance(node, list):
            rng.shuffle(node)
            return node
        return list(_quota_order([visit(child) for child in node.values()], rng, _unit_cost))

    return visit(tree)


def _chunks(items, width):
    items = iter(items)
    while chunk := list(islice(items, width)):
        yield chunk


def _group_updates(group_index, recipe_order, batch_size, accumulation):
    batches = _chunks(recipe_order, batch_size)
    for update in _chunks(batches, accumulation):
        yield [(group_index, batch) for batch in update]


def _validate_recipe(row):
    if (not isinstance(row, RecipeStratum)
            or any(not isinstance(value, str) or not value.strip()
                   for value in (row.origin, row.complexity, row.direction))
            or type(row.stage) not in (str, int, type(None))
            or (isinstance(row.stage, str) and not row.stage.strip())
            or (type(row.stage) is int and row.stage < 0)
            or (row.parent_id is not None
                and (not isinstance(row.parent_id, str) or not row.parent_id.strip()))
            or (row.recipe_index is not None and (type(row.recipe_index) is not int or row.recipe_index < 0))):
        raise ValueError("Every recipe needs origin, complexity, direction and a valid stage")


def _validate_group(group):
    if (not isinstance(group, OperatorStratum)
            or any(not isinstance(value, str) or not value.strip()
                   for value in (group.lineage, group.operator, group.carrier))
            or group.carrier != group.carrier.strip().upper()
            or group.carrier in PROTECTED_TRAIN_CARRIERS
            or group.split not in ("TRAIN", "train")
            or type(group.dt_s) is not int or group.dt_s < 1
            or (group.physical_binding is not None
                and (not isinstance(group.physical_binding, str) or len(group.physical_binding) != 64
                     or any(c not in "0123456789abcdef" for c in group.physical_binding)))):
        raise ValueError("A sampler group must be an unprotected TRAIN lineage/operator/dt")


def _hash_row(digest, row):
    digest.update(json.dumps(row, separators=(",", ":"), allow_nan=False).encode("ascii"))
    digest.update(b"\n")


def _with_static_replay(base, allowed, replay_percent, batch_size, accumulation):
    """Use only previously presented train recipes, at most once each in replay."""
    queues = [deque() for _ in allowed]
    base_seen = replay_seen = 0
    width = batch_size * accumulation
    for update in base:
        yield False, update
        group = update[0][0]
        for _, batch in update:
            base_seen += len(batch)
            queues[group].extend(index for index in batch if index in allowed[group])
        budget = (base_seen * replay_percent) // (100 - replay_percent) - replay_seen
        if budget >= width and len(queues[group]) >= width:
            replay = [queues[group].popleft() for _ in range(width)]
            yield True, [(group, batch) for batch in _chunks(replay, batch_size)]
            replay_seen += width


def hierarchical_epoch(task_classes, seed, epoch, batch_size, accumulation, *, operator_groups,
                       eligible_indices=None, burst_updates=HIERARCHICAL_BURST_UPDATES, max_updates=None, cursor=None,
                       replay_percent=0, replay_eligible=None, bank_sha256=None):
    """Plan a full coverage cycle or a bounded window in the same no-repeat cycle.

    Index counts define quotas at every level. Each update contains one operator;
    bursts trade bounded local quota error for cache locality. A replay update
    is explicitly marked and always comes after the recipe's first appearance.
    A cursor resumes the same seeded plan and rejects changed inventory/configuration.
    """
    if any(type(n) is not int or n < 1 for n in (batch_size, accumulation, burst_updates)):
        raise ValueError("Batch size, accumulation and operator burst must be positive integers")
    if any(type(n) is not int or n < 0 for n in (seed, epoch)):
        raise ValueError("Seed and cycle must be nonnegative integers")
    if max_updates is not None and (type(max_updates) is not int or max_updates < 1):
        raise ValueError("A representative window needs a positive update limit")
    if (type(replay_percent) is not int or replay_percent not in (0, *range(10, 21))
            or (replay_percent == 0) != (replay_eligible is None)):
        raise ValueError("Static replay needs explicit eligible indices and a 10–20 percent cap")
    if bank_sha256 is not None and (not isinstance(bank_sha256, str) or len(bank_sha256) != 64
                                    or any(c not in "0123456789abcdef" for c in bank_sha256)):
        raise ValueError("A pinned bank needs its lowercase SHA-256")
    if not task_classes or not operator_groups:
        raise ValueError("A native schedule needs nonempty operator groups")

    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, epoch, 4])))
    if eligible_indices is None:
        eligible_indices = [None] * len(task_classes)
    allowed = ([frozenset(indices) for indices in replay_eligible]
               if replay_eligible is not None else [frozenset() for _ in task_classes])
    digest = sha256()
    _hash_row(digest, [HIERARCHICAL_REVISION, bank_sha256, seed, epoch, batch_size, accumulation,
                       burst_updates, replay_percent])
    operator_keys = set()
    physical_bindings = set()
    lineages = {}
    availability = []
    parent_lookup = []
    for group_index, (group, classes, indices, replay) in enumerate(
            zip(operator_groups, task_classes, eligible_indices, allowed, strict=True)):
        _validate_group(group)
        group_key = (group.lineage, group.operator, group.dt_s, group.carrier)
        if group.physical_binding is not None:
            if group.physical_binding in physical_bindings:
                raise ValueError("Duplicate physical operator binding")
            physical_bindings.add(group.physical_binding)
            group_key += (group.physical_binding,)
        if group_key in operator_keys:
            raise ValueError("Duplicate lineage/operator/dt/carrier group")
        operator_keys.add(group_key)
        for row in classes:
            _validate_recipe(row)
        if indices is None:
            indices = [row.recipe_index for row in classes]
            if all(index is None for index in indices):
                indices = range(len(classes))
        if any(row.recipe_index is not None and row.recipe_index != index
               for index, row in zip(indices, classes)):
            raise ValueError("Sampler indices differ from the bound native recipe indices")
        index_set = set(indices)
        if (not classes or len(classes) != len(indices) or len(index_set) != len(indices)
                or any(type(index) is not int or index < 0 for index in index_set)):
            raise ValueError("Sampler labels must bind nonempty distinct task indices")
        if not replay <= index_set or any(type(index) is not int for index in replay):
            raise ValueError("Replay contains an unqualified recipe index")
        _hash_row(digest, [*group_key, sorted(replay)])
        origin_counts = Counter()
        parent_by_index = {}
        for index, row in zip(indices, classes, strict=True):
            _hash_row(digest, [index, row.origin, row.complexity, row.direction, row.stage, row.parent_id])
            origin_counts[row.origin] += 1
            if row.parent_id is not None:
                parent_by_index[index] = row.parent_id
        recipes = _recipe_order(zip(indices, classes, strict=True), rng)
        updates = _group_updates(group_index, recipes, batch_size, accumulation)
        lineages.setdefault(group.lineage, []).append(list(_chunks(updates, burst_updates)))
        availability.append(dict(origin_counts))
        parent_lookup.append(parent_by_index)

    population = sum(sum(counts.values()) for counts in availability)
    bound_recipes = sum(len(parent_by_index) for parent_by_index in parent_lookup)
    if bound_recipes not in (0, population):
        raise ValueError("Parent coverage needs a stable parent id for every eligible recipe")
    bound_parents = {parent for parent_by_index in parent_lookup for parent in parent_by_index.values()}
    inventory_sha256 = digest.hexdigest()
    lineage_plans = [list(_quota_order(operators, rng, len)) for operators in lineages.values()]
    base = (update for burst in _quota_order(lineage_plans, rng, len) for update in burst)
    plan = (_with_static_replay(base, allowed, replay_percent, batch_size, accumulation)
            if replay_percent else ((False, update) for update in base))
    records = list(plan)
    for replay, update in records:
        _hash_row(digest, [replay, update])
    schedule_sha256 = digest.hexdigest()

    cursor_fields = {"revision": HIERARCHICAL_REVISION, "schedule_sha256": schedule_sha256}
    start = 0
    if cursor is not None:
        if (not isinstance(cursor, dict) or set(cursor) != {*cursor_fields, "update_offset"}
                or any(cursor.get(key) != value for key, value in cursor_fields.items())
                or type(cursor["update_offset"]) is not int
                or not 0 <= cursor["update_offset"] <= len(records)):
            raise ValueError("Resume cursor does not bind this sampler schedule")
        start = cursor["update_offset"]
    end = len(records) if max_updates is None else min(len(records), start + max_updates)
    base_seen = replay_seen = window_base = window_replay = 0
    replay_offsets = []
    parents_seen, window_parents = set(), set()
    for position, (replay, update) in enumerate(islice(records, end)):
        items = sum(len(batch) for _, batch in update)
        if replay:
            replay_seen += items
            if position >= start:
                window_replay += items
                replay_offsets.append(position - start)
        else:
            base_seen += items
            if position >= start:
                window_base += items
            if bound_parents:
                update_parents = {parent_lookup[group][index] for group, batch in update for index in batch}
                parents_seen.update(update_parents)
                if position >= start:
                    window_parents.update(update_parents)

    return [update for _, update in records[start:end]], {
        **cursor_fields,
        "inventory_sha256": inventory_sha256,
        "bank_sha256": bank_sha256,
        "cycle": epoch,
        "mode": "full_coverage" if max_updates is None and start == 0 else "representative_window",
        "total_updates": len(records),
        "offset": start,
        "next_cursor": {**cursor_fields, "update_offset": end},
        "cycle_complete": end == len(records),
        "burst_updates": burst_updates,
        "batch_size": batch_size,
        "accumulation": accumulation,
        "base_population": population,
        "available_per_operator": availability,
        "base_seen": base_seen,
        "replay_seen": replay_seen,
        "recipe_coverage": base_seen / population,
        "effective_epoch": (base_seen + replay_seen) / population,
        "parent_population": len(bound_parents) if bound_parents else None,
        "parents_seen": len(parents_seen) if bound_parents else None,
        "parent_coverage": len(parents_seen) / len(bound_parents) if bound_parents else None,
        "window_unique_parents": len(window_parents) if bound_parents else None,
        "window_base_presentations": window_base,
        "window_replay_presentations": window_replay,
        "window_replay_update_offsets": replay_offsets,
        "static_replay_percent_cap": replay_percent,
    }
