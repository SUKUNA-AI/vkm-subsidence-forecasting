"""Bounded, parent-aware TRAIN subsets; no vectors or optimizer are needed."""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from random import Random

REVISION = "hp-focus-parent-quota/1"
QUOTA_REVISION = "hp-focus-r1-quotas/1"
# Versioned engineering hypothesis, not measured optimal proportions.
SHARES = {"predictor": 15, "small_parent": 15, "small_stage": 10,
          "hard": 20, "goal": 10, "interface_krylov": 10, "base": 20}
QUOTA_CONFIG = dict(revision=QUOTA_REVISION, shares=SHARES,
                    assignments="exclusive", membership_tags="overlapping",
                    deficit_policy="FILL_FROM_UNSEEN_BASE_THEN_REPORT_SHORTFALL")


@dataclass(frozen=True)
class FocusRecipe:
    group: int
    index: int
    parent_id: str
    tags: tuple[str, ...]
    recipe_id: str | None = None


def recipe_from_metadata(group, index, row, goal_sensitive=False):
    proof = row["stage_certificate"]
    if (row["split"] != "train" or row["carrier"] in {"B08", "B20", "B23"}
            or row["stage"] is None or row.get("eligible_for_training") is not True
            or proof.get("resolved") is not True
            or not 0 <= proof["original_closure_stage_relative"] < 1e-10):
        raise ValueError("Focus requires a resolved TRAIN stage")
    parent_norm = row["readback"]["rhs_norm"]
    stage_norm = proof["stage_rhs_norm"]
    if not all(isfinite(x) and x > 0 for x in (parent_norm, stage_norm)):
        raise ValueError("Focus requires positive finite original RHS norms")
    tags = []
    if row["origin"] == "accepted_predictor":
        tags.append("predictor")
    if parent_norm < 1.:
        tags.append("small_parent")
    if stage_norm < 1.:
        tags.append("small_stage")
    if str(row["stage"]).startswith("model_"):
        tags.append("hard")
    if goal_sensitive or row["origin"] == "goal":
        tags.append("goal")
    if row["origin"] in {"interface", "krylov_spectral"}:
        tags.append("interface_krylov")
    return FocusRecipe(group, index, row["parent_id"], tuple(tags), row.get("recipe_id"))


def _coverage_config(coverage, rows):
    if coverage is None:
        return None
    if not isinstance(coverage, dict):
        raise ValueError("Cross-cycle coverage must be a read-only mapping")
    if any(not row.recipe_id for row in rows):
        raise ValueError("Cross-cycle coverage requires stable recipe IDs")
    seen = coverage.get("recipe_ids", frozenset())
    parents = coverage.get("parent_counts", {})
    recipe_counts = coverage.get("recipe_counts", {})
    max_repeats = coverage.get("max_recipe_repeats", 0)
    parent_cap = coverage.get("parent_presentation_cap")
    if (not isinstance(seen, (set, frozenset)) or any(not isinstance(x, str) or not x for x in seen)
            or not isinstance(parents, dict) or not isinstance(recipe_counts, dict)
            or any(not isinstance(k, str) or type(v) is not int or v < 0 for k, v in parents.items())
            or any(not isinstance(k, str) or type(v) is not int or v < 0 for k, v in recipe_counts.items())
            or type(max_repeats) is not int or max_repeats < 0
            or parent_cap is not None and (type(parent_cap) is not int or parent_cap < 1)
            or coverage.get("deficit_policy") != "FILL_FROM_UNSEEN_BASE_THEN_REPORT_SHORTFALL"):
        raise ValueError("Invalid cross-cycle coverage or deficit policy")
    if max_repeats and not recipe_counts:
        raise ValueError("Positive recipe repeat allowance requires per-recipe committed counts")
    return dict(seen=seen, parents=parents, recipe_counts=recipe_counts,
                max_repeats=max_repeats, parent_cap=parent_cap)


def select_focus(recipes, budget, *, seed, cycle=0, parent_cap=2, coverage=None):
    """Allocate exclusive quotas with strict caps and no duplicate recipes.

    Rare lanes go first, then the unrestricted base fills any shortfall.
    With a committed coverage view, unseen recipes and parents are preferred;
    exhausted rare lanes use the explicit base deficit policy, never duplicates.
    """
    if type(budget) is not int or budget < 1 or type(parent_cap) is not int or parent_cap < 1:
        raise ValueError("Focus budget and parent cap must be positive integers")
    if any(type(x) is not int or x < 0 for x in (seed, cycle)):
        raise ValueError("Focus seed and cycle must be nonnegative integers")
    rows = sorted(recipes, key=lambda x: (x.group, x.index))
    if not rows or len({(x.group, x.index) for x in rows}) != len(rows):
        raise ValueError("Focus inventory must contain distinct eligible indices")
    if any(not x.parent_id or len(set(x.tags)) != len(x.tags)
           or set(x.tags) - (SHARES.keys() - {"base"}) for x in rows):
        raise ValueError("Invalid focus identity or tags")
    previous = _coverage_config(coverage, rows)
    rng = Random(f"{REVISION}:{seed}:{cycle}")
    targets = {name: budget * share // 100 for name, share in SHARES.items()}
    remainder = budget - sum(targets.values())
    for name in sorted(SHARES, key=lambda name: (-(budget * SHARES[name] % 100), name))[:remainder]:
        targets[name] += 1
    pools = {name: [] for name in SHARES}
    for row in rows:
        pools["base"].append(row)
        for name in row.tags:
            pools[name].append(row)
    supply = {name: {"recipes": len(pool), "parents": len({r.parent_id for r in pool})}
              for name, pool in pools.items()}
    selected = {}
    parent_counts = Counter()
    assigned = Counter()

    def allowed(row):
        if previous is None:
            return True
        recipe_seen = previous["recipe_counts"].get(row.recipe_id, int(row.recipe_id in previous["seen"]))
        if recipe_seen > previous["max_repeats"]:
            return False
        if (previous["parent_cap"] is not None
                and previous["parents"].get(row.parent_id, 0) + parent_counts[row.parent_id]
                >= previous["parent_cap"]):
            return False
        return True

    def take(name, count):
        for cap in sorted({1, parent_cap}):
            if count <= 0:
                return
            grouped = defaultdict(list)
            for row in pools[name]:
                if ((row.group, row.index) not in selected and parent_counts[row.parent_id] < cap
                        and allowed(row)):
                    grouped[row.group].append(row)
            groups = sorted(grouped)
            rng.shuffle(groups)
            for group in groups:
                rng.shuffle(grouped[group])
                if previous is not None:
                    grouped[group].sort(key=lambda row: (
                        previous["recipe_counts"].get(row.recipe_id, int(row.recipe_id in previous["seen"])) > 0,
                        previous["parents"].get(row.parent_id, 0) > 0,
                        previous["parents"].get(row.parent_id, 0)))
                grouped[group] = deque(grouped[group])
            active = deque(groups)
            while active and count:
                group = active.popleft()
                queue = grouped[group]
                while queue:
                    row = queue.popleft()
                    key = (row.group, row.index)
                    if key not in selected and parent_counts[row.parent_id] < cap and allowed(row):
                        selected[key] = name
                        parent_counts[row.parent_id] += 1
                        assigned[name] += 1
                        count -= 1
                        break
                if queue:
                    active.append(group)

    lanes = [name for name in SHARES if name != "base" and targets[name]]
    lanes.sort(key=lambda name: (Fraction(min(supply[name]["recipes"], parent_cap * supply[name]["parents"]),
                                          targets[name]), name))
    for name in lanes:
        take(name, targets[name])
    take("base", budget - len(selected))
    chosen = [row for row in rows if (row.group, row.index) in selected]
    tag_counts = Counter(tag for row in chosen for tag in row.tags)
    cross_cycle = None
    if previous is not None:
        inventory_ids = {row.recipe_id for row in rows}
        cross_cycle = dict(previously_seen_recipes=len(inventory_ids & previous["seen"]),
                           previously_seen_parents=len({row.parent_id for row in rows} & previous["parents"].keys()),
                           selected_new_recipes=sum(row.recipe_id not in previous["seen"] for row in chosen),
                           selected_previously_seen_recipes=sum(row.recipe_id in previous["seen"] for row in chosen),
                           selected_new_parents=len({row.parent_id for row in chosen
                                                     if previous["parents"].get(row.parent_id, 0) == 0}),
                           max_recipe_repeats=previous["max_repeats"],
                           parent_presentation_cap=previous["parent_cap"],
                           exhausted_unseen_recipes=len(inventory_ids & previous["seen"]),
                           deficit_policy=coverage["deficit_policy"])
    report = dict(revision=REVISION, seed=seed, cycle=cycle, parent_cap=parent_cap,
                  requested_recipes=budget, selected_recipes=len(selected), shortfall=budget-len(selected),
                  full_bank_recipes=len(rows), full_bank_parents=supply["base"]["parents"],
                  selected_parents=len(parent_counts), max_selected_per_parent=max(parent_counts.values(), default=0),
                  quota_config=QUOTA_CONFIG, quota_requested=targets, quota_assigned={k: assigned[k] for k in SHARES},
                  quota_deficits={k: max(0, targets[k]-assigned[k]) for k in SHARES},
                  tag_counts={k: tag_counts[k] for k in SHARES if k != "base"}, supply=supply,
                  operator_counts=dict(sorted(Counter(g for g, _ in selected).items())),
                  cross_cycle=cross_cycle,
                  goal_scope="origin=goal or exact bound goal replay index; not a model-error label",
                  norm_scope="original solver coordinates; parent and stage norms are separate")
    return selected, report
