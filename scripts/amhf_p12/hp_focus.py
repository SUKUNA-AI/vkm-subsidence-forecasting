"""Bounded, parent-aware TRAIN subsets; no vectors or optimizer are needed."""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from random import Random

REVISION = "hp-focus-parent-quota/1"
# Exclusive quota assignments; membership tags may overlap.
SHARES = {"predictor": 15, "small_parent": 15, "small_stage": 10,
          "hard": 20, "goal": 10, "interface_krylov": 10, "base": 20}


@dataclass(frozen=True)
class FocusRecipe:
    group: int
    index: int
    parent_id: str
    tags: tuple[str, ...]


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
    return FocusRecipe(group, index, row["parent_id"], tuple(tags))


def select_focus(recipes, budget, *, seed, cycle=0, parent_cap=2):
    """Allocate exclusive quotas with a strict parent cap and no duplicate recipes.

    Rare lanes go first, then the unrestricted base fills any shortfall.
    Prefer untouched parents within each lane, and alternate operator groups.
    Quotas are requests, never a reason to synthesize or duplicate a recipe.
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

    def take(name, count):
        for cap in sorted({1, parent_cap}):
            if count <= 0:
                return
            grouped = defaultdict(list)
            for row in pools[name]:
                if (row.group, row.index) not in selected and parent_counts[row.parent_id] < cap:
                    grouped[row.group].append(row)
            groups = sorted(grouped)
            rng.shuffle(groups)
            for group in groups:
                rng.shuffle(grouped[group])
                grouped[group] = deque(grouped[group])
            active = deque(groups)
            while active and count:
                group = active.popleft()
                queue = grouped[group]
                while queue:
                    row = queue.popleft()
                    key = (row.group, row.index)
                    if key not in selected and parent_counts[row.parent_id] < cap:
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
    tag_counts = Counter(tag for row in rows if (row.group, row.index) in selected for tag in row.tags)
    report = dict(revision=REVISION, seed=seed, cycle=cycle, parent_cap=parent_cap,
                  requested_recipes=budget, selected_recipes=len(selected), shortfall=budget-len(selected),
                  full_bank_recipes=len(rows), full_bank_parents=supply["base"]["parents"],
                  selected_parents=len(parent_counts), max_selected_per_parent=max(parent_counts.values()),
                  quota_requested=targets, quota_assigned={k: assigned[k] for k in SHARES},
                  quota_deficits={k: max(0, targets[k]-assigned[k]) for k in SHARES},
                  tag_counts={k: tag_counts[k] for k in SHARES if k != "base"}, supply=supply,
                  operator_counts=dict(sorted(Counter(g for g, _ in selected).items())),
                  goal_scope="origin=goal or exact bound goal replay index; not a model-error label",
                  norm_scope="original solver coordinates; parent and stage norms are separate")
    return selected, report
