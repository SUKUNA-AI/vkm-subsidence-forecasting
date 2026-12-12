"""R3-only deterministic allocation of complete, single-operator updates."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import groupby

from scripts.amhf_p12.hp_focus import QUOTA_CONFIG, SHARES

REVISION = "hp-r3-maxmin/1"
BATCH, ACCUMULATION = 2, 4
WIDTH = BATCH * ACCUMULATION
PILOT, LIMIT, CAP = 4096, 65536, 5
BURST = 8


def rank(seed, *parts):
    return sha256("|".join(map(str, (REVISION, seed, *parts))).encode()).digest()


def _parent_rounds(rows, seed):
    """Visit each available parent once per round, water-fill its legal stages."""
    parents = defaultdict(list)
    for row in rows:
        parents[row["parent_id"]].append(row)
    served = Counter()
    ordered, limits = [], []
    for depth in range(CAP):
        active = sorted((p for p in parents if parents[p]), key=lambda p: rank(seed, depth, p))
        for parent in active:
            pool = parents[parent]
            row = min(pool, key=lambda r: (served[r["stage"]], rank(seed, r["recipe_id"])))
            pool.remove(row)
            served[row["stage"]] += 1
            ordered.append(row)
        limits.append(len(ordered) // WIDTH)
    return ordered, limits


def _allocate(family, limits, counts, budget, seed):
    """Discrete progressive filling, in units of one complete native update."""
    counts = counts.copy()
    totals = Counter()
    for g, n in counts.items():
        totals[family[g]] += n
    tie = {g: rank(seed, g) for g in limits}
    while sum(counts.values()) < budget:
        available = [g for g in limits if counts[g] < limits[g]]
        if not available:
            break
        g = min(available, key=lambda g: (totals[family[g]], counts[g], tie[g]))
        totals[family[g]] += 1
        counts[g] += 1
    return counts


def schedule(rows, seed):
    """Max-min by native family and operator within each parent-depth frontier."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["loader"]].append(row)
    family = {g: pool[0]["carrier"] for g, pool in groups.items()}
    streams = {g: _parent_rounds(pool, seed) for g, pool in groups.items()}
    counts = Counter()
    updates = []
    for depth, budget in [(0, PILOT)] + [(d, LIMIT) for d in range(CAP)]:
        limits = {g: stream[1][depth] for g, stream in streams.items()}
        target = _allocate(family, limits, counts, budget // WIDTH, seed)
        # Reorder only inside this frontier, keeping short resident operator runs.
        while counts != target:
            active = [g for g in groups if counts[g] < target[g]]
            totals = Counter()
            for g in groups:
                totals[family[g]] += counts[g]
            g = min(active, key=lambda i: (totals[family[i]], counts[i], rank(seed, i)))
            for _ in range(min(BURST, target[g] - counts[g])):
                start = counts[g] * WIDTH
                updates.append(streams[g][0][start:start + WIDTH])
                counts[g] += 1
        if budget == PILOT and len(updates) * WIDTH != PILOT:
            raise ValueError("Insufficient independent parents for the pilot")
    return updates


def inventory(updates):
    rows = [r for update in updates for r in update]
    counts = Counter(r["parent_id"] for r in rows)
    lengths = [len(list(run)) for _, run in groupby(u[0]["loader"] for u in updates)]
    return dict(presentations=len(rows), unique_recipes=len({r["recipe_id"] for r in rows}),
                unique_parents=len(counts), max_per_parent=max(counts.values(), default=0),
                multiplicity=dict(Counter(counts.values())), switches=max(0, len(lengths)-1),
                max_run_updates=max(lengths, default=0), operator_links=len({r["loader"] for r in rows}),
                operator_counts=dict(Counter(r["loader"] for r in rows)),
                family_counts=dict(Counter(r["carrier"] for r in rows)),
                stage_counts=dict(Counter(str(r["stage"]) for r in rows)))


def audit_schedule(rows, updates):
    if any(len(u) != WIDTH or len({r["loader"] for r in u}) != 1 for u in updates):
        raise ValueError("Invalid R3 single-operator group")
    eligible = {(r["loader"], r["idx"]): r for r in rows}
    if any(eligible.get((r["loader"], r["idx"])) != r for u in updates for r in u):
        raise ValueError("Unbound R3 stage")
    parents = defaultdict(Counter)
    for r in rows:
        parents[r["loader"]][r["parent_id"]] += 1
    capacities = {g: sum(min(n, CAP) for n in values.values()) for g, values in parents.items()}
    feasible = sum(n >= WIDTH for n in map(len, parents.values()))
    maximum = min(LIMIT, sum(n // WIDTH * WIDTH for n in capacities.values()))
    full = inventory(updates)
    prefix = inventory(updates[:PILOT // WIDTH])
    prefix.update(feasible_distinct_parent_links=feasible,
                  passes=(prefix["unique_parents"] == prefix["unique_recipes"] == PILOT
                          and prefix["operator_links"] == feasible))
    if (not prefix["passes"] or full["max_per_parent"] > CAP
            or full["presentations"] != full["unique_recipes"] or full["presentations"] != maximum):
        raise ValueError("R3 prefix or full capacity gate failed")
    return dict(prefix=prefix, full=full, capped_supply=capacities,
                alignment_loss=sum(n % WIDTH for n in capacities.values()),
                prefix_windows={str(n): inventory(updates[:n]) for n in (64, 128, 256, 512)})


def quotas(updates):
    """Report legacy R1 exclusive quotas after selection. Never change the schedule."""
    rows = [r for update in updates for r in update]
    size = len(rows)
    targets = {k: size * v // 100 for k, v in SHARES.items()}
    by_remainder = sorted(SHARES, key=lambda k: (-(size * SHARES[k] % 100), k))
    for k in by_remainder[:size - sum(targets.values())]:
        targets[k] += 1
    tags = Counter(k for r in rows for k in r["focus_tags"])
    allocated = Counter()
    for row in sorted(rows, key=lambda r: len(r["focus_tags"])):
        available = [k for k in row["focus_tags"] if allocated[k] < targets[k]]
        key = min(available, key=lambda k: (tags[k] - targets[k], k), default="base")
        row["focus_assignment"] = key
        allocated[key] += 1
    return dict(quota_config=QUOTA_CONFIG, quota_requested=targets,
                quota_assigned={k: allocated[k] for k in targets},
                quota_deficits={k: max(0, n-allocated[k]) for k, n in targets.items()},
                tag_counts=dict(tags), quota_scope="R1_DIAGNOSTIC_AFTER_R3_SELECTION")
