"""Keep qualified R3 prefix slots and refill the remainder without replacement."""
from collections import Counter, defaultdict

from scripts.amhf_p12 import hp_r3_data_sampling as sampling
from scripts.amhf_b08_cpu.audit_plan_cpu import LINK_KEYS

WIDTH = sampling.WIDTH


def _aliases(rows):
    """Parent closure below the shared operator, lineage and state levels."""
    links, keys = defaultdict(set), defaultdict(set)
    for row in rows:
        pid = row["parent_id"]
        for key in LINK_KEYS[5:]:
            if row[key]:
                links[key, row[key]].add(pid)
                keys[pid].add((key, row[key]))
    result = {}
    for pid in keys:
        if pid in result:
            continue
        component, todo = {pid}, [pid]
        while todo:
            for field in keys[todo.pop()]:
                for neighbor in links[field] - component:
                    component.add(neighbor)
                    todo.append(neighbor)
        for neighbor in component:
            result[neighbor] = component
    return result


def _best(pool):
    return min(pool, key=lambda r: (r["relative_upper"], r["idx"]))


def monitor_slots(previous, pilot, inner, allowed):
    """Preserve monitor roots whenever they still have a legal stage."""
    links = _aliases(inner)
    parents = defaultdict(list)
    for row in allowed.values():
        parents[row["parent_id"]].append(row)
    fixed = {r["parent_id"] for r in pilot if r["recipe_id"] in allowed}
    selected = [None] * len(previous)
    used, closed = set(), set()

    def hold(i, row):
        pid = row["parent_id"]
        selected[i] = row
        used.add(pid)
        closed.update(links[pid])

    for i, old in enumerate(previous):
        pid = old["parent_id"]
        if pid in parents:
            hold(i, allowed.get(old["recipe_id"]) or _best(parents[pid]))
    for i, old in enumerate(previous):
        if selected[i] is not None:
            continue
        candidates = []
        for pid, pool in parents.items():
            if pid in used or pool[0]["operator_id"] != old["operator_id"]:
                continue
            extra = links[pid] - closed
            loss = sum(min(sampling.CAP, len(parents.get(p, ()))) for p in extra)
            row = _best(pool)
            candidates.append((len(fixed & extra), loss, row["relative_upper"], row["idx"], row))
        if not candidates:
            raise ValueError(f"Monitor deficit on original operator at slot {i}")
        hold(i, min(candidates)[-1])
    if len(used) != len(previous):
        raise ValueError("Monitor parent collision")
    return selected, closed


def _pilot_groups(previous, pools, seed):
    """Keep groups, reallocating only unavoidable shortages at whole-update granularity."""
    groups = [previous[i]["loader"] for i in range(0, len(previous), WIDTH)]
    counts = Counter(groups)
    limits = {g: len(parents) // WIDTH for g, parents in pools.items()}
    for g, n in list(counts.items()):
        surplus = n - limits.get(g, 0)
        if surplus <= 0:
            continue
        positions = [i for i, old in enumerate(groups) if old == g]
        eligible = {r["recipe_id"] for rows in pools.get(g, {}).values() for r in rows}
        def kept(i):
            return sum(r["recipe_id"] in eligible for r in previous[i*WIDTH:(i+1)*WIDTH])
        for i in sorted(positions, key=kept)[:surplus]:
            groups[i] = None
            counts[g] -= 1
    for i, group in enumerate(groups):
        if group is not None:
            continue
        choices = [g for g in limits if counts[g] < limits[g]]
        if not choices:
            raise ValueError("Insufficient full groups of distinct pilot parents")
        groups[i] = min(choices, key=lambda g: (counts[g], sampling.rank(seed, g)))
        counts[groups[i]] += 1
    return groups


def pilot_slots(previous, pools, seed):
    if len(previous) != sampling.PILOT:
        raise ValueError("Invalid source pilot length")
    groups = _pilot_groups(previous, pools, seed)
    eligible = {r["recipe_id"]: r for parents in pools.values() for pool in parents.values() for r in pool}
    selected, used = [None] * len(previous), set()
    for i, old in enumerate(previous):
        if old["loader"] == groups[i // WIDTH] and old["recipe_id"] in eligible:
            selected[i] = eligible[old["recipe_id"]]
            used.add(old["parent_id"])
    # Reserve all recoverable original parents before filling any orphaned slot.
    for i, old in enumerate(previous):
        if selected[i] is not None:
            continue
        pool = pools[groups[i // WIDTH]].get(old["parent_id"])
        if pool and old["parent_id"] not in used:
            selected[i] = _best(pool)
            used.add(old["parent_id"])
    for i, row in enumerate(selected):
        if row is not None:
            continue
        candidates = [r for p, pool in pools[groups[i // WIDTH]].items() if p not in used for r in pool]
        if not candidates:
            raise ValueError(f"Pilot deficit at slot {i}")
        selected[i] = _best(candidates)
        used.add(selected[i]["parent_id"])
    if len(used) != sampling.PILOT:
        raise ValueError("Pilot parent collision")
    return selected


def _stream(parents, prefix, seed):
    """Fill parent-depth frontiers, counting fixed pilot stages against the cap."""
    chosen = {r["recipe_id"] for r in prefix}
    pools = {p: [r for r in pool if r["recipe_id"] not in chosen] for p, pool in parents.items()}
    depth = Counter(r["parent_id"] for r in prefix)
    stages = Counter(r["stage"] for r in prefix)
    stream, limits = list(prefix), []
    for level in range(sampling.CAP):
        candidates = [p for p, pool in pools.items() if pool and depth[p] == level]
        for p in sorted(candidates, key=lambda p: sampling.rank(seed, level, p)):
            row = min(pools[p], key=lambda r: (stages[r["stage"]], r["relative_upper"], r["idx"]))
            pools[p].remove(row)
            stages[row["stage"]] += 1
            depth[p] += 1
            stream.append(row)
        limits.append(len(stream) // WIDTH)
    return stream, limits


def schedule(fit, previous, seed):
    pools = defaultdict(lambda: defaultdict(list))
    family = {}
    for r in fit:
        pools[r["loader"]][r["parent_id"]].append(r)
        family[r["loader"]] = r["carrier"]
    pilot = pilot_slots(previous, pools, seed)
    updates = [pilot[i:i+WIDTH] for i in range(0, len(pilot), WIDTH)]
    counts = Counter(u[0]["loader"] for u in updates)
    streams = {g: _stream(parents, [r for r in pilot if r["loader"] == g], seed)
               for g, parents in pools.items()}
    for level in range(sampling.CAP):
        limits = {g: stream[1][level] for g, stream in streams.items()}
        target = sampling._allocate(family, limits, counts, sampling.LIMIT // WIDTH, seed)
        while counts != target:
            active = [g for g in streams if counts[g] < target[g]]
            totals = Counter()
            for g in streams:
                totals[family[g]] += counts[g]
            g = min(active, key=lambda i: (totals[family[i]], counts[i], sampling.rank(seed, i)))
            for _ in range(min(sampling.BURST, target[g] - counts[g])):
                start = counts[g] * WIDTH
                updates.append(streams[g][0][start:start+WIDTH])
                counts[g] += 1
    report = sampling.audit_schedule(fit, updates)
    capacities = report["capped_supply"]
    report["aligned_by_loader"] = {g: n // WIDTH * WIDTH for g, n in capacities.items()}
    report["max_aligned"] = sum(report["aligned_by_loader"].values())
    report["shortfall_to_limit"] = sampling.LIMIT - len(updates)*WIDTH
    return updates, report
