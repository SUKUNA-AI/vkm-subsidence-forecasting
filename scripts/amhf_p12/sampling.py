"""Reproducible, bounded operator-grouped training order for native task strata."""

from collections import Counter, deque

import numpy as np


REVISION = "native-operator-strata-v2"
WEIGHTS = {"mechanical": 35, "force": 25, "spectral": 15, "manufactured": 20, "difficult": 5}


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


def stratified_epoch(task_classes, seed, epoch, batch_size, accumulation, *, burst_updates=64,
                     eligible_indices=None):
    """Keep short homogeneous runs for resident cache, with no synthetic repeats."""
    if not task_classes or not all(task_classes) or min(batch_size, accumulation, burst_updates) < 1:
        raise ValueError("A native schedule needs nonempty operator groups and positive batch sizes")
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, 2]))
    pending = []
    availability = []
    if eligible_indices is None:
        eligible_indices = [range(len(classes)) for classes in task_classes]
    for classes, indices in zip(task_classes, eligible_indices, strict=True):
        if len(classes) != len(indices) or len(set(indices)) != len(indices):
            raise ValueError("Sampler labels must bind distinct task indices")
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
    state = {"revision": REVISION, "rng": rng.bit_generator.state, "burst_updates": burst_updates,
             "target_weights": WEIGHTS.copy(), "available_per_operator": availability}
    return order, state
