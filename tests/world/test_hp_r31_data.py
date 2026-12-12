"""Synthetic controls for the R3.1 subset. Never touch private inputs."""
from collections import Counter

import pytest

from scripts.amhf_p12 import hp_r31_data as subset


def pool(g, parents=16, depth=4, lineage=None):
    return [dict(loader=g, idx=t*parents+i, operator_id=f"op{g}", carrier=f"family{g}",
                 lineage=f"line{g}" if lineage is None else lineage, recipe_id=f"{g}:{i}:{t}",
                 parent_id=f"{g}:{i}", stage=(0, 4, 12, 24)[t], relative_upper=1e-14*(1+t),
                 complexity=("small", "large")[i % 2], origin=("local", "spectral")[i % 2])
            for t in range(depth) for i in range(parents)]


def test_exact_pilot_and_cap_two_outrank_empty_tiny_group():
    first = pool(0)
    second = pool(1)
    rows = first[:8] + second[:8] + first[8:] + second[8:] + pool(2, 2)
    result, cap, capacity, _ = subset.select(rows, 1, pilot=16, target=48)
    chosen = [r for u in result for r in u]
    assert chosen[:16] == rows[:16]
    assert cap == 2 and capacity == {0: 32, 1: 32, 2: 0}
    assert len({r["recipe_id"] for r in chosen}) == 48
    assert len({r["parent_id"] for r in chosen}) == 32
    assert max(Counter(r["parent_id"] for r in chosen).values()) == 2
    assert Counter(r["complexity"] for r in chosen) == {"small": 24, "large": 24}
    assert all(len(u) == 8 and len({r["loader"] for r in u}) == 1 for u in result)
    assert subset.select(rows[:16] + rows[16:][::-1], 1, pilot=16, target=48)[0] == result


def test_lineage_balance_and_parent_coverage():
    rows = pool(0, lineage="A") + pool(1, lineage="A") + pool(2, lineage="B")
    result, cap, _, _ = subset.select(rows, 7, pilot=8, target=64)
    chosen = [r for update in result for r in update]
    assert cap == 2 and len({r["parent_id"] for r in chosen}) == 48
    assert Counter(r["lineage"] for r in chosen) == {"A": 32, "B": 32}


def test_cap_three_only_if_two_impossible():
    rows = pool(0, 8)
    result, cap, supply, two = subset.select(rows, 2, pilot=8, target=24)
    assert cap == 3 and two[0] == 16 and supply[0] == 24 and len(result) == 3
    with pytest.raises(ValueError, match="cap 3"):
        subset.select(rows, 2, pilot=8, target=32)


@pytest.mark.parametrize("change", ["mixed", "duplicate", "model", "threshold", "parent"])
def test_fail_closed(change):
    rows = pool(0) + pool(1)
    if change == "mixed":
        rows[0], rows[-1] = rows[-1], rows[0]
    elif change == "duplicate":
        rows[-1] = rows[0]
    elif change == "model":
        rows[-1]["stage"] = "model_1"
    elif change == "threshold":
        rows[-1]["relative_upper"] = 1e-10
    else:
        rows[0]["parent_id"] = rows[1]["parent_id"]
    with pytest.raises(ValueError):
        subset.select(rows, 1, pilot=8, target=32)
