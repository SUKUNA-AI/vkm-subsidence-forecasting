"""CPU-only qualification of the native HP row gather transport."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.amhf_p12.hp_native_cpu import NativeFp64Gather, materialized_stage_rows


@pytest.fixture(scope="module")
def library():
    raw = os.environ.get("AMHF_CPU_GATHER_LIBRARY")
    if not raw:
        pytest.skip("Set AMHF_CPU_GATHER_LIBRARY to the locally built native core")
    return Path(raw).resolve(strict=True)


@pytest.mark.parametrize("workers", (1, 2, 4, 8))
@pytest.mark.native_source
def test_gather_preserves_order_duplicates_and_every_bit(library, workers):
    # These are transport patterns, not admissible mechanics vectors.
    bits = np.array([0, 1, (1 << 63), 0x7FEFFFFFFFFFFFFF, 0x7FF8000000000032], dtype=np.uint64)
    first = bits.view(np.float64)
    second = bits[::-1].copy().view(np.float64)
    out = np.empty((5, len(bits)), dtype=np.float64)
    with NativeFp64Gather(library, workers=workers) as gather:
        for rows in [(first, second, first, first, second), (second, first, second, second, first)]:
            assert gather.copy_into(rows, out) is out
            np.testing.assert_array_equal(out.view(np.uint64), np.stack(rows).view(np.uint64))
        empty = out[:0]
        assert gather.copy_into((), empty) is empty
    with pytest.raises(RuntimeError, match="closed"):
        gather.copy_into((), empty)


@pytest.mark.native_source
def test_failed_validation_leaves_the_entire_output_intact(library):
    out = np.full((2, 5), 13., dtype=np.float64)
    valid = np.arange(5, dtype=np.float64)
    with NativeFp64Gather(library, workers=2) as gather:
        with pytest.raises(ValueError, match="disjoint"):
            gather.copy_into((valid, out[0]), out)
        with pytest.raises(ValueError, match="C-contiguous"):
            gather.copy_into((valid, np.arange(10, dtype=np.float64)[::2]), out)
        with pytest.raises(ValueError, match="row counts"):
            gather.copy_into((valid,), out)
        assert np.all(out == 13.)
        gather.copy_into((valid, valid), out)
        np.testing.assert_array_equal(out, np.stack((valid, valid)))


@pytest.mark.native_source
def test_same_pool_serializes_concurrent_calls_and_shuts_down(library):
    def exercise(gather, value):
        row = np.full(32768, value, dtype=np.float64)
        out = np.empty((7, row.size), dtype=np.float64)
        gather.copy_into([row] * len(out), out)
        assert np.all(out == value)

    with NativeFp64Gather(library, workers=4) as gather, ThreadPoolExecutor(max_workers=3) as callers:
        list(callers.map(lambda value: exercise(gather, value), range(12)))


@pytest.fixture
def materialized_family():
    mapping = {"b": np.array([[1., 2.], [3., 4.]]), "t": np.array([[5., 6.], [7., 8.]]),
               "x": np.array([[9., 10.], [11., 12.]])}
    parent_arrays = {"rhs": "b", "teacher": "t"}
    stage_arrays = {"iterate": "x"}
    stage = {"vector_row": 1, "certificate": {"resolved": True},
             "iterate_sha256": sha256(mapping["x"][1].astype("<f8").tobytes()).hexdigest()}
    recipes = [(0, None, {}), (1, dict(stage, parent_id="p1"), stage_arrays),
               (0, dict(stage, parent_id="p0"), stage_arrays),
               (0, {"certificate": {"resolved": True}}, stage_arrays)]
    data = SimpleNamespace(row={"split": "train"}, maps=mapping,
                           parents=[({"vector_row": 0, "parent_id": "p0"}, parent_arrays),
                                    ({"vector_row": 1, "parent_id": "p1"}, parent_arrays)],
                           recipes=recipes, recipe=recipes.__getitem__)
    return SimpleNamespace(hp_data=data)


def test_materialized_stage_views_preserve_plan_order_and_require_admission(materialized_family):
    mapping = materialized_family.hp_data.maps
    rhs, teacher, iterate = materialized_stage_rows(materialized_family, [2, np.int64(1), 2])
    for rows, key, indices in ((rhs, "b", [0, 1, 0]), (teacher, "t", [0, 1, 0]), (iterate, "x", [1, 1, 1])):
        np.testing.assert_array_equal(rows, mapping[key][indices])
        assert all(np.shares_memory(row, mapping[key]) for row in rows)
    for rejected in (0, 3):
        with pytest.raises(ValueError, match="materialized"):
            materialized_stage_rows(materialized_family, [rejected])


@pytest.mark.parametrize("bad", [True, np.bool_(False), 1.0, "1", -1, 99])
def test_gather_rejects_noninteger_and_out_of_bound_indexes(materialized_family, bad):
    data = materialized_family.hp_data
    with pytest.raises(ValueError, match="Recipe index"):
        materialized_stage_rows(materialized_family, [bad])
    parent, stage, arrays = data.recipes[1]
    data.recipes[1] = (bad, stage, arrays)
    with pytest.raises(ValueError, match="Parent index"):
        materialized_stage_rows(materialized_family, [1])
    data.recipes[1] = parent, dict(stage, vector_row=bad), arrays
    with pytest.raises(ValueError, match="Stage vector row"):
        materialized_stage_rows(materialized_family, [1])
    data.recipes[1] = parent, stage, arrays
    data.parents[parent][0]["vector_row"] = bad
    with pytest.raises(ValueError, match="Parent vector row"):
        materialized_stage_rows(materialized_family, [1])


def test_gather_rejects_wrong_parent_and_one_bit_iterate_change(materialized_family):
    data = materialized_family.hp_data
    data.recipes[1] = (0, *data.recipes[1][1:])
    with pytest.raises(ValueError, match="different parent"):
        materialized_stage_rows(materialized_family, [1])
    data.recipes[1] = (1, *data.recipes[1][1:])
    data.maps["x"].view(np.uint64)[1, 0] ^= np.uint64(1)
    with pytest.raises(ValueError, match="certified iterate SHA-256"):
        materialized_stage_rows(materialized_family, [1])
