from collections import Counter
import json

import pytest

from scripts.amhf_p12.sampling import (
    HIERARCHICAL_REVISION,
    OperatorStratum,
    RecipeStratum,
    hierarchical_epoch,
    hierarchical_inputs,
    stratified_epoch,
)


def population():
    groups = [
        OperatorStratum("lineage-a", "op-a1", 1, "B06"),
        OperatorStratum("lineage-a", "op-a2", 2, "B06"),
        OperatorStratum("lineage-b", "op-b1", 2, "B07"),
    ]
    labels = [RecipeStratum(origin, complexity, direction, stage)
              for origin, count in (("force", 44), ("spectral", 8), ("predictor", 3))
              for n in range(count) for complexity, direction in (("low", "x"), ("high", "z"))
              for stage in (0, 4, "guarded_1")]
    return [labels, labels[:-9], labels[:-27]], groups


def positions(updates):
    return [(group, index) for update in updates for group, batch in update for index in batch]


def test_full_cover_and_window_resume_have_identical_order_and_hash():
    labels, groups = population()
    indices = [list(range(7, len(group) + 7)) for group in labels]
    config = dict(operator_groups=groups, eligible_indices=indices, burst_updates=3,
                  bank_sha256="a" * 64)
    order, state = hierarchical_epoch(labels, 5, 1, 2, 2, **config)
    assert (order, state) == stratified_epoch(labels, 5, 1, 2, 2, revision=HIERARCHICAL_REVISION, **config)
    assert order != hierarchical_epoch(labels, 5, 2, 2, 2, **config)[0]
    assert set(positions(order)) == {(group, index) for group, items in enumerate(indices) for index in items}
    assert len(positions(order)) == state["base_population"]
    assert state["cycle_complete"] and state["mode"] == "full_coverage"
    assert all(len({group for group, _ in update}) == 1 for update in order)
    assert all(len(update) <= 2 and all(len(batch) <= 2 for _, batch in update) for update in order)

    cursor = None
    reconstructed = []
    while True:
        window, record = hierarchical_epoch(labels, 5, 1, 2, 2, max_updates=17, cursor=cursor, **config)
        cursor = json.loads(json.dumps(record["next_cursor"]))
        reconstructed.extend(window)
        assert record["mode"] == "representative_window"
        assert record["base_seen"] == len(positions(reconstructed))
        if record["cycle_complete"]:
            break
    assert reconstructed == order
    assert record["schedule_sha256"] == state["schedule_sha256"]
    with pytest.raises(ValueError, match="Resume cursor"):
        hierarchical_epoch(labels, 5, 1, 2, 2, cursor=cursor, **{**config, "bank_sha256": "b" * 64})
    with pytest.raises(ValueError, match="Resume cursor"):
        hierarchical_epoch(labels, 5, 2, 2, 2, cursor=cursor, **config)


def test_midpoint_quotas_keep_rare_nonempty_strata_into_late_windows():
    labels = [RecipeStratum(origin, "bound", "x", "initial")
              for origin, count in (("force", 820), ("spectral", 130), ("predictor", 50))
              for _ in range(count)]
    group = OperatorStratum("lineage", "operator", 1, "B06")
    order, _ = hierarchical_epoch([labels], 8, 1, 2, 1, operator_groups=[group])
    population_counts = Counter(row.origin for row in labels)
    for start in range(0, 448, 32):
        actual = Counter(labels[index].origin for _, index in positions(order[start:start + 32]))
        assert actual["predictor"] > 0
        assert actual["spectral"] > 0
        for key, count in population_counts.items():
            assert abs(actual[key] - 64 * count / len(labels)) <= 2


def test_replay_is_marked_bounded_and_never_precedes_first_presentation():
    labels, groups = population()
    order, state = hierarchical_epoch(labels, 5, 1, 2, 1, operator_groups=groups, replay_percent=15,
                                      replay_eligible=[range(len(items)) for items in labels])
    base = set()
    replayed = set()
    replay_offsets = set(state["window_replay_update_offsets"])
    for step, update in enumerate(order):
        pairs = set(positions([update]))
        if step in replay_offsets:
            assert pairs <= base and pairs.isdisjoint(replayed)
            assert all(len(batch) == 2 for _, batch in update)
            replayed.update(pairs)
        else:
            assert pairs.isdisjoint(base)
            base.update(pairs)
        assert len(replayed) * 100 <= (len(base) + len(replayed)) * 15
    assert len(base) == state["base_population"]
    assert 0.1 <= len(replayed) / len(positions(order)) <= 0.15
    with pytest.raises(ValueError, match="unqualified"):
        hierarchical_epoch(labels, 5, 1, 2, 1, operator_groups=groups, replay_percent=15,
                           replay_eligible=[[-1], [], []])


@pytest.mark.parametrize("carrier", ["B08", "B20", "B23", " b08 "])
def test_train_sampler_rejects_protected_carriers(carrier):
    with pytest.raises(ValueError, match="unprotected TRAIN"):
        hierarchical_epoch([[RecipeStratum("origin", "complexity", "direction", 0)]], 5, 1, 2, 1,
                           operator_groups=[OperatorStratum("lineage", "operator", 1, carrier)])


def test_metadata_adapter_uses_bound_original_indices():
    class Family:
        task_count = 3

        def sample_metadata(self, index):
            assert index != 1
            return dict(lineage="lineage", operator_sha256="operator", dt_s=2, carrier="B06", split="train",
                        origin="force", complexity="low", direction="x", stage=index)

    indices = [[0, 2]]
    labels, groups = hierarchical_inputs([Family()], indices)
    schedule, _ = hierarchical_epoch(labels, 3, 0, 2, 1, operator_groups=groups, eligible_indices=indices)
    assert set(positions(schedule)) == {(0, 0), (0, 2)}


def test_parent_and_stage_coverages_remain_distinct_across_windows():
    labels = [RecipeStratum("force", "low", "x", stage, parent)
              for parent in ("parent-1", "parent-2") for stage in (0, 4, 12, 24)]
    groups = [OperatorStratum("lineage", "operator", 1, "B06")]
    first, state = hierarchical_epoch([labels], 9, 0, 2, 1, operator_groups=groups, max_updates=2)
    assert state["parent_population"] == 2
    assert state["parent_coverage"] <= 1
    assert state["recipe_coverage"] == 0.5
    rest, finished = hierarchical_epoch([labels], 9, 0, 2, 1, operator_groups=groups, max_updates=2,
                                        cursor=state["next_cursor"])
    assert finished["parent_coverage"] == 1
    assert finished["parents_seen"] == 2
    assert finished["recipe_coverage"] == finished["effective_epoch"] == 1
    assert len(positions(first + rest)) == 8


class HPView:
    hp_data = object()
    record = {"operator_id": "1" * 64}

    def __init__(self, layers):
        self.rows = [row for row in (("CORE", None, True), ("EXTENDED", None, True),
                                    ("CORE", 0, True), ("EXTENDED", "model_1", True))
                     if row[0] in layers]
        self.task_count = len(self.rows)

    def sample_metadata(self, index):
        layer, stage, qualified = self.rows[index]
        return dict(lineage="lineage", operator_sha256="operator", dt_s=2, carrier="B06", split="train",
                    origin="force", complexity="low", direction="x", stage=stage, layer=layer,
                    parent_id=layer, stage_id=f"{layer}-{stage}" if stage is not None else None,
                    stage_certificate={"resolved": qualified} if stage is not None else None)


@pytest.mark.parametrize(("layers", "expected"), [
    ({"CORE", "EXTENDED"}, [2, 3]),
    ({"CORE"}, [1]),
    ({"EXTENDED"}, [1]),
])
def test_hp_sampler_infers_original_stage_indices_in_each_view(layers, expected):
    view = HPView(layers)
    labels, groups = hierarchical_inputs(iter([view]))
    schedule, state = hierarchical_epoch(labels, 3, 0, 2, 1, operator_groups=groups)
    assert sorted(index for _, index in positions(schedule)) == expected
    assert state["base_population"] == state["parent_population"] == len(layers)
    assert all(view.sample_metadata(index)["stage"] is not None for index in expected)
    explicit, _ = hierarchical_inputs([view], [expected])
    assert explicit == labels
    with pytest.raises(ValueError, match="HP parent root"):
        hierarchical_inputs([view], [[0]])
    with pytest.raises(ValueError, match="bound native recipe indices"):
        hierarchical_epoch(labels, 3, 0, 2, 1, operator_groups=groups,
                           eligible_indices=[list(range(len(expected)))])


def test_hp_sampler_rejects_uncertified_stage_instead_of_using_it_as_a_label():
    view = HPView({"CORE"})
    view.rows[1] = ("CORE", "protected", False)
    with pytest.raises(ValueError, match="explicit qualified stage"):
        hierarchical_inputs([view])


def test_shared_original_matrix_does_not_merge_distinct_causal_carriers():
    groups = [
        OperatorStratum("lineage", "same-original-csr", 1, "B13", physical_binding="1" * 64),
        OperatorStratum("lineage", "same-original-csr", 1, "B14", physical_binding="2" * 64),
        OperatorStratum("lineage", "same-original-csr", 1, "B14", physical_binding="3" * 64),
    ]
    labels = [[RecipeStratum("accepted_predictor", "known", "physical", 0, f"parent-{i}")]
              for i in range(len(groups))]
    schedule, state = hierarchical_epoch(labels, 5, 1, 2, 1, operator_groups=groups)
    assert set(positions(schedule)) == {(0, 0), (1, 0), (2, 0)}
    assert state["parents_seen"] == 3 and state["base_population"] == 3
    with pytest.raises(ValueError, match="Duplicate physical operator binding"):
        hierarchical_epoch(labels[:2], 5, 1, 2, 1, operator_groups=[groups[0], groups[0]])


def test_same_original_operator_without_physical_binding_is_scoped_to_its_carrier():
    groups = [OperatorStratum("lineage", "same-original-csr", 1, carrier) for carrier in ("B15", "B16")]
    recipes = [[RecipeStratum("force", "known", "x", 0)] for _ in groups]
    order, _ = hierarchical_epoch(recipes, 5, 1, 2, 1, operator_groups=groups)
    assert set(positions(order)) == {(0, 0), (1, 0)}
    with pytest.raises(ValueError, match="Duplicate lineage/operator/dt/carrier"):
        hierarchical_epoch(recipes, 5, 1, 2, 1, operator_groups=[groups[0], groups[0]])
