from collections import Counter

import pytest

from scripts.amhf_p12.hp_focus import FocusRecipe, recipe_from_metadata, select_focus


def fixture():
    return [FocusRecipe(i % 3, i, f"p{i // 3}",
                        ("predictor", "small_parent") if i < 12 else
                        ("hard", "small_stage") if i < 36 else
                        ("goal", "interface_krylov") if i < 48 else ())
            for i in range(120)]


def test_focus_budget_unique_parent_cap_and_determinism():
    rows = fixture()
    selected, report = select_focus(rows, 60, seed=9)
    assert len(selected) == report["selected_recipes"] == 60
    assert report["shortfall"] == 0
    assert sum(report["quota_assigned"].values()) == 60
    counts = Counter(r.parent_id for r in rows if (r.group, r.index) in selected)
    assert max(counts.values()) <= 2
    assert select_focus(list(reversed(rows)), 60, seed=9) == (selected, report)
    assert select_focus(rows, 60, seed=9, cycle=1)[0] != selected
    assert all(report["quota_assigned"][k] <= n for k, n in report["quota_requested"].items() if k != "base")


def test_focus_shortfall_never_relaxes_cap_or_invents_rare_data():
    rows = [FocusRecipe(0, i, "one-parent", ()) for i in range(20)]
    selected, report = select_focus(rows, 10, seed=0, parent_cap=2)
    assert len(selected) == 2
    assert report["shortfall"] == 8
    assert report["quota_assigned"]["predictor"] == 0
    assert report["quota_deficits"]["predictor"] > 0
    assert report["max_selected_per_parent"] == 2


def test_focus_separates_parent_and_stage_norms_and_protects_splits():
    row = dict(split="train", carrier="B16", stage="model_4", origin="accepted_predictor",
               parent_id="p", eligible_for_training=True, readback={"rhs_norm": 20.},
               stage_certificate=dict(resolved=True, original_closure_stage_relative=1e-12, stage_rhs_norm=.1))
    result = recipe_from_metadata(0, 5, row, True)
    assert set(result.tags) == {"predictor", "small_stage", "hard", "goal"}
    with pytest.raises(ValueError):
        recipe_from_metadata(0, 5, dict(row, carrier="B08"))
    with pytest.raises(ValueError):
        recipe_from_metadata(0, 5, dict(row, stage_certificate=dict(row["stage_certificate"], stage_rhs_norm=0.)))


def test_focus_distinct_indices_and_overlap_are_counted_explicitly():
    rows = fixture()
    with pytest.raises(ValueError):
        select_focus(rows + rows[:1], 10, seed=1)
    selected, report = select_focus(rows, 50, seed=2)
    assert report["tag_counts"]["hard"] >= report["quota_assigned"]["hard"]
    assert report["tag_counts"]["predictor"] >= report["quota_assigned"]["predictor"]
    assert len(report["operator_counts"]) == 3


def test_cross_cycle_parent_cap_includes_current_window_selection():
    rows = [FocusRecipe(0, i, parent, (), f"recipe-{i}")
            for i, parent in enumerate(("p", "p", "q"))]
    coverage = dict(recipe_ids=frozenset({"old"}), parent_counts={"p": 1},
                    recipe_counts={"old": 1}, max_recipe_repeats=0,
                    parent_presentation_cap=2,
                    deficit_policy="FILL_FROM_UNSEEN_BASE_THEN_REPORT_SHORTFALL")

    selected, report = select_focus(rows, 3, seed=0, parent_cap=2, coverage=coverage)

    assert len(selected) == 2
    assert report["shortfall"] == 1
    assert sum(row.parent_id == "p" for row in rows if (row.group, row.index) in selected) == 1
    assert sum(row.parent_id == "q" for row in rows if (row.group, row.index) in selected) == 1
