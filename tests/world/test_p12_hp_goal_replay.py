import numpy as np
import pytest

from scripts.amhf_p12.hp_goal_replay import (
    SCHEMA, bind_replay, goal_scores, scan_family, select_lanes,
)


def test_goal_scores_match_scaled_cauchy_schwarz():
    g = np.array([[2., 0.], [0., 3.], [0., 0.]])
    s = np.array([.5, 2.])
    response, alignment = goal_scores(g, s, np.array([.5, 0.]))
    np.testing.assert_allclose(response, [1., 0., 0.])
    np.testing.assert_allclose(alignment, [1., 0., 0.])
    with pytest.raises(ValueError):
        goal_scores(g, np.array([0., 2.]), np.ones(2))


def test_lane_selection_parent_cap_and_learned_coverage():
    def row(recipe, parent, kind, absolute, alignment):
        return dict(recipe_id=recipe, parent_id=parent, kind=kind,
                    absolute_response=[absolute], scaled_alignment=[alignment])
    rows = [row("a", "p1", "classical", 10., .1),
            row("b", "p1", "classical", 1., .99),
            row("c", "p2", "classical", 2., .9),
            row("d", "p3", "learned", 3., .8),
            row("e", "p4", "learned", 0., 0.)]
    selected = select_lanes(rows, 1, 1)
    assert {row["recipe_id"] for row in selected} == {"a", "c", "d"}
    assert select_lanes(list(reversed(rows)), 1, 1) == selected


def test_scarce_learned_stage_not_displaced_by_same_parent():
    rows = [dict(recipe_id=kind+parent, parent_id=parent, kind=kind,
                 absolute_response=[1.], scaled_alignment=[1.])
            for kind, parent in (("classical", "p1"), ("classical", "p2"), ("learned", "p1"))]
    selected = select_lanes(rows, 1, 1)
    assert {row["recipe_id"] for row in selected} == {"learnedp1", "classicalp2"}


class Family:
    class HPData:
        @staticmethod
        def recipe(i):
            from scripts.amhf_p12.hp_storage import _vector_sha

            stage = None if i == 4 else dict(iterate_sha256=_vector_sha(np.zeros(2)))
            return 0, stage, None

    hp_data = HPData()
    record = dict(split="train", family="B16", operator_id="op")
    matrix = np.diag([4., 1.])
    goals = np.array([[1., 0.], [0., 1.]])
    diagonal_scale = np.array([.5, 1.])

    def supervised_indices(self):
        return range(2, 5)

    def sample_metadata(self, i):
        return dict(split="train", carrier="B16", operator_sha256="a",
                    dt_s=1, origin="distributed", parent_id=f"p{i}",
                    recipe_id=f"r{i}", stage_id=f"s{i}", stage=48 if i != 3 else "model_1",
                    eligible_for_training=True,
                    stage_certificate=dict(resolved=True, original_closure_stage_relative=0.))

    def sample_cached_iterate(self, i):
        return None if i == 4 else np.zeros(2)

    def sample(self, i):
        t = np.array([1., 0.]) if i == 2 else np.array([0., 2.])
        return self.matrix @ t, t


def test_scan_and_bind_only_cached_admitted_stages():
    family = Family()
    result = scan_family(family, 2)
    assert {key: result["counts"][key] for key in ("eligible", "materialized", "unmaterialized")} == {
        "eligible": 3, "materialized": 2, "unmaterialized": 1}
    assert result["counts"]["materialized_classical"] == 1
    assert result["counts"]["materialized_learned"] == 1
    assert result["counts"]["unmaterialized_classical"] == 1
    assert result["selected"] == result["selected_parent_count"] == 2
    assert result["materialized_score_distributions"]["absolute_response"][0]["count"] == 2
    assert result["materialized_score_distributions"]["absolute_response"][0]["maximum"] == 1.0
    doc = dict(schema=SCHEMA, status="FOCUS_INDEX_ONLY", bank={"sha256": "a"},
               operators=[result], total_selected=2)
    assert bind_replay(doc, "a", [family]) == [{2, 3}]
    with pytest.raises(ValueError):
        bind_replay(doc, "b", [family])
    with pytest.raises(ValueError):
        bind_replay(dict(doc, total_selected=3), "a", [family])
    result["selected_rows"][0]["recipe_id"] = "foreign"
    with pytest.raises(ValueError):
        bind_replay(doc, "a", [family])


def test_materialized_iterate_must_match_certificate():
    family = Family()
    family.hp_data = Family.HPData()
    original = family.hp_data.recipe
    family.hp_data.recipe = lambda i: ((0, dict(iterate_sha256="0"*64), None)
                                      if i == 2 else original(i))
    with pytest.raises(ValueError, match="iterate_sha256"):
        scan_family(family, 1)


def test_protected_family_rejected():
    family = Family()
    family.record = dict(family.record, family="B08")
    with pytest.raises(ValueError):
        scan_family(family, 1)
