from copy import deepcopy
from dataclasses import replace

import pytest

from scripts.amhf_p12.hp_r2_promotion import (
    SCOPE,
    PromotionPolicy,
    assess_promotion,
    goal_inventory_digest,
    inventory_digest,
)

SUITE = "a" * 64
INCUMBENT = "b" * 64
CANDIDATE = "c" * 64
OPERATOR = "d" * 64


@pytest.fixture
def pair():
    def arm(checkpoint, factor):
        return dict(scope=SCOPE, suite_sha256=SUITE, checkpoint_sha256=checkpoint, tasks=[
            dict(task_id=f"independent-{i}", operator_sha256=OPERATOR, base_residual=20., base_energy=4.,
                 raw_residual=i * factor, guarded_residual=4. * factor, resolved_useful=True,
                 guarded_energy=2. * factor, qualified_goal_ids=["surface-1"],
                 absolute_goal_errors_m=[3e-6 * factor],
                 rollout_guarded_ratios=[ratio * factor for ratio in (.8, .7, .6, .5)],
                 fp64_original_csr_admissible=True, max_original_fp64_closure_relative=1e-12)
            for i in range(1, 9)])

    incumbent, candidate = arm(INCUMBENT, 1.), arm(CANDIDATE, .8)
    policy = PromotionPolicy(SUITE, INCUMBENT, inventory_digest(incumbent["tasks"]), 3, 4, 3e-6,
                             goal_inventory_digest(incumbent["tasks"]))
    return policy, candidate, incumbent


def compare(pair):
    policy, candidate, incumbent = pair
    return assess_promotion(policy, policy_sha256=policy.digest, candidate_sha256=CANDIDATE,
                            candidate=candidate, incumbent=incumbent)


def test_same_independent_inventory_with_all_checks_passes(pair):
    before = deepcopy(pair)
    result = compare(pair)
    assert pair == before
    assert result["status"] == "PASS" and result["eligible"]
    assert result["tasks"] == 8
    assert result["checks"]["score"]["candidate"] < result["checks"]["score"]["incumbent"]
    assert "qualified_goal_ids" not in result["checks"]["goals"]["candidate"]


def test_top_k_veto_even_when_p95_and_max_are_unchanged(pair):
    _, candidate, incumbent = pair
    candidate["tasks"][-1]["raw_residual"] = 8.
    candidate["tasks"][-2]["raw_residual"] = 7.
    candidate["tasks"][-3]["raw_residual"] = 6.5
    current = compare(pair)["checks"]["raw"]
    assert current["candidate"]["p95"] == current["incumbent"]["p95"]
    assert current["candidate"]["max"] == incumbent["tasks"][-1]["raw_residual"]
    assert current["candidate"]["top_k_mean"] > current["incumbent"]["top_k_mean"]
    assert current["status"] == "FAIL"


@pytest.mark.parametrize(("key", "value", "check"), [
    ("guarded_energy", 2.5, "energy"),
    ("resolved_useful", False, "guarded"),
    ("guarded_residual", 20.1, "guarded"),
    ("absolute_goal_errors_m", [3.1e-6], "goals"),
    ("qualified_goal_ids", ["foreign"], "goals"),
    ("rollout_guarded_ratios", [.7, 1.01, .4, .3], "rollout"),
    ("rollout_guarded_ratios", [.6, .65, .4, .3], "rollout"),
    ("max_original_fp64_closure_relative", 1e-10, "physical_fp64"),
    ("fp64_original_csr_admissible", False, "physical_fp64"),
])
def test_one_regression_blocks_promotion(pair, key, value, check):
    _, candidate, _ = pair
    candidate["tasks"][0][key] = value
    result = compare(pair)
    assert result["status"] == "FAIL" and not result["eligible"]
    assert result["checks"][check]["status"] == "FAIL"


@pytest.mark.parametrize(("key", "check"), [
    ("raw_residual", "raw"),
    ("rollout_guarded_ratios", "rollout"),
    ("max_original_fp64_closure_relative", "physical_fp64"),
])
def test_missing_metrics_are_not_run(pair, key, check):
    _, candidate, _ = pair
    del candidate["tasks"][0][key]
    result = compare(pair)
    assert result["status"] == "NOT_RUN" and not result["eligible"]
    assert result["checks"][check]["status"] == "NOT_RUN"


def test_no_qualified_goals_or_no_preregistered_limit_is_not_run(pair):
    policy, candidate, incumbent = pair
    without_goals = replace(policy, absolute_goal_limit_m=None, goal_inventory_sha256=None)
    assert compare((without_goals, candidate, incumbent))["status"] == "NOT_RUN"
    for arm in (candidate, incumbent):
        for row in arm["tasks"]:
            row.update(qualified_goal_ids=[], absolute_goal_errors_m=[])
    result = compare(pair)
    assert result["status"] == "NOT_RUN" and result["checks"]["goals"]["status"] == "NOT_RUN"


def test_improvement_can_meet_new_goal_limit_when_incumbent_exceeds_it(pair):
    _, _, incumbent = pair
    incumbent["tasks"][0]["absolute_goal_errors_m"] = [5e-6]
    assert compare(pair)["checks"]["goals"]["status"] == "PASS"


def test_score_regression_is_visible_with_tail_and_physics_pass(pair):
    policy, _, incumbent = pair
    candidate = deepcopy(incumbent)
    candidate["checkpoint_sha256"] = CANDIDATE
    candidate["tasks"][3]["raw_residual"] = 4.9
    candidate["tasks"][4]["raw_residual"] = 5.5
    result = compare((policy, candidate, incumbent))
    assert result["checks"]["raw"]["status"] == "PASS"
    assert result["checks"]["physical_fp64"]["status"] == "PASS"
    assert result["checks"]["score"]["candidate"] > 1.
    assert result["status"] == "FAIL" and not result["eligible"]


def test_policy_inventory_and_anchor_pins_are_fail_closed(pair):
    policy, candidate, incumbent = pair
    with pytest.raises(ValueError, match="policy changed"):
        assess_promotion(policy, policy_sha256="e"*64, candidate_sha256=CANDIDATE)
    assert assess_promotion(policy, policy_sha256=policy.digest, candidate_sha256=CANDIDATE)["status"] == "NOT_RUN"
    candidate["tasks"][0]["base_energy"] = 8.
    assert compare(pair)["status"] == "FAIL"
    candidate["tasks"][0]["base_energy"] = 4.
    candidate["tasks"].pop()
    incumbent["tasks"].pop()
    assert compare(pair)["status"] == "FAIL"


def test_matching_between_arms_cannot_replace_the_preregistered_goals(pair):
    _, candidate, incumbent = pair
    for arm in (candidate, incumbent):
        arm["tasks"][0]["qualified_goal_ids"] = ["substitute"]
    assert compare(pair)["checks"]["goals"]["status"] == "FAIL"
